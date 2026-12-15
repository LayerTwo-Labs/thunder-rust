//! Unified outbound peer dialing: startup known peers, reconnects, DNS
//! failover, and peer-exchange slot refills.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use futures::{
    StreamExt as _,
    stream::{self, BoxStream},
};
use rand::{RngExt as _, rngs::ChaCha20Rng};
use sneed::{DbError, Env, EnvError};
use tokio::{
    task::AbortHandle,
    time::{MissedTickBehavior, interval},
};
use tokio_stream::wrappers::IntervalStream;

use crate::{
    net::{
        CanonicalPeerAddress, CanonicalSocketAddr, ConnectionDirection,
        ConnectionKey, DialSource, Net,
        error::{self, ResolvePeerAddress},
        peer::{self, error::Recoverable as _},
        resolve_peer_address_for_families,
    },
    types::net::ResolvedPeerAddress,
    util::{ErrorChain, join_set},
};

mod discovery;
mod known_peers;

/// Reconnect delays for one peer address, so that a connection that keeps
/// failing is retried less and less often instead of every 10s forever.
#[derive(Debug, Default)]
struct ReconnectBackoff {
    /// Reconnects in a row that did not stay up for [`Self::STABLE`]
    failures: u32,
    /// When the last reconnect was scheduled to happen
    last_scheduled_dial_at: Option<Instant>,
}

impl ReconnectBackoff {
    const BASE: Duration = Duration::from_secs(10);
    const MAX: Duration = Duration::from_secs(10 * 60);
    /// A connection that stayed up at least this long resets the backoff
    const STABLE: Duration = Duration::from_secs(5 * 60);

    fn is_expired(&self, now: Instant) -> bool {
        self.last_scheduled_dial_at
            .is_none_or(|at| now.saturating_duration_since(at) >= Self::STABLE)
    }

    /// Delay before the next reconnect: [`Self::BASE`], doubled for each
    /// failure in a row, capped at [`Self::MAX`], plus up to 25% jitter so
    /// that two peers do not keep retrying in step.
    fn next_delay<R>(&mut self, now: Instant, rng: &mut R) -> Duration
    where
        R: rand::CryptoRng,
    {
        if self.is_expired(now) {
            self.failures = 0;
        }
        let factor = 1u32.checked_shl(self.failures).unwrap_or(u32::MAX);
        let delay = Self::BASE.saturating_mul(factor).min(Self::MAX);
        let jitter = rng.random_range(0f64..=0.25);
        let delay = delay.mul_f64(1.0 + jitter);
        self.failures = self.failures.saturating_add(1);
        self.last_scheduled_dial_at = Some(now + delay);
        delay
    }
}

/// Process-local unique identifier for a pending dial attempt.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
struct DialAttemptId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PendingDialKind {
    Retry,
    Startup,
}

#[derive(Debug)]
struct PendingDial {
    abort_handle: AbortHandle,
    id: DialAttemptId,
    kind: PendingDialKind,
}

#[derive(Debug)]
pub(in crate::net) struct PendingDialReady {
    id: DialAttemptId,
    peer_addr: CanonicalPeerAddress,
    resolved: Result<ResolvedPeerAddress, ResolvePeerAddress>,
}

#[derive(Debug)]
pub(in crate::net) enum DialerEvent {
    DialReady(PendingDialReady),
    Refill,
    TaskError(tokio::task::JoinError),
}

pub(in crate::net) struct Dialer {
    env: Env<heed::WithoutTls>,
    net: Net,
    next_dial_attempt_id: u64,
    pending: HashMap<CanonicalPeerAddress, PendingDial>,
    pending_spawner: join_set::Spawner<PendingDialReady>,
    reconnect_backoff: HashMap<CanonicalPeerAddress, ReconnectBackoff>,
    rng: ChaCha20Rng,
}

impl Dialer {
    const IP_FAILOVER_DELAY: Duration = Duration::from_secs(10);
    const MAX_RECONNECT_BACKOFFS: usize = 256;
    const OUTBOUND_REFILL_INTERVAL: Duration = Duration::from_secs(10);

    pub(in crate::net) fn new(
        net: Net,
        env: Env<heed::WithoutTls>,
        rng: ChaCha20Rng,
    ) -> (Self, BoxStream<'static, DialerEvent>) {
        let (pending_spawner, pending_rx) = join_set::new();
        let pending_stream = pending_rx.filter_map(async |res| match res {
            Ok(ready) => Some(DialerEvent::DialReady(ready)),
            Err(err) if err.is_cancelled() => None,
            Err(err) => Some(DialerEvent::TaskError(err)),
        });
        let refill_stream = {
            let mut ticker = interval(Self::OUTBOUND_REFILL_INTERVAL);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            IntervalStream::new(ticker).map(|_| DialerEvent::Refill)
        };
        let stream =
            stream::select_all([pending_stream.boxed(), refill_stream.boxed()])
                .boxed();
        let dialer = Self {
            env,
            net,
            next_dial_attempt_id: 0,
            pending: HashMap::new(),
            pending_spawner,
            reconnect_backoff: HashMap::new(),
            rng,
        };
        (dialer, stream)
    }

    fn reserved_outbound_slots(&self) -> usize {
        self.pending
            .values()
            .filter(|entry| match entry.kind {
                PendingDialKind::Retry => false,
                PendingDialKind::Startup => true,
            })
            .count()
    }

    fn is_pending_dial(&self, addr: CanonicalSocketAddr) -> bool {
        self.pending.contains_key(&CanonicalPeerAddress::from(addr))
    }

    fn cancel_pending(&mut self, peer_addr: &CanonicalPeerAddress) {
        if let Some(entry) = self.pending.remove(peer_addr) {
            entry.abort_handle.abort();
        }
    }

    fn clear_retry_state(&mut self, peer_addr: &CanonicalPeerAddress) {
        let () = self.cancel_pending(peer_addr);
        let _removed = self.reconnect_backoff.remove(peer_addr);
    }

    fn next_id(&mut self) -> DialAttemptId {
        let id = DialAttemptId(self.next_dial_attempt_id);
        self.next_dial_attempt_id = self.next_dial_attempt_id.wrapping_add(1);
        id
    }

    fn is_known_peer(
        &self,
        peer_addr: &CanonicalPeerAddress,
    ) -> Result<bool, error::FatalError> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self
            .net
            .known_peers
            .contains_key(&rotxn, peer_addr)
            .map_err(DbError::from)?)
    }

    fn schedule_resolve_and_dial(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        kind: PendingDialKind,
        delay: Duration,
    ) {
        let () = self.cancel_pending(&peer_addr);
        let id = self.next_id();
        let dns_resolver = Arc::clone(&self.net.dns_resolver);
        let ip_families = self.net.ip_families;
        let task_peer_addr = peer_addr.clone();
        if let Some(abort_handle) = self.pending_spawner.spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            tracing::trace!("resolving known peer address at {task_peer_addr}");
            let resolved = resolve_peer_address_for_families(
                &dns_resolver,
                ip_families,
                task_peer_addr.as_peer_address().clone(),
            )
            .await;
            PendingDialReady {
                id,
                peer_addr: task_peer_addr,
                resolved,
            }
        }) {
            let _prev = self.pending.insert(
                peer_addr,
                PendingDial {
                    abort_handle,
                    id,
                    kind,
                },
            );
        }
    }

    fn schedule_dial_resolved(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        resolved: ResolvedPeerAddress,
        delay: Duration,
    ) {
        let () = self.cancel_pending(&peer_addr);
        let id = self.next_id();
        let task_peer_addr = peer_addr.clone();
        if let Some(abort_handle) = self.pending_spawner.spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            PendingDialReady {
                id,
                peer_addr: task_peer_addr,
                resolved: Ok(resolved),
            }
        }) {
            let _prev = self.pending.insert(
                peer_addr,
                PendingDial {
                    abort_handle,
                    id,
                    kind: PendingDialKind::Retry,
                },
            );
        }
    }

    fn next_reconnect_delay(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        now: Instant,
    ) -> Duration {
        if !self.reconnect_backoff.contains_key(&peer_addr)
            && self.reconnect_backoff.len() >= Self::MAX_RECONNECT_BACKOFFS
        {
            self.reconnect_backoff
                .retain(|_, backoff| !backoff.is_expired(now));
            while self.reconnect_backoff.len() >= Self::MAX_RECONNECT_BACKOFFS {
                let oldest = self
                    .reconnect_backoff
                    .iter()
                    .min_by_key(|(_, backoff)| backoff.last_scheduled_dial_at)
                    .map(|(addr, _)| addr.clone());
                if let Some(oldest_addr) = oldest {
                    let _removed = self.reconnect_backoff.remove(&oldest_addr);
                } else {
                    break;
                }
            }
        }
        self.reconnect_backoff
            .entry(peer_addr)
            .or_default()
            .next_delay(now, &mut self.rng)
    }

    pub(in crate::net) fn handle_event(
        &mut self,
        event: DialerEvent,
    ) -> Result<(), error::FatalError> {
        let now = Instant::now();
        match event {
            DialerEvent::DialReady(ready) => self.handle_dial_ready(ready, now),
            DialerEvent::Refill => self.refill_outbound_slots(now),
            DialerEvent::TaskError(err) => {
                Err(error::FatalError::DialTask(err))
            }
        }
    }

    pub(in crate::net) fn on_initial_heartbeat_accepted(
        &mut self,
        key: ConnectionKey,
    ) -> Result<(), error::FatalError> {
        self.net
            .on_initial_heartbeat_accepted(&self.env, key, &mut self.rng)
    }

    pub(in crate::net) fn on_peer_listening(&mut self, key: ConnectionKey) {
        let () = self.net.on_peer_listening(key, &mut self.rng);
    }

    pub(in crate::net) fn on_peer_error(
        &mut self,
        key: ConnectionKey,
        err: peer::ConnectionError,
        resolved_peer_addr: ResolvedPeerAddress,
    ) -> Result<(), error::FatalError> {
        let err_msg = format!("{:#}", ErrorChain::new(&err));
        tracing::error!(
            %key,
            err = err_msg,
            "Peer connection error",
        );
        let Some(handle) = self.net.remove_active_connection(key) else {
            return Ok(());
        };
        let direction = handle.direction.clone();
        let initial_heartbeat_accepted = handle.initial_heartbeat_accepted();
        let received_msg_successfully = handle.received_msg_successfully();
        let known_peer = handle.known_peer.clone();
        drop(handle);
        let may_reconnect = err.may_reconnect();
        let now = Instant::now();
        match direction {
            ConnectionDirection::Inbound => {
                if !may_reconnect {
                    let () =
                        self.net.forget_discovered_peer(&self.env, key.addr)?;
                    if let Some(peer_addr) = known_peer {
                        let () = self.clear_retry_state(&peer_addr);
                    }
                } else if let Some(peer_addr) = known_peer {
                    let () = self.schedule_known_retry(peer_addr, now)?;
                }
                tracing::debug!(%key, "inbound peer disconnected");
                Ok(())
            }
            ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => self.handle_discovered_disconnect(
                key.addr,
                initial_heartbeat_accepted,
                may_reconnect,
                now,
            ),
            ConnectionDirection::Outbound {
                source: DialSource::Known(source_peer_addr),
            } => {
                let peer_addr = known_peer.unwrap_or(source_peer_addr);
                if !may_reconnect {
                    let () = self.clear_retry_state(&peer_addr);
                } else if !received_msg_successfully
                    && let (_, Some(next_resolved_addr)) =
                        resolved_peer_addr.pop_first_ip_addr()
                {
                    if self.is_known_peer(&peer_addr)? {
                        let () = self.schedule_dial_resolved(
                            peer_addr,
                            next_resolved_addr,
                            Self::IP_FAILOVER_DELAY,
                        );
                    }
                } else {
                    let () = self.schedule_known_retry(peer_addr, now)?;
                }
                let () = self.refill_outbound_slots(now)?;
                Ok(())
            }
        }
    }

    pub(in crate::net) fn on_connection_closed(
        &mut self,
        key: ConnectionKey,
    ) -> Result<(), error::FatalError> {
        let Some(handle) = self.net.remove_active_connection(key) else {
            return Ok(());
        };
        let direction = handle.direction.clone();
        let initial_heartbeat_accepted = handle.initial_heartbeat_accepted();
        let known_peer = handle.known_peer.clone();
        drop(handle);
        let now = Instant::now();
        match direction {
            ConnectionDirection::Inbound => {
                if let Some(peer_addr) = known_peer {
                    let () = self.schedule_known_retry(peer_addr, now)?;
                }
                Ok(())
            }
            ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => self.handle_discovered_disconnect(
                key.addr,
                initial_heartbeat_accepted,
                true,
                now,
            ),
            ConnectionDirection::Outbound {
                source: DialSource::Known(source_peer_addr),
            } => {
                let peer_addr = known_peer.unwrap_or(source_peer_addr);
                let () = self.schedule_known_retry(peer_addr, now)?;
                let () = self.refill_outbound_slots(now)?;
                Ok(())
            }
        }
    }

    pub(in crate::net) fn on_connect_requested(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        resolved_addr: ResolvedPeerAddress,
    ) -> Result<(), error::FatalError> {
        let () = self.clear_retry_state(&peer_addr);
        self.dial_known_resolved(
            peer_addr,
            resolved_addr,
            false,
            Instant::now(),
        )
    }

    pub(in crate::net) fn on_manual_disconnect(
        &mut self,
        was_outbound: bool,
    ) -> Result<(), error::FatalError> {
        if was_outbound {
            let () = self.refill_outbound_slots(Instant::now())?;
        }
        Ok(())
    }

    pub(in crate::net) fn on_peer_forgotten(
        &mut self,
        peer_addr: CanonicalPeerAddress,
    ) {
        let () = self.clear_retry_state(&peer_addr);
    }

    pub(in crate::net) fn on_invalid_peer(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        was_outbound: bool,
    ) -> Result<(), error::FatalError> {
        let () = self.clear_retry_state(&peer_addr);
        if was_outbound {
            let () = self.refill_outbound_slots(Instant::now())?;
        }
        Ok(())
    }
}
