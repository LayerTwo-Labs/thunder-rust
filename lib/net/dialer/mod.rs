//! Unified outbound peer dialing: startup known peers, reconnects, DNS
//! failover, and peer-exchange slot refills.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use futures::{
    StreamExt as _,
    channel::oneshot,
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
        ConnectionKey, DialSource, MAX_KNOWN_OUTBOUND_PEERS, Net,
        error::{self, ResolvePeerAddress},
        peer::{self, error::Recoverable as _},
        peer_exchange::{DiscoveryPool, VerifiedReachablePeers},
        resolve_peer_address_for_families,
    },
    types::net::ResolvedPeerAddress,
    util::{ErrorChain, join_set},
};

mod discovery;
mod known_peers;

pub(in crate::net) type ConnectResultTx =
    oneshot::Sender<Result<(), error::ConnectPeer>>;

/// Reconnect delays for one peer address, so that a connection that keeps
/// failing is retried less and less often instead of retrying at a fixed
/// interval forever.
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

#[derive(Debug)]
struct PendingDial {
    abort_handle: AbortHandle,
    id: DialAttemptId,
    known_aliases: HashSet<CanonicalPeerAddress>,
}

#[derive(Debug)]
pub(in crate::net) struct DialResolution {
    id: DialAttemptId,
    peer_addr: CanonicalPeerAddress,
    resolved: Result<ResolvedPeerAddress, ResolvePeerAddress>,
}

struct ConnectAttempt {
    peer_addr: CanonicalPeerAddress,
    result_tx: ConnectResultTx,
}

struct DisconnectedPeer {
    direction: ConnectionDirection,
    initial_heartbeat_accepted: bool,
    key: ConnectionKey,
    known_aliases: HashSet<CanonicalPeerAddress>,
    received_msg_successfully: bool,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::net::dialer) enum DiscoveredDisconnectKind {
    NonReconnectable,
    Unverified,
    Verified,
}

enum PendingResolution {
    Resolve,
    Resolved(ResolvedPeerAddress),
}

#[derive(Debug)]
pub(in crate::net) enum DialerEvent {
    DialResolved(DialResolution),
    Refill,
    RetryDiscovered(CanonicalSocketAddr),
    TaskError(tokio::task::JoinError),
}

pub(in crate::net) struct Dialer {
    connect_attempts: HashMap<ConnectionKey, ConnectAttempt>,
    connect_results: HashMap<CanonicalPeerAddress, ConnectResultTx>,
    pub(in crate::net) discovery_pool: DiscoveryPool,
    pub(in crate::net) env: Env<heed::WithoutTls>,
    pub(in crate::net) net: Net,
    next_dial_attempt_id: u64,
    pending: HashMap<CanonicalPeerAddress, PendingDial>,
    pending_spawner: join_set::Spawner<DialResolution>,
    reconnect_backoff: HashMap<CanonicalPeerAddress, ReconnectBackoff>,
    retry_spawner: join_set::Spawner<CanonicalSocketAddr>,
    pub(in crate::net) rng: ChaCha20Rng,
    pub(in crate::net) verified_reachable_peers: VerifiedReachablePeers,
}

impl Dialer {
    const IP_FAILOVER_DELAY: Duration = Duration::from_secs(10);
    const MAX_RECONNECT_BACKOFFS: usize = 256;
    const OUTBOUND_REFILL_INTERVAL: Duration = Duration::from_secs(10);

    pub(in crate::net) fn new(
        net: Net,
        env: Env<heed::WithoutTls>,
        verified_reachable_peers: VerifiedReachablePeers,
        rng: ChaCha20Rng,
    ) -> (Self, BoxStream<'static, DialerEvent>) {
        let (pending_spawner, pending_rx) = join_set::new();
        let pending_stream = pending_rx.filter_map(async |res| match res {
            Ok(resolution) => Some(DialerEvent::DialResolved(resolution)),
            Err(err) if err.is_cancelled() => None,
            Err(err) => Some(DialerEvent::TaskError(err)),
        });
        let (retry_spawner, retry_rx) = join_set::new();
        let retry_stream = retry_rx.filter_map(async |res| match res {
            Ok(addr) => Some(DialerEvent::RetryDiscovered(addr)),
            Err(err) if err.is_cancelled() => None,
            Err(err) => Some(DialerEvent::TaskError(err)),
        });
        let refill_stream = {
            let mut ticker = interval(Self::OUTBOUND_REFILL_INTERVAL);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            IntervalStream::new(ticker).map(|_| DialerEvent::Refill)
        };
        let stream = stream::select_all([
            pending_stream.boxed(),
            refill_stream.boxed(),
            retry_stream.boxed(),
        ])
        .boxed();
        let dialer = Self {
            connect_attempts: HashMap::new(),
            connect_results: HashMap::new(),
            discovery_pool: DiscoveryPool::default(),
            env,
            net,
            next_dial_attempt_id: 0,
            pending: HashMap::new(),
            pending_spawner,
            reconnect_backoff: HashMap::new(),
            retry_spawner,
            rng,
            verified_reachable_peers,
        };
        (dialer, stream)
    }

    fn available_known_outbound_slots(&self) -> usize {
        let active =
            Self::known_outbound_connections(&self.net.active_peers.read());
        MAX_KNOWN_OUTBOUND_PEERS
            .saturating_sub(active)
            .saturating_sub(self.pending.len())
    }

    fn is_reconnect_blocked(&self, peer_addr: &CanonicalPeerAddress) -> bool {
        if self.net.reconnect_blocked_peers.read().contains(peer_addr) {
            return true;
        }
        let ip_addr = match peer_addr.host() {
            url::Host::Domain(_) => return false,
            url::Host::Ipv4(ipv4) => std::net::IpAddr::V4(*ipv4),
            url::Host::Ipv6(ipv6) => std::net::IpAddr::V6(*ipv6),
        };
        let addr = CanonicalSocketAddr::new(std::net::SocketAddr::new(
            ip_addr,
            peer_addr.as_peer_address().port,
        ));
        self.net.reconnect_blocked_addrs.read().contains(&addr)
    }

    fn complete_connect_request(
        &mut self,
        peer_addr: &CanonicalPeerAddress,
        result: Result<(), error::ConnectPeer>,
    ) {
        if let Some(result_tx) = self.connect_results.remove(peer_addr) {
            let _send_err: Result<(), Result<(), error::ConnectPeer>> =
                result_tx.send(result);
        } else {
            drop(result);
        }
    }

    fn complete_connect_attempt(
        &mut self,
        key: ConnectionKey,
        result: Result<(), error::ConnectPeer>,
    ) {
        if let Some(attempt) = self.connect_attempts.remove(&key) {
            let _send_err: Result<(), Result<(), error::ConnectPeer>> =
                attempt.result_tx.send(result);
        } else {
            drop(result);
        }
    }

    fn has_connect_attempt(&self, peer_addr: &CanonicalPeerAddress) -> bool {
        self.connect_results.contains_key(peer_addr)
            || self
                .connect_attempts
                .values()
                .any(|attempt| &attempt.peer_addr == peer_addr)
    }

    fn preferred_reconnect_address(
        source: &CanonicalPeerAddress,
        known_aliases: &HashSet<CanonicalPeerAddress>,
    ) -> Option<CanonicalPeerAddress> {
        if known_aliases.contains(source) {
            Some(source.clone())
        } else {
            known_aliases.iter().next().cloned()
        }
    }

    fn is_pending_dial(&self, addr: CanonicalSocketAddr) -> bool {
        let peer_addr = CanonicalPeerAddress::from(addr);
        self.pending.contains_key(&peer_addr)
            || self
                .pending
                .values()
                .any(|pending| pending.known_aliases.contains(&peer_addr))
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

    fn remove_pending_alias(&mut self, peer_addr: &CanonicalPeerAddress) {
        let affected: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, pending)| pending.known_aliases.contains(peer_addr))
            .map(|(primary, _)| primary.clone())
            .collect();
        for primary in affected {
            if primary == *peer_addr {
                let () = self.cancel_pending(&primary);
            } else if let Some(pending) = self.pending.get_mut(&primary) {
                let _: bool = pending.known_aliases.remove(peer_addr);
            }
        }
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

    fn schedule_dial(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        mut known_aliases: HashSet<CanonicalPeerAddress>,
        delay: Duration,
        resolution: PendingResolution,
    ) {
        let () = self.cancel_pending(&peer_addr);
        if self.is_reconnect_blocked(&peer_addr)
            || self.available_known_outbound_slots() == 0
        {
            return;
        }
        let _: bool = known_aliases.insert(peer_addr.clone());
        let id = self.next_id();
        let dns_resolver = Arc::clone(&self.net.dns_resolver);
        let ip_families = self.net.ip_families;
        let task_peer_addr = peer_addr.clone();
        if let Some(abort_handle) = self.pending_spawner.spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let resolved = match resolution {
                PendingResolution::Resolve => {
                    tracing::trace!(
                        "resolving known peer address at {task_peer_addr}"
                    );
                    resolve_peer_address_for_families(
                        &dns_resolver,
                        ip_families,
                        task_peer_addr.as_peer_address().clone(),
                    )
                    .await
                }
                PendingResolution::Resolved(resolved) => Ok(resolved),
            };
            DialResolution {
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
                    known_aliases,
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
            DialerEvent::DialResolved(resolution) => {
                self.handle_dial_resolved(resolution, now)
            }
            DialerEvent::Refill => {
                let () = self.pump_known_dials()?;
                self.refill_outbound_slots(now)
            }
            DialerEvent::RetryDiscovered(addr) => {
                tracing::trace!(%addr, "retrying discovered dial");
                self.refill_outbound_slots(now)
            }
            DialerEvent::TaskError(err) => {
                Err(error::FatalError::DialTask(err))
            }
        }
    }

    pub(in crate::net::dialer) fn schedule_discovered_retry(
        &mut self,
        addr: CanonicalSocketAddr,
        delay: Duration,
    ) {
        let _abort_handle: Option<AbortHandle> =
            self.retry_spawner.spawn(async move {
                tokio::time::sleep(delay).await;
                addr
            });
    }

    pub(in crate::net) fn on_peer_connected(&mut self, key: ConnectionKey) {
        let () = self.complete_connect_attempt(key, Ok(()));
    }

    fn take_disconnected_peer(
        &mut self,
        key: ConnectionKey,
    ) -> Option<DisconnectedPeer> {
        let handle = self.net.remove_active_connection(key)?;
        let disconnected = DisconnectedPeer {
            direction: handle.direction.clone(),
            initial_heartbeat_accepted: handle.initial_heartbeat_accepted(),
            key,
            known_aliases: handle.known_aliases.clone(),
            received_msg_successfully: handle.received_msg_successfully(),
        };
        drop(handle);
        Some(disconnected)
    }

    fn dispatch_disconnect(
        &mut self,
        disconnected: DisconnectedPeer,
        resolved_peer_addr: Option<ResolvedPeerAddress>,
        may_reconnect: bool,
    ) -> Result<(), error::FatalError> {
        let DisconnectedPeer {
            direction,
            initial_heartbeat_accepted,
            key,
            known_aliases,
            received_msg_successfully,
        } = disconnected;
        let now = Instant::now();
        match direction {
            ConnectionDirection::Inbound => {
                if !may_reconnect {
                    let () = self.forget_discovered_peer(key.addr)?;
                    for peer_addr in &known_aliases {
                        let () = self.clear_retry_state(peer_addr);
                        let _: bool = self
                            .net
                            .reconnect_blocked_peers
                            .write()
                            .insert(peer_addr.clone());
                    }
                } else if let Some(peer_addr) = known_aliases.iter().next() {
                    let () = self.schedule_known_retry(
                        peer_addr.clone(),
                        known_aliases,
                        now,
                    )?;
                }
                tracing::debug!(%key, "inbound peer disconnected");
                Ok(())
            }
            ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => {
                let disconnect_kind = if !may_reconnect {
                    DiscoveredDisconnectKind::NonReconnectable
                } else if initial_heartbeat_accepted {
                    DiscoveredDisconnectKind::Verified
                } else {
                    DiscoveredDisconnectKind::Unverified
                };
                self.handle_discovered_disconnect(
                    key.addr,
                    known_aliases,
                    disconnect_kind,
                    now,
                )
            }
            ConnectionDirection::Outbound {
                source: DialSource::Known(source_peer_addr),
            } => {
                if !may_reconnect {
                    let () = self.forget_discovered_peer(key.addr)?;
                    for peer_addr in &known_aliases {
                        let () = self.clear_retry_state(peer_addr);
                        let _: bool = self
                            .net
                            .reconnect_blocked_peers
                            .write()
                            .insert(peer_addr.clone());
                    }
                } else if let Some(peer_addr) =
                    Self::preferred_reconnect_address(
                        &source_peer_addr,
                        &known_aliases,
                    )
                {
                    if !received_msg_successfully
                        && peer_addr == source_peer_addr
                        && let Some(resolved_peer_addr) = resolved_peer_addr
                        && let (_, Some(next_resolved_addr)) =
                            resolved_peer_addr.pop_first_ip_addr()
                        && self.is_known_peer(&peer_addr)?
                    {
                        let () = self.schedule_dial(
                            peer_addr,
                            known_aliases,
                            Self::IP_FAILOVER_DELAY,
                            PendingResolution::Resolved(next_resolved_addr),
                        );
                    } else {
                        let () = self.schedule_known_retry(
                            peer_addr,
                            known_aliases,
                            now,
                        )?;
                    }
                }
                let () = self.refill_outbound_slots(now)?;
                Ok(())
            }
        }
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
        let may_reconnect = err.may_reconnect();
        let Some(disconnected) = self.take_disconnected_peer(key) else {
            return Ok(());
        };
        let () = self.complete_connect_attempt(
            key,
            Err(error::ConnectPeer::Connection(Box::new(err))),
        );
        self.dispatch_disconnect(
            disconnected,
            Some(resolved_peer_addr),
            may_reconnect,
        )
    }

    pub(in crate::net) fn on_connection_closed(
        &mut self,
        key: ConnectionKey,
    ) -> Result<(), error::FatalError> {
        let Some(disconnected) = self.take_disconnected_peer(key) else {
            return Ok(());
        };
        let () = self.complete_connect_attempt(
            key,
            Err(error::ConnectPeer::ConnectionClosed),
        );
        self.dispatch_disconnect(disconnected, None, true)
    }

    pub(in crate::net) fn on_connect_requested(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        resolved_addr: ResolvedPeerAddress,
        result_tx: ConnectResultTx,
    ) -> Result<(), error::FatalError> {
        let _: bool =
            self.net.reconnect_blocked_peers.write().remove(&peer_addr);
        for ip_addr in resolved_addr.ip_addrs() {
            let addr = CanonicalSocketAddr::new(std::net::SocketAddr::new(
                ip_addr,
                resolved_addr.port(),
            ));
            let _: bool =
                self.net.reconnect_blocked_addrs.write().remove(&addr);
        }
        let () = self.remove_pending_alias(&peer_addr);
        if self.has_connect_attempt(&peer_addr) {
            let _send_err: Result<(), Result<(), error::ConnectPeer>> =
                result_tx.send(Err(error::ConnectPeer::AlreadyConnecting(
                    peer_addr.to_string(),
                )));
            return Ok(());
        }
        let _previous: Option<ConnectResultTx> =
            self.connect_results.insert(peer_addr.clone(), result_tx);
        if self.available_known_outbound_slots() == 0
            && self
                .net
                .active_connection_for_resolved(&resolved_addr)
                .is_none()
        {
            let () = self.complete_connect_request(
                &peer_addr,
                Err(error::ConnectPeer::KnownOutboundSlotsFull),
            );
            return Ok(());
        }
        match self.dial_known_resolved(
            peer_addr.clone(),
            resolved_addr,
            HashSet::from([peer_addr.clone()]),
            Instant::now(),
        ) {
            Ok(Ok(Some(key))) => {
                if let Some(result_tx) = self.connect_results.remove(&peer_addr)
                {
                    let _previous = self.connect_attempts.insert(
                        key,
                        ConnectAttempt {
                            peer_addr,
                            result_tx,
                        },
                    );
                }
                Ok(())
            }
            Ok(Ok(None)) => {
                let () = self.complete_connect_request(
                    &peer_addr,
                    Err(error::ConnectPeer::PeerForgotten),
                );
                Ok(())
            }
            Ok(Err(connect_err)) => {
                let () =
                    self.complete_connect_request(&peer_addr, Err(connect_err));
                Ok(())
            }
            Err(fatal_err) => {
                let () = self.complete_connect_request(
                    &peer_addr,
                    Err(error::ConnectPeer::DriverStopped),
                );
                Err(fatal_err)
            }
        }
    }

    pub(in crate::net) fn on_manual_disconnect(
        &mut self,
        key: ConnectionKey,
        known_aliases: HashSet<CanonicalPeerAddress>,
        was_discovered: bool,
        was_outbound: bool,
    ) -> Result<(), error::FatalError> {
        if was_discovered {
            let () = self
                .discovery_pool
                .record_cooldown(key.addr, Instant::now());
        }
        let () = self.complete_connect_attempt(
            key,
            Err(error::ConnectPeer::ConnectionClosed),
        );
        for peer_addr in known_aliases {
            let () = self.remove_pending_alias(&peer_addr);
        }
        if was_outbound {
            let () = self.refill_outbound_slots(Instant::now())?;
        }
        let () = self.pump_known_dials()?;
        Ok(())
    }

    pub(in crate::net) fn on_peer_forgotten(
        &mut self,
        peer_addr: CanonicalPeerAddress,
    ) {
        let () = self.net.remove_known_alias(&peer_addr);
        let () = self.remove_pending_alias(&peer_addr);
    }

    pub(in crate::net) fn on_invalid_peer(
        &mut self,
        key: ConnectionKey,
        known_aliases: HashSet<CanonicalPeerAddress>,
        was_outbound: bool,
    ) -> Result<(), error::FatalError> {
        let () = self.forget_discovered_peer(key.addr)?;
        for peer_addr in known_aliases {
            let () = self.clear_retry_state(&peer_addr);
            let _: bool =
                self.net.reconnect_blocked_peers.write().insert(peer_addr);
        }
        if was_outbound {
            let () = self.refill_outbound_slots(Instant::now())?;
        }
        Ok(())
    }
}
