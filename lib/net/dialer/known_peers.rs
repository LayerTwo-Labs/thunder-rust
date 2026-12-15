use std::{
    collections::hash_map,
    net::{IpAddr, SocketAddr},
    time::{Duration, Instant},
};

use error_fatality::{Nested as _, Split};
use fallible_iterator::FallibleIterator;
use sneed::{DbError, EnvError};

use crate::{
    net::{
        CanonicalPeerAddress, CanonicalSocketAddr,
        dialer::{Dialer, PendingDialKind, PendingDialReady},
        error,
    },
    types::net::ResolvedPeerAddress,
    util::ErrorChain,
};

impl Dialer {
    pub(in crate::net::dialer) fn schedule_known_retry(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        if !self.is_known_peer(&peer_addr)? {
            return Ok(());
        }
        let delay = self.next_reconnect_delay(peer_addr.clone(), now);
        tracing::info!(
            %peer_addr,
            ?delay,
            "reconnecting to peer after delay"
        );
        let ip_addr = match peer_addr.host() {
            url::Host::Domain(_) => {
                let () = self.schedule_resolve_and_dial(
                    peer_addr,
                    PendingDialKind::Retry,
                    delay,
                );
                return Ok(());
            }
            url::Host::Ipv4(ipv4) => IpAddr::V4(*ipv4),
            url::Host::Ipv6(ipv6) => IpAddr::V6(*ipv6),
        };
        let resolved = ResolvedPeerAddress::Static(SocketAddr::new(
            ip_addr,
            peer_addr.as_peer_address().port,
        ));
        let () = self.schedule_dial_resolved(peer_addr, resolved, delay);
        Ok(())
    }

    /// Enqueue DNS resolution tasks for all configured `known_peers`.
    pub(in crate::net) fn start(&mut self) -> Result<(), error::FatalError> {
        let known_peers: Vec<CanonicalPeerAddress> = {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            self.net
                .known_peers
                .iter_keys(&rotxn)
                .map_err(DbError::from)?
                .collect()
                .map_err(DbError::from)?
        };
        for peer_addr in known_peers {
            let () = self.schedule_resolve_and_dial(
                peer_addr,
                PendingDialKind::Startup,
                Duration::ZERO,
            );
        }
        Ok(())
    }

    pub(in crate::net::dialer) fn dial_known_resolved(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        resolved: ResolvedPeerAddress,
        is_startup: bool,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        if !self.is_known_peer(&peer_addr)? {
            if is_startup {
                let () = self.refill_outbound_slots(now)?;
            }
            return Ok(());
        }
        match self
            .net
            .dial_known_peer(self.env.clone(), resolved.clone())
            .into_nested()
        {
            Ok(Ok(())) => Ok(()),
            Ok(Err(non_fatal_err)) => {
                let non_fatal_err: <error::DialPeer as Split>::Jfyi =
                    non_fatal_err;
                match non_fatal_err {
                    error::JfyiDialPeer::AlreadyConnected(
                        error::AlreadyConnected(existing),
                    ) => {
                        let () = self.net.promote_active_peer_to_known(
                            CanonicalSocketAddr::new(existing),
                            peer_addr,
                        );
                    }
                    error::JfyiDialPeer::CidsExhausted => {
                        tracing::warn!(
                            %peer_addr,
                            "failed to dial known peer: {:#}",
                            ErrorChain::new(&non_fatal_err),
                        );
                        let () = self.schedule_known_retry(peer_addr, now)?;
                    }
                    error::JfyiDialPeer::InvalidServerName(_) => {
                        tracing::error!(
                            %peer_addr,
                            "failed to dial known peer: {:#}",
                            ErrorChain::new(&non_fatal_err),
                        );
                    }
                    error::JfyiDialPeer::InvalidRemoteAddress(_)
                    | error::JfyiDialPeer::UnspecifiedPeerIp(_) => {
                        tracing::error!(
                            %peer_addr,
                            "failed to dial known peer: {:#}",
                            ErrorChain::new(&non_fatal_err),
                        );
                        if let (_, Some(next_resolved)) =
                            resolved.pop_first_ip_addr()
                        {
                            let () = self.schedule_dial_resolved(
                                peer_addr,
                                next_resolved,
                                Duration::ZERO,
                            );
                        } else {
                            match peer_addr.host() {
                                url::Host::Domain(_) => {
                                    let () = self
                                        .schedule_known_retry(peer_addr, now)?;
                                }
                                url::Host::Ipv4(_) | url::Host::Ipv6(_) => {}
                            }
                        }
                    }
                }
                if is_startup {
                    let () = self.refill_outbound_slots(now)?;
                }
                Ok(())
            }
            Err(fatal_err) => Err(error::FatalError::DialPeer {
                peer_addr: peer_addr.into_peer_address(),
                source: fatal_err.into(),
            }),
        }
    }

    pub(in crate::net::dialer) fn handle_dial_ready(
        &mut self,
        ready: PendingDialReady,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        let PendingDialReady {
            id,
            peer_addr,
            resolved,
        } = ready;
        let pending = match self.pending.entry(peer_addr.clone()) {
            hash_map::Entry::Occupied(entry) if entry.get().id == id => {
                entry.remove()
            }
            hash_map::Entry::Occupied(_) | hash_map::Entry::Vacant(_) => {
                return Ok(());
            }
        };
        let is_startup = match pending.kind {
            PendingDialKind::Retry => false,
            PendingDialKind::Startup => true,
        };
        match resolved {
            Ok(resolved) => {
                self.dial_known_resolved(peer_addr, resolved, is_startup, now)
            }
            Err(resolve_err) => {
                tracing::error!(
                    %peer_addr,
                    "failed to resolve known peer address: {:#}",
                    ErrorChain::new(&resolve_err),
                );
                let may_retry = match &resolve_err {
                    error::ResolvePeerAddress::Net(_)
                    | error::ResolvePeerAddress::NoIpAddrs { .. } => true,
                    error::ResolvePeerAddress::UnsupportedPeerAddress(_) => {
                        false
                    }
                };
                if may_retry {
                    let () = self.schedule_known_retry(peer_addr, now)?;
                }
                if is_startup {
                    let () = self.refill_outbound_slots(now)?;
                }
                Ok(())
            }
        }
    }
}
