use std::{
    collections::{HashSet, hash_map},
    net::{IpAddr, SocketAddr},
    time::{Duration, Instant},
};

use error_fatality::{Nested as _, Split};
use fallible_iterator::FallibleIterator;
use sneed::{DbError, EnvError};

use crate::{
    net::{
        CanonicalPeerAddress, CanonicalSocketAddr, ConnectionKey,
        dialer::{DialResolution, Dialer, PendingResolution},
        error,
    },
    types::net::ResolvedPeerAddress,
    util::ErrorChain,
};

impl Dialer {
    pub(in crate::net::dialer) fn schedule_known_retry(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        known_aliases: HashSet<CanonicalPeerAddress>,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        if !self.is_known_peer(&peer_addr)?
            || self.is_reconnect_blocked(&peer_addr)
        {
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
                let () = self.schedule_dial(
                    peer_addr,
                    known_aliases,
                    delay,
                    PendingResolution::Resolve,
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
        let () = self.schedule_dial(
            peer_addr,
            known_aliases,
            delay,
            PendingResolution::Resolved(resolved),
        );
        Ok(())
    }

    fn is_known_peer_associated(
        &self,
        peer_addr: &CanonicalPeerAddress,
    ) -> bool {
        self.net
            .active_peers
            .read()
            .values()
            .any(|handle| handle.known_aliases.contains(peer_addr))
            || self
                .pending
                .values()
                .any(|pending| pending.known_aliases.contains(peer_addr))
    }

    pub(in crate::net) fn pump_known_dials(
        &mut self,
    ) -> Result<(), error::FatalError> {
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
            if self.available_known_outbound_slots() == 0 {
                break;
            }
            if self.is_reconnect_blocked(&peer_addr)
                || self.is_known_peer_associated(&peer_addr)
            {
                continue;
            }
            let () = self.schedule_dial(
                peer_addr.clone(),
                HashSet::from([peer_addr]),
                Duration::ZERO,
                PendingResolution::Resolve,
            );
        }
        Ok(())
    }

    pub(in crate::net) fn start(&mut self) -> Result<(), error::FatalError> {
        self.pump_known_dials()
    }

    fn handle_nonfatal_dial_error(
        &mut self,
        non_fatal_err: &<error::DialPeer as Split>::Jfyi,
        peer_addr: &CanonicalPeerAddress,
        resolved: ResolvedPeerAddress,
        known_aliases: HashSet<CanonicalPeerAddress>,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        match non_fatal_err {
            error::JfyiDialPeer::AlreadyConnected(error::AlreadyConnected(
                existing,
            )) => {
                for known_alias in &known_aliases {
                    let () = self.net.promote_active_peer_to_known(
                        CanonicalSocketAddr::new(*existing),
                        known_alias.clone(),
                        self.pending.len(),
                    );
                }
            }
            error::JfyiDialPeer::CidsExhausted => {
                tracing::warn!(
                    %peer_addr,
                    "failed to dial known peer: {:#}",
                    ErrorChain::new(non_fatal_err),
                );
                let () = self.schedule_known_retry(
                    peer_addr.clone(),
                    known_aliases,
                    now,
                )?;
            }
            error::JfyiDialPeer::InvalidServerName(_) => {
                tracing::error!(
                    %peer_addr,
                    "failed to dial known peer: {:#}",
                    ErrorChain::new(non_fatal_err),
                );
                let _: bool = self
                    .net
                    .reconnect_blocked_peers
                    .write()
                    .insert(peer_addr.clone());
            }
            error::JfyiDialPeer::ReconnectBlocked => {}
            error::JfyiDialPeer::InvalidRemoteAddress(_)
            | error::JfyiDialPeer::UnspecifiedPeerIp(_) => {
                tracing::error!(
                    %peer_addr,
                    "failed to dial known peer: {:#}",
                    ErrorChain::new(non_fatal_err),
                );
                if let (_, Some(next_resolved)) = resolved.pop_first_ip_addr() {
                    let () = self.schedule_dial(
                        peer_addr.clone(),
                        known_aliases,
                        Duration::ZERO,
                        PendingResolution::Resolved(next_resolved),
                    );
                } else {
                    match peer_addr.host() {
                        url::Host::Domain(_) => {
                            let () = self.schedule_known_retry(
                                peer_addr.clone(),
                                known_aliases,
                                now,
                            )?;
                        }
                        url::Host::Ipv4(_) | url::Host::Ipv6(_) => {
                            let _: bool = self
                                .net
                                .reconnect_blocked_peers
                                .write()
                                .insert(peer_addr.clone());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(in crate::net::dialer) fn dial_known_resolved(
        &mut self,
        peer_addr: CanonicalPeerAddress,
        resolved: ResolvedPeerAddress,
        known_aliases: HashSet<CanonicalPeerAddress>,
        now: Instant,
    ) -> Result<
        Result<Option<ConnectionKey>, error::ConnectPeer>,
        error::FatalError,
    > {
        if !self.is_known_peer(&peer_addr)?
            || self.is_reconnect_blocked(&peer_addr)
        {
            return Ok(Ok(None));
        }
        if self.available_known_outbound_slots() == 0
            && self.net.active_connection_for_resolved(&resolved).is_none()
        {
            return Ok(Err(error::ConnectPeer::KnownOutboundSlotsFull));
        }
        match self
            .net
            .dial_known_peer(
                self.env.clone(),
                peer_addr.clone(),
                resolved.clone(),
                known_aliases.clone(),
            )
            .into_nested()
        {
            Ok(Ok(key)) => Ok(Ok(Some(key))),
            Ok(Err(non_fatal_err)) => {
                let non_fatal_err: <error::DialPeer as Split>::Jfyi =
                    non_fatal_err;
                let () = self.handle_nonfatal_dial_error(
                    &non_fatal_err,
                    &peer_addr,
                    resolved,
                    known_aliases,
                    now,
                )?;
                let dial_err = match non_fatal_err {
                    error::JfyiDialPeer::AlreadyConnected(err) => {
                        error::DialPeer::AlreadyConnected(err)
                    }
                    error::JfyiDialPeer::CidsExhausted => {
                        error::DialPeer::CidsExhausted
                    }
                    error::JfyiDialPeer::InvalidRemoteAddress(addr) => {
                        error::DialPeer::InvalidRemoteAddress(addr)
                    }
                    error::JfyiDialPeer::InvalidServerName(name) => {
                        error::DialPeer::InvalidServerName(name)
                    }
                    error::JfyiDialPeer::ReconnectBlocked => {
                        error::DialPeer::ReconnectBlocked
                    }
                    error::JfyiDialPeer::UnspecifiedPeerIp(ip) => {
                        error::DialPeer::UnspecifiedPeerIp(ip)
                    }
                };
                Ok(Err(error::ConnectPeer::Dial(dial_err)))
            }
            Err(fatal_err) => Err(error::FatalError::DialPeer {
                peer_addr: peer_addr.into_peer_address(),
                source: fatal_err.into(),
            }),
        }
    }

    pub(in crate::net::dialer) fn handle_dial_resolved(
        &mut self,
        resolution: DialResolution,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        let DialResolution {
            id,
            peer_addr,
            resolved,
        } = resolution;
        let pending = match self.pending.entry(peer_addr.clone()) {
            hash_map::Entry::Occupied(entry) if entry.get().id == id => {
                entry.remove()
            }
            hash_map::Entry::Occupied(_) | hash_map::Entry::Vacant(_) => {
                return Ok(());
            }
        };
        match resolved {
            Ok(resolved) => {
                let _dial_result: Result<
                    Option<ConnectionKey>,
                    error::ConnectPeer,
                > = self.dial_known_resolved(
                    peer_addr,
                    resolved,
                    pending.known_aliases,
                    now,
                )?;
                Ok(())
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
                    let () = self.schedule_known_retry(
                        peer_addr,
                        pending.known_aliases,
                        now,
                    )?;
                } else {
                    let _: bool = self
                        .net
                        .reconnect_blocked_peers
                        .write()
                        .insert(peer_addr);
                }
                Ok(())
            }
        }
    }
}
