//! Peer discovery over established Thunder connections.

use std::{
    collections::{HashSet, VecDeque},
    net::SocketAddr,
    time::{Duration, Instant},
};

use rand::seq::SliceRandom as _;
use sneed::{DbError, EnvError, RwTxnError};

use crate::{
    net::{
        ActivePeers, CanonicalSocketAddr, ConnectionDirection, ConnectionKey,
        DialSource, PeerRequest, dialer::Dialer, error,
        peer_message::GetPeersRequest,
    },
    types::Network,
};

mod address_policy;
mod discovery_pool;
mod verified_reachable_peers;

pub(in crate::net) use address_policy::{ExchangeableSocketAddr, NetGroup};
pub(in crate::net) use discovery_pool::DiscoveryPool;
pub(in crate::net) use verified_reachable_peers::{
    UnixTimestampSecs, VerifiedReachablePeers,
};

pub(in crate::net) const MAX_CONCURRENT_DISCOVERED_DIALS: usize = 2;

/// Rolling rate limiter and deduplicator for peer announcements on a single
/// connection in one direction. Duplicates within the window are ignored
/// without consuming quota.
#[derive(Debug, Default)]
pub(in crate::net) struct AnnouncementRateLimiter(
    VecDeque<(Instant, CanonicalSocketAddr)>,
);

impl AnnouncementRateLimiter {
    const INTERVAL: Duration = Duration::from_secs(60);
    const MAX: usize = 16;

    pub(in crate::net) fn try_allow(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> bool {
        while self.0.front().is_some_and(|(time, _)| {
            now.saturating_duration_since(*time) >= Self::INTERVAL
        }) {
            let _expired = self.0.pop_front();
        }
        if self.0.len() >= Self::MAX
            || self.0.iter().any(|(_, recent)| *recent == addr)
        {
            return false;
        }
        self.0.push_back((now, addr));
        true
    }
}

/// Select up to [`GetPeersRequest::MAX_ADDRS_PER_RESPONSE`] addresses for a
/// `GetPeers` response. Outbound peers whose initial heartbeat was accepted are
/// prioritized; remaining slots are filled from listening inbound peers whose
/// initial heartbeat was accepted, keeping at most one address per non-loopback
/// [`NetGroup`] across the combined response.
pub(in crate::net) fn select_peers<R>(
    active_peers: &ActivePeers,
    network: Network,
    requester: CanonicalSocketAddr,
    rng: &mut R,
) -> Vec<SocketAddr>
where
    R: rand::CryptoRng,
{
    let mut outbound_peers = Vec::new();
    let mut listening_inbound_peers = Vec::new();
    for (&addr, handle) in active_peers {
        let Some(exchangeable) =
            ExchangeableSocketAddr::for_peer(network, requester, addr)
        else {
            continue;
        };
        let stage = handle.stage.load();
        match handle.direction {
            ConnectionDirection::Outbound { .. } => {
                if stage.initial_heartbeat_accepted() {
                    outbound_peers.push(exchangeable.canonical_socket_addr());
                }
            }
            ConnectionDirection::Inbound => {
                if stage.peer_is_listening() {
                    listening_inbound_peers
                        .push(exchangeable.canonical_socket_addr());
                }
            }
        }
    }
    outbound_peers.shuffle(rng);
    listening_inbound_peers.shuffle(rng);
    let mut peers = Vec::with_capacity(GetPeersRequest::MAX_ADDRS_PER_RESPONSE);
    let mut seen_groups = HashSet::new();
    for addr in outbound_peers.into_iter().chain(listening_inbound_peers) {
        if peers.len() >= GetPeersRequest::MAX_ADDRS_PER_RESPONSE {
            break;
        }
        if NetGroup::from_addr(addr)
            .is_none_or(|group| seen_groups.insert(group))
        {
            peers.push(addr.socket_addr());
        }
    }
    peers
}

impl Dialer {
    pub(in crate::net) fn known_outbound_connections(
        active_peers: &ActivePeers,
    ) -> usize {
        active_peers
            .values()
            .filter(|handle| handle.is_known_outbound())
            .count()
    }

    pub(in crate::net) fn available_discovered_outbound_slots(
        active_peers: &ActivePeers,
    ) -> usize {
        const TARGET_DISCOVERED_OUTBOUND_PEERS: usize = 8;
        let outbound = active_peers
            .values()
            .filter(|handle| handle.is_discovered_outbound())
            .count();
        TARGET_DISCOVERED_OUTBOUND_PEERS.saturating_sub(outbound)
    }

    pub(in crate::net) fn has_outbound_netgroup(
        active_peers: &ActivePeers,
        addr: CanonicalSocketAddr,
    ) -> bool {
        let Some(target_group) = NetGroup::from_addr(addr) else {
            return false;
        };
        active_peers.iter().any(|(&peer_addr, handle)| {
            handle.is_outbound()
                && NetGroup::from_addr(peer_addr) == Some(target_group)
        })
    }

    pub(in crate::net) fn is_self_addr(
        &self,
        addr: CanonicalSocketAddr,
    ) -> bool {
        if self.net.confirmed_self_addrs.lock().contains(&addr) {
            return true;
        }
        if self.net.listen_addr.ip().is_unspecified() {
            self.net.ip_families.supports(addr)
                && addr.ip().is_loopback()
                && addr.port() == self.net.listen_addr.port()
        } else {
            self.net.listen_addr == addr
        }
    }

    /// Remove `addr` from the untried and verified-reachable peer lists after a
    /// non-recoverable peer-exchange disconnect.
    pub(in crate::net) fn forget_discovered_peer(
        &mut self,
        addr: CanonicalSocketAddr,
    ) -> Result<(), error::FatalError> {
        let () = self.discovery_pool.evict_and_cooldown(addr, Instant::now());
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let _: bool = self.verified_reachable_peers.delete(&mut rwtxn, addr)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// Record a pre-heartbeat dial failure for a discovered peer. Applies
    /// exponential cooldown while we have an active peer with an accepted
    /// initial heartbeat, and evicts stale entries from
    /// `verified_reachable_peers` once they have failed repeatedly after going
    /// unverified long enough to become stale.
    pub(in crate::net) fn record_discovered_dial_failure(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        const MAX_VERIFIED_REACHABLE_FAILURES: u8 = 10;
        const MIN_VERIFIED_REACHABLE_FAIL_AGE: Duration =
            Duration::from_secs(7 * 24 * 60 * 60);
        let has_accepted_peer = self
            .net
            .active_peers
            .read()
            .values()
            .any(|handle| handle.initial_heartbeat_accepted());
        if !has_accepted_peer {
            let () = self.discovery_pool.record_cooldown(addr, now);
            return Ok(());
        }
        let failed_attempts = self.discovery_pool.record_failure(addr, now);
        if failed_attempts >= MAX_VERIFIED_REACHABLE_FAILURES {
            let now = UnixTimestampSecs::now();
            let is_stale_verified_reachable = {
                let rotxn = self.env.read_txn().map_err(EnvError::from)?;
                self.verified_reachable_peers
                    .try_get(&rotxn, addr)?
                    .is_some_and(|last_success_at| {
                        now.and_then(|now| now.elapsed_since(last_success_at))
                            .is_some_and(|age| {
                                age >= MIN_VERIFIED_REACHABLE_FAIL_AGE
                            })
                    })
            };
            if is_stale_verified_reachable {
                let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
                let _: bool =
                    self.verified_reachable_peers.delete(&mut rwtxn, addr)?;
                rwtxn.commit().map_err(RwTxnError::from)?;
            }
        }
        Ok(())
    }

    fn record_verified_reachable(
        &mut self,
        addr: CanonicalSocketAddr,
    ) -> Result<(), error::FatalError> {
        let () = self.discovery_pool.mark_verified_reachable(addr);
        if let Some(last_success_at) = UnixTimestampSecs::now() {
            let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
            let () = self.verified_reachable_peers.put(
                &mut rwtxn,
                addr,
                last_success_at,
            )?;
            rwtxn.commit().map_err(RwTxnError::from)?;
        }
        Ok(())
    }

    /// Forward `addr` to a bounded random subset (`ANNOUNCEMENT_FANOUT`) of
    /// active peers with an accepted initial heartbeat that support peer
    /// exchange.
    fn announce_peer(&mut self, addr: CanonicalSocketAddr) {
        const ANNOUNCEMENT_FANOUT: usize = 2;
        // Collect recipients under the read lock, then drop it before pushing
        // messages (which also acquires a read lock).
        let mut recipients: Vec<ConnectionKey> = {
            let active_peers_read = self.net.active_peers.read();
            active_peers_read
                .iter()
                .filter_map(|(&peer, handle)| {
                    if !handle.supports_peer_exchange() {
                        return None;
                    }
                    let _: ExchangeableSocketAddr =
                        ExchangeableSocketAddr::for_peer(
                            self.net.network,
                            peer,
                            addr,
                        )?;
                    Some(ConnectionKey {
                        addr: peer,
                        id: handle.id,
                    })
                })
                .collect()
        };
        recipients.shuffle(&mut self.rng);
        recipients.truncate(ANNOUNCEMENT_FANOUT);
        for recipient in recipients {
            let msg = PeerRequest::AnnouncePeer(addr.socket_addr());
            let _: bool = self.net.push_internal_message(msg.into(), recipient);
        }
    }

    pub(in crate::net) fn on_peer_listening(&mut self, key: ConnectionKey) {
        if self.net.has_active_connection(key) {
            let () = self.announce_peer(key.addr);
        }
    }

    pub(in crate::net) fn on_initial_heartbeat_accepted(
        &mut self,
        key: ConnectionKey,
    ) -> Result<(), error::FatalError> {
        let outbound_discovered = {
            let active_peers_read = self.net.active_peers.read();
            let Some(handle) = active_peers_read.get(&key.addr) else {
                return Ok(());
            };
            if handle.id != key.id {
                return Ok(());
            }
            match &handle.direction {
                ConnectionDirection::Inbound => None,
                ConnectionDirection::Outbound { source } => match source {
                    DialSource::Discovered => Some(true),
                    DialSource::Known(_) => Some(false),
                },
            }
        };
        let is_discovered = match outbound_discovered {
            Some(is_discovered) => is_discovered,
            None => {
                if !self.discovery_pool.has_dial_attempt(key.addr) {
                    return Ok(());
                }
                true
            }
        };
        let _: bool = self.net.take_simultaneous_dial(key.addr);
        if is_discovered {
            let () = self.record_verified_reachable(key.addr)?;
        } else {
            let () = self.discovery_pool.mark_verified_reachable(key.addr);
        }
        let () = self.announce_peer(key.addr);
        Ok(())
    }

    /// Filter and insert discovered candidate addresses into the untried pool.
    /// Returns the number of newly inserted addresses.
    pub(in crate::net) fn add_untried_peers(
        &mut self,
        from_peer: CanonicalSocketAddr,
        candidates: HashSet<CanonicalSocketAddr>,
        now: Instant,
    ) -> Result<usize, error::FatalError> {
        let candidate_addrs: Vec<ExchangeableSocketAddr> = {
            let active_peers_read = self.net.active_peers.read();
            candidates
                .into_iter()
                .filter_map(|addr| {
                    let exchangeable = ExchangeableSocketAddr::for_peer(
                        self.net.network,
                        from_peer,
                        addr,
                    )?;
                    let canonical = exchangeable.canonical_socket_addr();
                    (self.net.ip_families.supports(canonical)
                        && !self.is_self_addr(canonical)
                        && !active_peers_read.contains_key(&canonical))
                    .then_some(exchangeable)
                })
                .collect()
        };
        if candidate_addrs.is_empty() {
            return Ok(0);
        }
        let valid: Vec<ExchangeableSocketAddr> = {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            let mut valid = Vec::with_capacity(candidate_addrs.len());
            for exchangeable in candidate_addrs {
                let canonical = exchangeable.canonical_socket_addr();
                if self
                    .net
                    .known_peers
                    .contains_key(&rotxn, &canonical.into())
                    .map_err(DbError::from)?
                    || self
                        .verified_reachable_peers
                        .contains(&rotxn, canonical)?
                {
                    continue;
                }
                valid.push(exchangeable);
            }
            valid
        };
        if valid.is_empty() {
            return Ok(0);
        }
        let mut inserted = 0;
        for exchangeable in valid {
            if self.discovery_pool.insert_untried(
                from_peer,
                exchangeable,
                now,
                &mut self.rng,
            ) {
                inserted += 1;
            }
        }
        Ok(inserted)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::{Ipv4Addr, SocketAddr},
        time::{Duration, Instant},
    };

    use crate::net::{
        CanonicalSocketAddr, peer_exchange::AnnouncementRateLimiter,
    };

    #[test]
    fn announcements_share_a_rolling_quota_and_ignore_duplicates() {
        let mut limiter = AnnouncementRateLimiter::default();
        let now = Instant::now();
        let addr = |port| {
            CanonicalSocketAddr::new(SocketAddr::from((
                Ipv4Addr::LOCALHOST,
                port,
            )))
        };
        let mapped = Ipv4Addr::LOCALHOST.to_ipv6_mapped();
        assert!(limiter.try_allow(addr(4000), now));
        assert!(
            !limiter.try_allow(
                CanonicalSocketAddr::new((mapped, 4000).into()),
                now,
            )
        );
        for port in 4001..(4000 + AnnouncementRateLimiter::MAX as u16) {
            assert!(
                limiter.try_allow(addr(port), now + Duration::from_secs(1))
            );
        }
        assert!(!limiter.try_allow(addr(5000), now + Duration::from_secs(59)));
        // Only the first slot has expired.
        assert!(limiter.try_allow(addr(4000), now + Duration::from_secs(60)));
        assert!(!limiter.try_allow(addr(5000), now + Duration::from_secs(60)));
    }
}
