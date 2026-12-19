//! Peer discovery over established Thunder connections.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    net::{IpAddr, SocketAddr},
    time::{Duration, Instant, SystemTime},
};

use error_fatality::{Nested as _, Split};
use fallible_iterator::FallibleIterator;
use heed::types::SerdeBincode;
use indexmap::{IndexMap, IndexSet};
use rand::{RngExt as _, seq::SliceRandom as _};
use sneed::{DatabaseUnique, DbError, Env, EnvError, RoTxn, RwTxn};

use crate::{
    net::{
        ActivePeers, ConnectionDirection, DialSource, Error, Net, PeerRequest,
        error, peer_message::GetPeersRequest,
    },
    types::{
        Network,
        net::{PeerAddress, ResolvedPeerAddress},
    },
    util::ErrorChain,
};

pub(in crate::net) const MAX_CONCURRENT_PEER_EXCHANGE_DIALS: usize = 2;

pub(in crate::net) fn canonical_addr(addr: SocketAddr) -> SocketAddr {
    SocketAddr::new(addr.ip().to_canonical(), addr.port())
}

/// Rolling rate limiter and deduplicator for peer announcements on a single
/// connection in one direction. Duplicates within the window are ignored
/// without consuming quota.
#[derive(Debug, Default)]
pub(in crate::net) struct AnnouncementRateLimiter(
    VecDeque<(Instant, SocketAddr)>,
);

impl AnnouncementRateLimiter {
    const INTERVAL: Duration = Duration::from_secs(60);
    const MAX: usize = 16;

    pub(in crate::net) fn try_allow(
        &mut self,
        addr: SocketAddr,
        now: Instant,
    ) -> bool {
        let addr = canonical_addr(addr);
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

/// A canonical [`SocketAddr`] that may be exchanged over peer discovery.
///
/// Only public unicast addresses are allowed, except loopback addresses
/// exchanged with another loopback `exchange_peer` (or loaded locally when
/// `exchange_peer` is `None`) on regtest. `exchange_peer` is also excluded
/// from receiving its own address.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub(in crate::net) struct ExchangeableSocketAddr(SocketAddr);

impl From<ExchangeableSocketAddr> for SocketAddr {
    fn from(addr: ExchangeableSocketAddr) -> Self {
        addr.0
    }
}

impl ExchangeableSocketAddr {
    pub(in crate::net) fn new(
        network: Network,
        exchange_peer: Option<SocketAddr>,
        peer_listen_addr: SocketAddr,
    ) -> Option<Self> {
        let peer_listen_addr = canonical_addr(peer_listen_addr);
        let exchange_peer = exchange_peer.map(canonical_addr);
        if peer_listen_addr.port() == 0
            || exchange_peer.is_some_and(|peer| peer == peer_listen_addr)
        {
            return None;
        }
        let allowed = match peer_listen_addr.ip() {
            ip if ip.is_loopback() => {
                let allow_loopback = match network {
                    Network::Regtest => true,
                    Network::Forknet | Network::Mainnet | Network::Signet => {
                        false
                    }
                };
                allow_loopback
                    && exchange_peer.is_none_or(|peer| peer.ip().is_loopback())
            }
            IpAddr::V4(ip) => {
                // `Ipv4Addr::is_global`, `is_shared`, `is_benchmarking`, and
                // `is_reserved` are currently unstable (rust-lang/rust#27709).
                !ip.is_private()
                    && !ip.is_link_local()
                    && !ip.is_documentation()
                    && !ip.is_multicast()
                    && !ip.is_broadcast()
                    && !matches!(
                        ip.octets(),
                        [0 | 240..=255, ..] // "this network" and reserved
                            | [100, 64..=127, ..] // shared address space
                            | [192, 0, 0, _] // IETF protocol assignments
                            | [192, 88, 99, _] // 6to4 relay
                            | [198, 18 | 19, ..] // benchmarking
                    )
            }
            IpAddr::V6(ip) => {
                // `Ipv6Addr::is_global`, `is_unicast_global`,
                // `is_documentation`, and `is_benchmarking` are currently
                // unstable (rust-lang/rust#27709).
                // Global unicast (2000::/3), excluding special-purpose,
                // documentation (RFC 3849, RFC 9637), and 6to4 prefixes.
                matches!(ip.segments(), [0x2000..=0x3fff, ..])
                    && !matches!(
                        ip.segments(),
                        [0x2001, 0..=0x1ff | 0xdb8, ..]
                            | [0x2002, ..]
                            | [0x3fff, 0..=0xfff, ..]
                    )
            }
        };
        allowed.then_some(Self(peer_listen_addr))
    }

    pub(in crate::net) fn socket_addr(self) -> SocketAddr {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum NetGroup {
    Ipv4Prefix([u8; 2]),
    Ipv6Prefix([u16; 2]),
    /// Loopback addresses (regtest only) are exempt from per-subnet limits.
    Loopback,
}

impl NetGroup {
    fn from_ip(ip: IpAddr) -> Self {
        let ip = ip.to_canonical();
        if ip.is_loopback() {
            return Self::Loopback;
        }
        match ip {
            IpAddr::V4(v4) => {
                let [a, b, ..] = v4.octets();
                Self::Ipv4Prefix([a, b])
            }
            IpAddr::V6(v6) => {
                let [a, b, ..] = v6.segments();
                Self::Ipv6Prefix([a, b])
            }
        }
    }
}

/// Bounded, netgroup-bucketed in-memory pool of discovered untried peer
/// addresses, together with a cooldown map for recently attempted addresses.
#[derive(Debug, Default)]
pub(in crate::net) struct UntriedPeers {
    attempted: HashMap<SocketAddr, Instant>,
    by_source: HashMap<NetGroup, IndexSet<SocketAddr>>,
    by_target: HashMap<NetGroup, IndexSet<SocketAddr>>,
    entries: IndexMap<SocketAddr, NetGroup>,
}

impl UntriedPeers {
    const ATTEMPT_COOLDOWN: Duration = Duration::from_secs(5 * 60);
    const MAX_ATTEMPTED: usize = 1024;
    const MAX_ENTRIES: usize = 512;
    const MAX_PER_SOURCE_GROUP: usize = 32;
    const MAX_PER_TARGET_GROUP: usize = 4;

    fn pick_random_from_set<R>(
        set: &IndexSet<SocketAddr>,
        rng: &mut R,
    ) -> Option<SocketAddr>
    where
        R: rand::CryptoRng,
    {
        if set.is_empty() {
            return None;
        }
        let idx = rng.random_range(0..set.len());
        set.get_index(idx).copied()
    }

    fn pick_random_entry<R>(&self, rng: &mut R) -> Option<SocketAddr>
    where
        R: rand::CryptoRng,
    {
        if self.entries.is_empty() {
            return None;
        }
        let idx = rng.random_range(0..self.entries.len());
        self.entries.get_index(idx).map(|(&addr, _)| addr)
    }

    fn prune_expired_attempts(&mut self, now: Instant) {
        self.attempted.retain(|_, attempted_at| {
            now.saturating_duration_since(*attempted_at)
                < Self::ATTEMPT_COOLDOWN
        });
    }

    pub(in crate::net) fn remove(&mut self, addr: SocketAddr) -> bool {
        let addr = canonical_addr(addr);
        let Some(source_group) = self.entries.swap_remove(&addr) else {
            return false;
        };
        if let Some(bucket) = self.by_source.get_mut(&source_group) {
            let _: bool = bucket.swap_remove(&addr);
            if bucket.is_empty() {
                let _removed = self.by_source.remove(&source_group);
            }
        }
        let target_group = NetGroup::from_ip(addr.ip());
        if let Some(bucket) = self.by_target.get_mut(&target_group) {
            let _: bool = bucket.swap_remove(&addr);
            if bucket.is_empty() {
                let _removed = self.by_target.remove(&target_group);
            }
        }
        true
    }

    fn was_recently_attempted(&self, addr: SocketAddr, now: Instant) -> bool {
        let addr = canonical_addr(addr);
        self.attempted.get(&addr).is_some_and(|attempted_at| {
            now.saturating_duration_since(*attempted_at)
                < Self::ATTEMPT_COOLDOWN
        })
    }

    fn mark_attempted(&mut self, addr: SocketAddr, now: Instant) {
        let addr = canonical_addr(addr);
        let _: bool = self.remove(addr);
        let _prev = self.attempted.insert(addr, now);
        if self.attempted.len() > Self::MAX_ATTEMPTED {
            let () = self.prune_expired_attempts(now);
        }
        while self.attempted.len() > Self::MAX_ATTEMPTED {
            let oldest = self
                .attempted
                .iter()
                .min_by_key(|(_, time)| *time)
                .map(|(addr, _)| *addr);
            if let Some(oldest_addr) = oldest {
                let _removed = self.attempted.remove(&oldest_addr);
            } else {
                break;
            }
        }
    }

    fn clear_attempted(&mut self, addr: SocketAddr) {
        let addr = canonical_addr(addr);
        let _removed = self.attempted.remove(&addr);
    }

    fn insert<R>(
        &mut self,
        source: SocketAddr,
        addr: ExchangeableSocketAddr,
        now: Instant,
        rng: &mut R,
    ) -> bool
    where
        R: rand::CryptoRng,
    {
        let addr = addr.socket_addr();
        if self.entries.contains_key(&addr)
            || self.was_recently_attempted(addr, now)
        {
            return false;
        }
        let source_group = NetGroup::from_ip(source.ip());
        let target_group = NetGroup::from_ip(addr.ip());
        match source_group {
            NetGroup::Loopback => {}
            NetGroup::Ipv4Prefix(_) | NetGroup::Ipv6Prefix(_) => {
                if let Some(bucket) = self.by_source.get(&source_group)
                    && bucket.len() >= Self::MAX_PER_SOURCE_GROUP
                    && let Some(evict) = Self::pick_random_from_set(bucket, rng)
                {
                    let _: bool = self.remove(evict);
                }
            }
        }
        match target_group {
            NetGroup::Loopback => {}
            NetGroup::Ipv4Prefix(_) | NetGroup::Ipv6Prefix(_) => {
                if let Some(bucket) = self.by_target.get(&target_group)
                    && bucket.len() >= Self::MAX_PER_TARGET_GROUP
                    && let Some(evict) = Self::pick_random_from_set(bucket, rng)
                {
                    let _: bool = self.remove(evict);
                }
            }
        }
        while self.entries.len() >= Self::MAX_ENTRIES {
            let Some(evict) = self.pick_random_entry(rng) else {
                break;
            };
            let _: bool = self.remove(evict);
        }
        let _prev = self.entries.insert(addr, source_group);
        let _: bool =
            self.by_source.entry(source_group).or_default().insert(addr);
        let _: bool =
            self.by_target.entry(target_group).or_default().insert(addr);
        true
    }

    fn addrs(&self) -> impl Iterator<Item = SocketAddr> + '_ {
        self.entries.keys().copied()
    }
}

/// Select up to [`GetPeersRequest::MAX_PEERS`] addresses for a `GetPeers`
/// response. Verified outbound peers are prioritized; remaining slots are
/// filled from verified listening inbound peers (at most one per non-loopback
/// [`NetGroup`]).
pub(in crate::net) fn select_peers<R>(
    active_peers: &ActivePeers,
    network: Network,
    requester: SocketAddr,
    rng: &mut R,
) -> Vec<SocketAddr>
where
    R: rand::CryptoRng,
{
    let mut outbound_peers = Vec::new();
    let mut listening_inbound_peers = Vec::new();
    for (&addr, handle) in active_peers {
        let Some(exchangeable) =
            ExchangeableSocketAddr::new(network, Some(requester), addr)
        else {
            continue;
        };
        if handle.is_verified_outbound() {
            outbound_peers.push(exchangeable.socket_addr());
        } else if handle.is_verified_listening_inbound() {
            listening_inbound_peers.push(exchangeable.socket_addr());
        }
    }
    outbound_peers.shuffle(rng);
    outbound_peers.truncate(GetPeersRequest::MAX_PEERS);
    let mut peers = outbound_peers;
    if peers.len() < GetPeersRequest::MAX_PEERS {
        listening_inbound_peers.shuffle(rng);
        let mut seen_groups = HashSet::new();
        for addr in listening_inbound_peers {
            if peers.len() >= GetPeersRequest::MAX_PEERS {
                break;
            }
            let keep = match NetGroup::from_ip(addr.ip()) {
                NetGroup::Loopback => true,
                group @ (NetGroup::Ipv4Prefix(_) | NetGroup::Ipv6Prefix(_)) => {
                    seen_groups.insert(group)
                }
            };
            if keep {
                peers.push(addr);
            }
        }
    }
    peers
}

const MAX_VERIFIED_PEERS: u64 = 256;

fn put_verified_peer(
    verified_peers: &DatabaseUnique<
        SerdeBincode<SocketAddr>,
        SerdeBincode<SystemTime>,
    >,
    rwtxn: &mut RwTxn,
    addr: SocketAddr,
    verified_at: SystemTime,
) -> Result<(), DbError> {
    let addr = canonical_addr(addr);
    verified_peers.put(rwtxn, &addr, &verified_at)?;
    while verified_peers.len(rwtxn)? > MAX_VERIFIED_PEERS {
        let oldest = verified_peers
            .iter(rwtxn)?
            .min_by_key(|(_, time)| Ok(*time))?;
        if let Some((oldest_addr, _)) = oldest {
            let _: bool = verified_peers.delete(rwtxn, &oldest_addr)?;
        } else {
            break;
        }
    }
    Ok(())
}

/// Delete `addr` from `verified_peers`. Returns `true` if `addr` was present
/// and deleted.
pub(in crate::net) fn delete_verified_peer(
    verified_peers: &DatabaseUnique<
        SerdeBincode<SocketAddr>,
        SerdeBincode<SystemTime>,
    >,
    rwtxn: &mut RwTxn,
    addr: SocketAddr,
) -> Result<bool, DbError> {
    let addr = canonical_addr(addr);
    Ok(verified_peers.delete(rwtxn, &addr)?)
}

impl Net {
    pub(in crate::net) fn available_outbound_slots(
        active_peers: &ActivePeers,
        reserved_outbound_slots: usize,
    ) -> usize {
        const TARGET_OUTBOUND_PEERS: usize = 8;
        let outbound = active_peers
            .values()
            .filter(|handle| handle.is_outbound())
            .count();
        TARGET_OUTBOUND_PEERS
            .saturating_sub(outbound)
            .saturating_sub(reserved_outbound_slots)
    }

    fn is_own_listen_addr(&self, addr: SocketAddr) -> bool {
        !self.listen_addr.ip().is_unspecified() && self.listen_addr == addr
    }

    fn contains_verified_peer(
        &self,
        rotxn: &RoTxn,
        addr: SocketAddr,
    ) -> Result<bool, DbError> {
        let addr = canonical_addr(addr);
        Ok(self.verified_peers.contains_key(rotxn, &addr)?)
    }

    fn verified_peer_addrs(
        &self,
        rotxn: &RoTxn,
    ) -> Result<HashSet<SocketAddr>, DbError> {
        self.verified_peers
            .iter_keys(rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)
    }

    /// Remove `addr` from the untried and verified peer lists after a
    /// non-recoverable peer-exchange disconnect.
    pub(crate) fn forget_discovered_peer(
        &self,
        env: &Env<heed::WithoutTls>,
        addr: SocketAddr,
    ) -> Result<(), Error> {
        let _: bool = self.untried_peers.lock().remove(addr);
        let mut rwtxn = env.write_txn()?;
        let _: bool =
            delete_verified_peer(&self.verified_peers, &mut rwtxn, addr)?;
        rwtxn.commit()?;
        Ok(())
    }

    /// Forward `addr` to a bounded random subset (`ANNOUNCEMENT_FANOUT`) of
    /// active peers that support peer exchange.
    fn announce_peer<R>(&self, addr: SocketAddr, rng: &mut R)
    where
        R: rand::CryptoRng,
    {
        const ANNOUNCEMENT_FANOUT: usize = 2;
        let addr = canonical_addr(addr);
        // Collect recipients under the read lock, then drop it before pushing
        // messages (which also acquires a read lock).
        let mut recipients: Vec<SocketAddr> = {
            let active_peers_read = self.active_peers.read();
            active_peers_read
                .iter()
                .filter_map(|(&peer, handle)| {
                    if !handle.supports_peer_exchange() {
                        return None;
                    }
                    let _: ExchangeableSocketAddr =
                        ExchangeableSocketAddr::new(
                            self.network,
                            Some(peer),
                            addr,
                        )?;
                    Some(peer)
                })
                .collect()
        };
        recipients.shuffle(rng);
        recipients.truncate(ANNOUNCEMENT_FANOUT);
        for peer in recipients {
            let msg = PeerRequest::AnnouncePeer(addr);
            let _: bool = self.push_internal_message(msg.into(), peer);
        }
    }

    pub(crate) fn handle_first_heartbeat<R>(
        &self,
        env: &Env<heed::WithoutTls>,
        addr: SocketAddr,
        rng: &mut R,
    ) -> Result<(), Error>
    where
        R: rand::CryptoRng,
    {
        let addr = canonical_addr(addr);
        let source = {
            let active_peers_read = self.active_peers.read();
            let Some(handle) = active_peers_read.get(&addr) else {
                return Ok(());
            };
            match handle.direction {
                ConnectionDirection::Inbound => return Ok(()),
                ConnectionDirection::Outbound { source } => source,
            }
        };
        {
            let mut untried_peers_lock = self.untried_peers.lock();
            let _: bool = untried_peers_lock.remove(addr);
            let () = untried_peers_lock.clear_attempted(addr);
        }
        match source {
            DialSource::Known => {}
            DialSource::PeerExchange => {
                let mut rwtxn = env.write_txn()?;
                let () = put_verified_peer(
                    &self.verified_peers,
                    &mut rwtxn,
                    addr,
                    SystemTime::now(),
                )?;
                rwtxn.commit()?;
            }
        }
        let () = self.announce_peer(addr, rng);
        Ok(())
    }

    /// Filter and insert discovered candidate addresses into the untried pool.
    /// Returns the number of newly inserted addresses.
    pub(crate) fn add_untried_peers<R>(
        &self,
        from_peer: SocketAddr,
        candidates: HashSet<SocketAddr>,
        now: Instant,
        rng: &mut R,
    ) -> usize
    where
        R: rand::CryptoRng,
    {
        let valid: Vec<ExchangeableSocketAddr> = {
            let active_peers_read = self.active_peers.read();
            candidates
                .into_iter()
                .filter_map(|addr| {
                    let exchangeable = ExchangeableSocketAddr::new(
                        self.network,
                        Some(from_peer),
                        addr,
                    )?;
                    let socket_addr = exchangeable.socket_addr();
                    (self.ip_families.supports(socket_addr)
                        && !self.is_own_listen_addr(socket_addr)
                        && !active_peers_read.contains_key(&socket_addr))
                    .then_some(exchangeable)
                })
                .collect()
        };
        let mut untried_peers_lock = self.untried_peers.lock();
        let mut inserted = 0;
        for addr in valid {
            if untried_peers_lock.insert(from_peer, addr, now, rng) {
                inserted += 1;
            }
        }
        inserted
    }

    /// Dial up to `budget` eligible addresses from `candidates`, returning the
    /// subset of addresses that were actually dialed.
    fn dial_candidates<R>(
        &self,
        env: &Env<heed::WithoutTls>,
        candidates: HashSet<SocketAddr>,
        pending_reconnects: &HashSet<SocketAddr>,
        reserved_outbound_slots: usize,
        budget: usize,
        rng: &mut R,
    ) -> Result<HashSet<SocketAddr>, Error>
    where
        R: rand::CryptoRng,
    {
        if budget == 0 || candidates.is_empty() {
            return Ok(HashSet::new());
        }
        let mut eligible: Vec<SocketAddr> = {
            let active_peers_read = self.active_peers.read();
            if Self::available_outbound_slots(
                &active_peers_read,
                reserved_outbound_slots,
            ) == 0
            {
                return Ok(HashSet::new());
            }
            let rotxn = env.read_txn().map_err(EnvError::from)?;
            let mut eligible = Vec::new();
            for addr in candidates {
                let Some(exchangeable) =
                    ExchangeableSocketAddr::new(self.network, None, addr)
                else {
                    continue;
                };
                let socket_addr = exchangeable.socket_addr();
                if pending_reconnects.contains(&socket_addr)
                    || self
                        .known_peers
                        .contains_key(&rotxn, &socket_addr.into())?
                    || !self.ip_families.supports(socket_addr)
                    || self.is_own_listen_addr(socket_addr)
                    || active_peers_read.contains_key(&socket_addr)
                {
                    continue;
                }
                eligible.push(socket_addr);
            }
            eligible
        };
        eligible.shuffle(rng);
        let mut dialed = HashSet::new();
        for addr in eligible {
            if dialed.len() >= budget {
                break;
            }
            tracing::debug!(%addr, "dialing discovered peer");
            match self
                .dial_peer(
                    env.clone(),
                    addr.into(),
                    DialSource::PeerExchange,
                    reserved_outbound_slots,
                )
                .into_nested()
            {
                Ok(Ok(true)) => {
                    let _: bool = dialed.insert(addr);
                }
                Ok(Ok(false)) => break,
                Ok(Err(non_fatal_err)) => {
                    let non_fatal_err: <error::DialPeer as Split>::Jfyi =
                        non_fatal_err;
                    tracing::debug!(
                        %addr,
                        "failed to dial discovered peer: {:#}",
                        ErrorChain::new(&non_fatal_err),
                    );
                }
                Err(fatal_err) => {
                    let peer_addr = PeerAddress::from(addr);
                    return Err(Error::DialPeer {
                        peer_addr,
                        source: match fatal_err {
                            error::FatalDialPeer::Endpoint(err) => {
                                error::DialPeer::Endpoint(err)
                            }
                        },
                    });
                }
            }
        }
        Ok(dialed)
    }

    /// Dial saved (`verified_peers`) and untried candidates to fill available
    /// outbound slots. Returns the set of addresses that were dialed.
    pub(crate) fn fill_outbound_slots<R>(
        &self,
        env: &Env<heed::WithoutTls>,
        pending_reconnects: &HashSet<SocketAddr>,
        reserved_outbound_slots: usize,
        now: Instant,
        rng: &mut R,
    ) -> Result<HashSet<SocketAddr>, Error>
    where
        R: rand::CryptoRng,
    {
        let dial_budget = {
            let active_peers_read = self.active_peers.read();
            let available = Self::available_outbound_slots(
                &active_peers_read,
                reserved_outbound_slots,
            );
            let connecting_budget = MAX_CONCURRENT_PEER_EXCHANGE_DIALS
                .saturating_sub(Self::connecting_peer_exchange_dials(
                    &active_peers_read,
                ));
            available.min(connecting_budget)
        };
        if dial_budget == 0 {
            return Ok(HashSet::new());
        }
        let (saved_candidates, untried_candidates) = {
            let rotxn = env.read_txn().map_err(EnvError::from)?;
            let untried_peers_lock = self.untried_peers.lock();
            let mut saved = HashSet::new();
            for addr in self.verified_peer_addrs(&rotxn)? {
                if !untried_peers_lock.was_recently_attempted(addr, now) {
                    let _: bool = saved.insert(addr);
                }
            }
            let untried: HashSet<SocketAddr> =
                untried_peers_lock.addrs().collect();
            (saved, untried)
        };
        let saved_budget = if untried_candidates.is_empty() {
            dial_budget
        } else if saved_candidates.is_empty() {
            0
        } else {
            dial_budget.div_ceil(2)
        };
        let mut dialed = self.dial_candidates(
            env,
            saved_candidates.clone(),
            pending_reconnects,
            reserved_outbound_slots,
            saved_budget,
            rng,
        )?;
        let remaining_after_saved = dial_budget.saturating_sub(dialed.len());
        let untried_dialed = self.dial_candidates(
            env,
            untried_candidates,
            pending_reconnects,
            reserved_outbound_slots,
            remaining_after_saved,
            rng,
        )?;
        dialed.extend(untried_dialed);
        let remaining = dial_budget.saturating_sub(dialed.len());
        if remaining > 0 && saved_budget < dial_budget {
            let extra_saved = self.dial_candidates(
                env,
                saved_candidates,
                pending_reconnects,
                reserved_outbound_slots,
                remaining,
                rng,
            )?;
            dialed.extend(extra_saved);
        }
        {
            let mut untried_peers_lock = self.untried_peers.lock();
            for &addr in &dialed {
                let () = untried_peers_lock.mark_attempted(addr, now);
            }
        }
        Ok(dialed)
    }

    /// A reconnect must not turn a discovered address into a configured one
    /// or reinsert a peer that was forgotten during the backoff.
    /// Returns `Ok(true)` if the peer was dialed, `Ok(false)` if skipped.
    pub(crate) fn reconnect_peer(
        &self,
        env: Env<heed::WithoutTls>,
        resolved: ResolvedPeerAddress,
        reserved_outbound_slots: usize,
    ) -> Result<bool, Error> {
        let peer_addr = resolved.as_peer_address().to_owned();
        let source = {
            let rotxn = env.read_txn().map_err(EnvError::from)?;
            if self.known_peers.contains_key(&rotxn, &peer_addr)? {
                DialSource::Known
            } else {
                match &resolved {
                    ResolvedPeerAddress::Domain { .. } => return Ok(false),
                    ResolvedPeerAddress::Static(addr) => {
                        if self.contains_verified_peer(&rotxn, *addr)? {
                            DialSource::PeerExchange
                        } else {
                            return Ok(false);
                        }
                    }
                }
            }
        };
        self.dial_peer(env, resolved, source, reserved_outbound_slots)
            .map_err(|source| Error::DialPeer { peer_addr, source })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::{Ipv4Addr, SocketAddr},
        time::{Duration, Instant, SystemTime},
    };

    use heed::types::SerdeBincode;
    use rand::{SeedableRng as _, rngs::ChaCha20Rng};
    use sneed::DatabaseUnique;

    use crate::{
        net::peer_exchange::{
            AnnouncementRateLimiter, ExchangeableSocketAddr,
            MAX_VERIFIED_PEERS, UntriedPeers, canonical_addr,
            delete_verified_peer, put_verified_peer,
        },
        types::Network,
    };

    #[test]
    fn announcements_share_a_rolling_quota_and_ignore_duplicates() {
        let mut limiter = AnnouncementRateLimiter::default();
        let now = Instant::now();
        let addr = |port| SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let mapped = Ipv4Addr::LOCALHOST.to_ipv6_mapped();
        assert!(limiter.try_allow(addr(4000), now));
        assert!(!limiter.try_allow((mapped, 4000).into(), now));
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

    #[test]
    fn address_scope_applies_to_mapped_ipv4_too() -> anyhow::Result<()> {
        let public = "8.8.8.8:4009".parse()?;
        let local = "127.0.0.1:4009".parse()?;
        let mapped_local = "[::ffff:127.0.0.1]:4009".parse()?;
        let local_peer = "[::1]:4010".parse()?;
        for addr in [
            "0.0.0.0:4009",
            "8.8.8.8:0",
            "100.64.0.1:4009",
            "169.254.1.1:4009",
            "224.0.0.1:4009",
            "[::ffff:10.0.0.1]:4009",
            "[fc00::1]:4009",
            "[fe80::1]:4009",
            "[ff02::1]:4009",
        ] {
            assert_eq!(
                ExchangeableSocketAddr::new(
                    Network::Regtest,
                    Some(local_peer),
                    addr.parse()?,
                ),
                None,
                "{addr}",
            );
        }
        assert_eq!(
            ExchangeableSocketAddr::new(
                Network::Mainnet,
                Some(local_peer),
                mapped_local,
            ),
            None,
        );
        assert_eq!(
            ExchangeableSocketAddr::new(Network::Regtest, Some(public), local),
            None,
        );
        assert_eq!(
            ExchangeableSocketAddr::new(
                Network::Regtest,
                Some(local_peer),
                mapped_local,
            )
            .map(SocketAddr::from),
            Some(local),
        );
        assert_eq!(
            ExchangeableSocketAddr::new(
                Network::Regtest,
                Some(local),
                mapped_local,
            ),
            None,
        );
        let v6 = "[2606:4700:4700::1111]:4009".parse()?;
        assert_eq!(
            ExchangeableSocketAddr::new(Network::Mainnet, Some(public), v6)
                .map(SocketAddr::from),
            Some(v6),
        );
        Ok(())
    }

    #[test]
    fn verified_peers_evict_by_last_success_and_can_be_forgotten()
    -> anyhow::Result<()> {
        let temp_dir = temp_dir::TempDir::new()?;
        let mut opts = heed::EnvOpenOptions::new().read_txn_without_tls();
        opts.max_dbs(1);
        let env = unsafe { sneed::Env::open(&opts, temp_dir.path()) }?;
        let mut rwtxn = env.write_txn()?;
        let verified_peers: DatabaseUnique<
            SerdeBincode<SocketAddr>,
            SerdeBincode<SystemTime>,
        > = DatabaseUnique::create(&env, &mut rwtxn, "verified_peers")?;
        let addr = |port| SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let mapped = Ipv4Addr::LOCALHOST.to_ipv6_mapped();
        let at = |i| SystemTime::UNIX_EPOCH + Duration::from_secs(i);
        for i in 1..=MAX_VERIFIED_PEERS {
            let () = put_verified_peer(
                &verified_peers,
                &mut rwtxn,
                addr(i as u16),
                at(i),
            )?;
        }
        let () = put_verified_peer(
            &verified_peers,
            &mut rwtxn,
            (mapped, 1).into(),
            at(MAX_VERIFIED_PEERS + 1),
        )?;
        let () = put_verified_peer(
            &verified_peers,
            &mut rwtxn,
            addr(4010),
            at(MAX_VERIFIED_PEERS + 2),
        )?;
        rwtxn.commit()?;

        let mut rwtxn = env.write_txn()?;
        assert_eq!(verified_peers.len(&rwtxn)?, MAX_VERIFIED_PEERS);
        assert!(!verified_peers.contains_key(&rwtxn, &addr(2))?);
        assert!(verified_peers.contains_key(&rwtxn, &addr(4010))?);
        assert!(
            verified_peers
                .contains_key(&rwtxn, &canonical_addr((mapped, 1).into()))?
        );
        assert!(delete_verified_peer(&verified_peers, &mut rwtxn, addr(1))?);
        assert!(!verified_peers.contains_key(&rwtxn, &addr(1))?);
        Ok(())
    }

    #[test]
    fn untried_peers_enforce_target_netgroup_limit_and_cooldown()
    -> anyhow::Result<()> {
        let mut pool = UntriedPeers::default();
        let mut rng = ChaCha20Rng::seed_from_u64(0);
        let now = Instant::now();
        let source: SocketAddr = "8.8.8.8:4009".parse()?;
        for host in 1..=(UntriedPeers::MAX_PER_TARGET_GROUP + 2) as u8 {
            let addr = SocketAddr::from((Ipv4Addr::new(1, 2, 0, host), 4009));
            let exchangeable =
                ExchangeableSocketAddr::new(Network::Mainnet, None, addr)
                    .unwrap();
            assert!(pool.insert(source, exchangeable, now, &mut rng));
        }
        assert_eq!(pool.addrs().count(), UntriedPeers::MAX_PER_TARGET_GROUP);

        let attempted = pool.addrs().next().unwrap();
        let () = pool.mark_attempted(attempted, now);
        let exchangeable =
            ExchangeableSocketAddr::new(Network::Mainnet, None, attempted)
                .unwrap();
        assert!(!pool.insert(source, exchangeable, now, &mut rng));
        assert!(pool.insert(
            source,
            exchangeable,
            now + UntriedPeers::ATTEMPT_COOLDOWN,
            &mut rng,
        ));
        Ok(())
    }
}
