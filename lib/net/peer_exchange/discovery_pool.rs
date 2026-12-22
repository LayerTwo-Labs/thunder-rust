//! In-memory pool of untried discovered peers and dial-attempt cooldowns.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use hashlink::LinkedHashMap;
use indexmap::{IndexMap, IndexSet};
use rand::RngExt as _;

use crate::net::{
    CanonicalSocketAddr,
    peer_exchange::{ExchangeableSocketAddr, NetGroup},
};

#[derive(Clone, Copy, Debug)]
struct UntriedPeer {
    attempts: u8,
    source_group: Option<NetGroup>,
}

#[derive(Clone, Copy, Debug)]
struct CooldownEntry {
    failed_attempts: u8,
    last_attempt: Instant,
    retry_attempts: u8,
    retry_delay: Option<Duration>,
}

/// Bounded cooldown map with exponential backoff for recently attempted peer
/// addresses. Entries are kept in recency order of `last_attempt` so capacity
/// eviction pops the oldest entry in O(1).
#[derive(Debug, Default)]
struct AttemptCooldown {
    attempts: LinkedHashMap<CanonicalSocketAddr, CooldownEntry>,
}

impl AttemptCooldown {
    const BASE_DURATION: Duration = Duration::from_secs(5 * 60);
    const MAX_BACKOFF_EXP: u32 = 6;
    const MAX_ENTRIES: usize = 1024;
    const MAX_SIMULTANEOUS_RETRY_BACKOFF_EXP: u32 = 5;
    const SIMULTANEOUS_RETRY_BASE_MS: u64 = 100;
    const SIMULTANEOUS_RETRY_JITTER_RATIO: f64 = 0.5;

    const fn cooldown_duration(failed_attempts: u8) -> Duration {
        let exp = failed_attempts.saturating_sub(1);
        let shift = if (exp as u32) < Self::MAX_BACKOFF_EXP {
            exp as u32
        } else {
            Self::MAX_BACKOFF_EXP
        };
        Self::BASE_DURATION.saturating_mul(1u32 << shift)
    }

    fn entry_duration(entry: &CooldownEntry) -> Duration {
        entry
            .retry_delay
            .unwrap_or_else(|| Self::cooldown_duration(entry.failed_attempts))
    }

    fn simultaneous_retry_delay<R>(attempts: u8, rng: &mut R) -> Duration
    where
        R: rand::CryptoRng,
    {
        let exp = attempts
            .saturating_sub(1)
            .min(Self::MAX_SIMULTANEOUS_RETRY_BACKOFF_EXP as u8)
            as u32;
        let base_ms =
            Self::SIMULTANEOUS_RETRY_BASE_MS.saturating_mul(1u64 << exp);
        let jitter_ratio = rng.random_range(
            -Self::SIMULTANEOUS_RETRY_JITTER_RATIO
                ..=Self::SIMULTANEOUS_RETRY_JITTER_RATIO,
        );
        Duration::from_millis(base_ms).mul_f64(1.0 + jitter_ratio)
    }

    fn take_entry(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> CooldownEntry {
        self.attempts.remove(&addr).unwrap_or(CooldownEntry {
            failed_attempts: 0,
            last_attempt: now,
            retry_attempts: 0,
            retry_delay: None,
        })
    }

    fn prune_expired(&mut self, now: Instant) {
        self.attempts.retain(|_, entry| {
            now.saturating_duration_since(entry.last_attempt)
                < Self::entry_duration(entry)
        });
    }

    fn enforce_capacity(&mut self, now: Instant) {
        if self.attempts.len() > Self::MAX_ENTRIES {
            let () = self.prune_expired(now);
        }
        while self.attempts.len() > Self::MAX_ENTRIES {
            let _evicted = self.attempts.pop_front();
        }
    }

    fn is_active(&self, addr: CanonicalSocketAddr, now: Instant) -> bool {
        self.attempts.get(&addr).is_some_and(|entry| {
            now.saturating_duration_since(entry.last_attempt)
                < Self::entry_duration(entry)
        })
    }

    fn record_attempt(&mut self, addr: CanonicalSocketAddr, now: Instant) {
        let mut entry = self.take_entry(addr, now);
        entry.last_attempt = now;
        entry.retry_delay = None;
        let _prev = self.attempts.insert(addr, entry);
        let () = self.enforce_capacity(now);
    }

    fn record_cooldown(&mut self, addr: CanonicalSocketAddr, now: Instant) {
        let mut entry = self.take_entry(addr, now);
        entry.last_attempt = now;
        entry.retry_attempts = 0;
        entry.retry_delay = None;
        let _prev = self.attempts.insert(addr, entry);
        let () = self.enforce_capacity(now);
    }

    fn record_failure(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> u8 {
        let mut entry = self.take_entry(addr, now);
        entry.last_attempt = now;
        entry.failed_attempts = entry.failed_attempts.saturating_add(1);
        entry.retry_attempts = 0;
        entry.retry_delay = None;
        let failed_attempts = entry.failed_attempts;
        let _prev = self.attempts.insert(addr, entry);
        let () = self.enforce_capacity(now);
        failed_attempts
    }

    fn record_simultaneous_retry<R>(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
        rng: &mut R,
    ) -> Duration
    where
        R: rand::CryptoRng,
    {
        let mut entry = self.take_entry(addr, now);
        entry.last_attempt = now;
        entry.retry_attempts = entry.retry_attempts.saturating_add(1);
        let delay = Self::simultaneous_retry_delay(entry.retry_attempts, rng);
        entry.retry_delay = Some(delay);
        let _prev = self.attempts.insert(addr, entry);
        let () = self.enforce_capacity(now);
        delay
    }

    fn clear(&mut self, addr: CanonicalSocketAddr) {
        let _removed = self.attempts.remove(&addr);
    }
}

#[derive(Debug, Default)]
struct NetGroupBuckets(HashMap<NetGroup, IndexSet<CanonicalSocketAddr>>);

impl NetGroupBuckets {
    fn insert(&mut self, group: Option<NetGroup>, addr: CanonicalSocketAddr) {
        if let Some(group) = group {
            let _: bool = self.0.entry(group).or_default().insert(addr);
        }
    }

    fn remove(&mut self, group: Option<NetGroup>, addr: CanonicalSocketAddr) {
        if let Some(group) = group
            && let Some(bucket) = self.0.get_mut(&group)
        {
            let _: bool = bucket.swap_remove(&addr);
            if bucket.is_empty() {
                let _removed = self.0.remove(&group);
            }
        }
    }

    fn pick_eviction_if_full<R>(
        &self,
        group: Option<NetGroup>,
        limit: usize,
        rng: &mut R,
    ) -> Option<CanonicalSocketAddr>
    where
        R: rand::CryptoRng,
    {
        let bucket = self.0.get(&group?)?;
        if bucket.len() < limit {
            return None;
        }
        let idx = rng.random_range(0..bucket.len());
        bucket.get_index(idx).copied()
    }
}

/// Bounded, netgroup-bucketed in-memory pool of discovered untried peer
/// addresses, paired with the shared dial-attempt cooldown tracker.
#[derive(Debug, Default)]
pub(in crate::net) struct DiscoveryPool {
    by_source: NetGroupBuckets,
    by_target: NetGroupBuckets,
    cooldown: AttemptCooldown,
    untried: IndexMap<CanonicalSocketAddr, UntriedPeer>,
}

impl DiscoveryPool {
    const MAX_ATTEMPTS: u8 = 3;
    const MAX_PER_SOURCE_GROUP: usize = 32;
    const MAX_PER_TARGET_GROUP: usize = 4;
    const MAX_UNTRIED: usize = 512;

    fn pick_random_untried<R>(&self, rng: &mut R) -> Option<CanonicalSocketAddr>
    where
        R: rand::CryptoRng,
    {
        if self.untried.is_empty() {
            return None;
        }
        let idx = rng.random_range(0..self.untried.len());
        self.untried.get_index(idx).map(|(&addr, _)| addr)
    }

    pub(in crate::net) fn remove_untried(
        &mut self,
        addr: CanonicalSocketAddr,
    ) -> bool {
        let Some(entry) = self.untried.swap_remove(&addr) else {
            return false;
        };
        let () = self.by_source.remove(entry.source_group, addr);
        let () = self.by_target.remove(NetGroup::from_addr(addr), addr);
        true
    }

    pub(in crate::net) fn is_in_cooldown(
        &self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> bool {
        self.cooldown.is_active(addr, now)
    }

    pub(in crate::net) fn has_dial_attempt(
        &self,
        addr: CanonicalSocketAddr,
    ) -> bool {
        self.untried
            .get(&addr)
            .is_some_and(|entry| entry.attempts > 0)
    }

    /// Record a short, randomized, exponentially-backed-off retry for a
    /// simultaneous-dial collision without discarding prior failure history.
    pub(in crate::net) fn record_simultaneous_dial_retry<R>(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
        rng: &mut R,
    ) -> Duration
    where
        R: rand::CryptoRng,
    {
        self.cooldown.record_simultaneous_retry(addr, now, rng)
    }

    /// Record a cooldown timestamp for `addr` without incrementing untried
    /// attempt counts or removing `addr` from the untried pool.
    pub(in crate::net) fn record_cooldown(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) {
        let () = self.cooldown.record_cooldown(addr, now);
    }

    /// Record a dial attempt for `addr`. Untried addresses remain in the pool
    /// across transient failures and are evicted once [`Self::MAX_ATTEMPTS`]
    /// have been made.
    pub(in crate::net) fn record_attempt(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) {
        let () = self.cooldown.record_attempt(addr, now);
        let evict = match self.untried.get_mut(&addr) {
            Some(entry) => {
                entry.attempts = entry.attempts.saturating_add(1);
                entry.attempts >= Self::MAX_ATTEMPTS
            }
            None => false,
        };
        if evict {
            let _: bool = self.remove_untried(addr);
        }
    }

    /// Record a dial failure for `addr`. Increments the consecutive failure
    /// count for exponential backoff and returns the updated count.
    pub(in crate::net) fn record_failure(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> u8 {
        self.cooldown.record_failure(addr, now)
    }

    /// Remove `addr` from the untried pool (if present) and apply exponential
    /// backoff after a permanent dial error or invalid peer rejection.
    pub(in crate::net) fn evict_and_cooldown(
        &mut self,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) {
        let _: bool = self.remove_untried(addr);
        let _: u8 = self.cooldown.record_failure(addr, now);
    }

    pub(in crate::net::peer_exchange) fn mark_verified_reachable(
        &mut self,
        addr: CanonicalSocketAddr,
    ) {
        let _: bool = self.remove_untried(addr);
        let () = self.cooldown.clear(addr);
    }

    pub(in crate::net::peer_exchange) fn insert_untried<R>(
        &mut self,
        source: CanonicalSocketAddr,
        addr: ExchangeableSocketAddr,
        now: Instant,
        rng: &mut R,
    ) -> bool
    where
        R: rand::CryptoRng,
    {
        let addr = addr.canonical_socket_addr();
        if self.untried.contains_key(&addr) || self.is_in_cooldown(addr, now) {
            return false;
        }
        let source_group = NetGroup::from_addr(source);
        let target_group = NetGroup::from_addr(addr);
        if let Some(evict) = self.by_source.pick_eviction_if_full(
            source_group,
            Self::MAX_PER_SOURCE_GROUP,
            rng,
        ) {
            let _: bool = self.remove_untried(evict);
        }
        if let Some(evict) = self.by_target.pick_eviction_if_full(
            target_group,
            Self::MAX_PER_TARGET_GROUP,
            rng,
        ) {
            let _: bool = self.remove_untried(evict);
        }
        while self.untried.len() >= Self::MAX_UNTRIED {
            let Some(evict) = self.pick_random_untried(rng) else {
                break;
            };
            let _: bool = self.remove_untried(evict);
        }
        let _prev = self.untried.insert(
            addr,
            UntriedPeer {
                attempts: 0,
                source_group,
            },
        );
        let () = self.by_source.insert(source_group, addr);
        let () = self.by_target.insert(target_group, addr);
        true
    }

    pub(in crate::net) fn eligible_untried(
        &self,
        now: Instant,
    ) -> impl Iterator<Item = CanonicalSocketAddr> + '_ {
        self.untried
            .keys()
            .copied()
            .filter(move |&addr| !self.is_in_cooldown(addr, now))
    }
}
