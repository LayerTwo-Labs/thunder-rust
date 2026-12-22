//! Persistent LMDB store of peer addresses verified reachable via peer
//! exchange (outbound connect + accepted initial heartbeat; does not
//! authenticate peer identity).

use std::{
    collections::HashSet,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use fallible_iterator::FallibleIterator;
use heed::types::SerdeBincode;
use serde::{Deserialize, Serialize};
use sneed::{DatabaseUnique, DbError, Env, RoTxn, RwTxn};

use crate::net::{CanonicalSocketAddr, peer_exchange::NetGroup};

/// Whole seconds since the Unix epoch, rounded down.
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub(in crate::net) struct UnixTimestampSecs(i64);

impl UnixTimestampSecs {
    pub(in crate::net) fn elapsed_since(
        self,
        earlier: Self,
    ) -> Option<Duration> {
        let elapsed_secs = i128::from(self.0) - i128::from(earlier.0);
        u64::try_from(elapsed_secs).ok().map(Duration::from_secs)
    }

    pub(in crate::net) fn now() -> Option<Self> {
        let seconds = match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(duration) => i128::from(duration.as_secs()),
            Err(error) => {
                let duration = error.duration();
                let seconds = i128::from(duration.as_secs());
                if duration.subsec_nanos() == 0 {
                    -seconds
                } else {
                    -seconds - 1
                }
            }
        };
        i64::try_from(seconds).ok().map(Self)
    }
}

/// Persistent LMDB store of peer addresses verified reachable via peer
/// exchange (outbound connect + accepted initial heartbeat), bounded to
/// [`Self::MAX_PEERS`] total entries and [`Self::MAX_PER_NETGROUP`] per
/// non-loopback [`NetGroup`], evicted by oldest last-success time.
#[derive(Clone)]
#[repr(transparent)]
pub(in crate::net) struct VerifiedReachablePeers(
    DatabaseUnique<
        SerdeBincode<CanonicalSocketAddr>,
        SerdeBincode<UnixTimestampSecs>,
    >,
);

impl VerifiedReachablePeers {
    const DB_NAME: &str = "verified_reachable_peers";
    const MAX_PEERS: u64 = 256;
    const MAX_PER_NETGROUP: usize = 4;

    pub(in crate::net) fn create(
        env: &Env<heed::WithoutTls>,
        rwtxn: &mut RwTxn,
    ) -> Result<Self, sneed::env::error::CreateDb> {
        DatabaseUnique::create(env, rwtxn, Self::DB_NAME).map(Self)
    }

    pub(in crate::net) fn put(
        &self,
        rwtxn: &mut RwTxn,
        addr: CanonicalSocketAddr,
        last_success_at: UnixTimestampSecs,
    ) -> Result<(), DbError> {
        self.0.put(rwtxn, &addr, &last_success_at)?;
        if let Some(group) = NetGroup::from_addr(addr) {
            let mut other_group_entries = Vec::new();
            {
                let mut iter = self.0.iter(rwtxn)?;
                while let Some((peer_addr, timestamp)) = iter.next()? {
                    if peer_addr != addr
                        && NetGroup::from_addr(peer_addr) == Some(group)
                    {
                        other_group_entries.push((peer_addr, timestamp));
                    }
                }
            }
            other_group_entries.sort_by_key(|(_, timestamp)| *timestamp);
            let excess = other_group_entries
                .len()
                .saturating_add(1)
                .saturating_sub(Self::MAX_PER_NETGROUP);
            for (peer_addr, _) in other_group_entries.into_iter().take(excess) {
                let _: bool = self.0.delete(rwtxn, &peer_addr)?;
            }
        }
        while self.0.len(rwtxn)? > Self::MAX_PEERS {
            let mut oldest: Option<(CanonicalSocketAddr, UnixTimestampSecs)> =
                None;
            let mut iter = self.0.iter(rwtxn)?;
            while let Some((peer_addr, timestamp)) = iter.next()? {
                if peer_addr == addr {
                    continue;
                }
                if oldest.is_none_or(|(_, oldest_timestamp)| {
                    timestamp < oldest_timestamp
                }) {
                    oldest = Some((peer_addr, timestamp));
                }
            }
            drop(iter);
            if let Some((oldest_addr, _)) = oldest {
                let _: bool = self.0.delete(rwtxn, &oldest_addr)?;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Delete `addr` from `verified_reachable_peers`. Returns `true` if `addr`
    /// was present and deleted.
    pub(in crate::net) fn delete(
        &self,
        rwtxn: &mut RwTxn,
        addr: CanonicalSocketAddr,
    ) -> Result<bool, DbError> {
        Ok(self.0.delete(rwtxn, &addr)?)
    }

    pub(in crate::net) fn addrs(
        &self,
        rotxn: &RoTxn,
    ) -> Result<HashSet<CanonicalSocketAddr>, DbError> {
        self.0
            .iter_keys(rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)
    }

    pub(in crate::net) fn contains(
        &self,
        rotxn: &RoTxn,
        addr: CanonicalSocketAddr,
    ) -> Result<bool, DbError> {
        Ok(self.0.contains_key(rotxn, &addr)?)
    }

    pub(in crate::net) fn try_get(
        &self,
        rotxn: &RoTxn,
        addr: CanonicalSocketAddr,
    ) -> Result<Option<UnixTimestampSecs>, DbError> {
        Ok(self.0.try_get(rotxn, &addr)?)
    }
}
