use std::{collections::HashSet, time::Instant};

use error_fatality::{Nested as _, Split};
use rand::{RngExt as _, seq::SliceRandom as _};
use sneed::{DbError, EnvError};

use crate::{
    net::{
        CanonicalPeerAddress, CanonicalSocketAddr, DiscoveredDialOutcome, Net,
        dialer::{Dialer, DiscoveredDisconnectKind},
        error,
        peer_exchange::{
            ExchangeableSocketAddr, MAX_CONCURRENT_DISCOVERED_DIALS, NetGroup,
        },
    },
    types::net::PeerAddress,
    util::ErrorChain,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DialBatchOutcome {
    CapacityReached,
    Completed { dialed: usize },
}

struct RefillCandidates {
    untried: Vec<CanonicalSocketAddr>,
    verified_reachable: Vec<CanonicalSocketAddr>,
}

impl Dialer {
    fn dial_discovered_candidates(
        &mut self,
        candidates: &mut std::vec::IntoIter<CanonicalSocketAddr>,
        budget: usize,
        now: Instant,
    ) -> Result<DialBatchOutcome, error::FatalError> {
        let mut dialed = 0;
        while dialed < budget {
            let Some(addr) = candidates.next() else {
                break;
            };
            match self
                .net
                .try_dial_discovered_peer(self.env.clone(), addr)
                .into_nested()
            {
                Ok(Ok(DiscoveredDialOutcome::Started(key))) => {
                    let () = self.discovery_pool.record_attempt(key.addr, now);
                    tracing::debug!(%addr, "dialing discovered peer");
                    dialed += 1;
                }
                Ok(Ok(
                    DiscoveredDialOutcome::DuplicateNetGroup
                    | DiscoveredDialOutcome::ReconnectBlocked,
                )) => {}
                Ok(Ok(
                    DiscoveredDialOutcome::ConcurrentDialLimitReached
                    | DiscoveredDialOutcome::OutboundSlotsFull,
                )) => {
                    return Ok(DialBatchOutcome::CapacityReached);
                }
                Ok(Err(non_fatal_err)) => {
                    let non_fatal_err: <error::DialPeer as Split>::Jfyi =
                        non_fatal_err;
                    tracing::debug!(
                        %addr,
                        "failed to dial discovered peer: {:#}",
                        ErrorChain::new(&non_fatal_err),
                    );
                    match non_fatal_err {
                        error::JfyiDialPeer::AlreadyConnected(
                            error::AlreadyConnected(existing),
                        ) => {
                            let _: bool = self.discovery_pool.remove_untried(
                                CanonicalSocketAddr::new(existing),
                            );
                        }
                        error::JfyiDialPeer::CidsExhausted => {
                            return Ok(DialBatchOutcome::CapacityReached);
                        }
                        error::JfyiDialPeer::InvalidRemoteAddress(_)
                        | error::JfyiDialPeer::InvalidServerName(_)
                        | error::JfyiDialPeer::UnspecifiedPeerIp(_) => {
                            let () = self
                                .discovery_pool
                                .evict_and_cooldown(addr, now);
                        }
                        error::JfyiDialPeer::ReconnectBlocked => {}
                    }
                }
                Err(fatal_err) => {
                    let peer_addr = PeerAddress::from(addr);
                    return Err(error::FatalError::DialPeer {
                        peer_addr,
                        source: fatal_err.into(),
                    });
                }
            }
        }
        Ok(DialBatchOutcome::Completed { dialed })
    }

    fn collect_eligible_candidates(
        &self,
        now: Instant,
    ) -> Result<RefillCandidates, error::FatalError> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let verified_reachable_addrs =
            self.verified_reachable_peers.addrs(&rotxn)?;
        let (verified_reachable_raw, untried_raw) = {
            let discovery_pool = &self.discovery_pool;
            let verified_reachable: Vec<CanonicalSocketAddr> =
                verified_reachable_addrs
                    .iter()
                    .copied()
                    .filter(|&addr| !discovery_pool.is_in_cooldown(addr, now))
                    .collect();
            let untried: Vec<CanonicalSocketAddr> = discovery_pool
                .eligible_untried(now)
                .filter(|addr| !verified_reachable_addrs.contains(addr))
                .collect();
            (verified_reachable, untried)
        };
        let active_peers_read = self.net.active_peers.read();
        let outbound_netgroups: HashSet<NetGroup> = active_peers_read
            .iter()
            .filter_map(|(&peer_addr, handle)| {
                handle
                    .is_outbound()
                    .then(|| NetGroup::from_addr(peer_addr))
                    .flatten()
            })
            .collect();
        let filter_candidates = |candidates: Vec<CanonicalSocketAddr>| -> Result<
            Vec<CanonicalSocketAddr>,
            DbError,
        > {
            let mut eligible = Vec::new();
            for addr in candidates {
                let Some(exchangeable) =
                    ExchangeableSocketAddr::validate(self.net.network, addr)
                else {
                    continue;
                };
                let canonical = exchangeable.canonical_socket_addr();
                let duplicate_netgroup = NetGroup::from_addr(canonical)
                    .is_some_and(|group| outbound_netgroups.contains(&group));
                if self.net.reconnect_blocked_addrs.read().contains(&canonical)
                    || duplicate_netgroup
                    || self.is_pending_dial(canonical)
                    || self
                        .net
                        .known_peers
                        .contains_key(&rotxn, &canonical.into())?
                    || !self.net.ip_families.supports(canonical)
                    || self.is_self_addr(canonical)
                    || active_peers_read.contains_key(&canonical)
                {
                    continue;
                }
                eligible.push(canonical);
            }
            Ok(eligible)
        };
        Ok(RefillCandidates {
            untried: filter_candidates(untried_raw)?,
            verified_reachable: filter_candidates(verified_reachable_raw)?,
        })
    }

    /// Dial verified-reachable and untried candidates to fill available
    /// outbound slots.
    pub(in crate::net) fn refill_outbound_slots(
        &mut self,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        let dial_budget = {
            let active_peers_read = self.net.active_peers.read();
            let available =
                Self::available_discovered_outbound_slots(&active_peers_read);
            let connecting_budget = MAX_CONCURRENT_DISCOVERED_DIALS
                .saturating_sub(Net::in_flight_discovered_dials(
                    &active_peers_read,
                ));
            available.min(connecting_budget)
        };
        if dial_budget == 0 {
            return Ok(());
        }
        let RefillCandidates {
            mut untried,
            mut verified_reachable,
        } = self.collect_eligible_candidates(now)?;
        verified_reachable.shuffle(&mut self.rng);
        untried.shuffle(&mut self.rng);
        // Randomly assign an odd slot to avoid always favoring one list.
        let verified_reachable_gets_odd_slot = self.rng.random::<bool>();
        let verified_reachable_budget = dial_budget / 2
            + usize::from(
                dial_budget % 2 == 1 && verified_reachable_gets_odd_slot,
            );
        let mut verified_reachable_iter = verified_reachable.into_iter();
        let mut untried_iter = untried.into_iter();
        let mut dialed = match self.dial_discovered_candidates(
            &mut verified_reachable_iter,
            verified_reachable_budget,
            now,
        )? {
            DialBatchOutcome::CapacityReached => return Ok(()),
            DialBatchOutcome::Completed { dialed } => dialed,
        };
        if dialed >= dial_budget {
            return Ok(());
        }
        match self.dial_discovered_candidates(
            &mut untried_iter,
            dial_budget.saturating_sub(dialed),
            now,
        )? {
            DialBatchOutcome::CapacityReached => return Ok(()),
            DialBatchOutcome::Completed {
                dialed: untried_dialed,
            } => dialed += untried_dialed,
        }
        if dialed >= dial_budget {
            return Ok(());
        }
        let _outcome: DialBatchOutcome = self.dial_discovered_candidates(
            &mut verified_reachable_iter,
            dial_budget.saturating_sub(dialed),
            now,
        )?;
        Ok(())
    }

    pub(in crate::net) fn on_peers_discovered(
        &mut self,
        from_peer: CanonicalSocketAddr,
        candidates: HashSet<CanonicalSocketAddr>,
    ) -> Result<(), error::FatalError> {
        let now = Instant::now();
        let inserted = self.add_untried_peers(from_peer, candidates, now)?;
        if inserted > 0 {
            let () = self.refill_outbound_slots(now)?;
        }
        Ok(())
    }

    pub(in crate::net) fn on_peer_announced(
        &mut self,
        from_peer: CanonicalSocketAddr,
        candidate: CanonicalSocketAddr,
    ) -> Result<(), error::FatalError> {
        let now = Instant::now();
        let _inserted: usize =
            self.add_untried_peers(from_peer, HashSet::from([candidate]), now)?;
        Ok(())
    }

    pub(in crate::net::dialer) fn handle_discovered_disconnect(
        &mut self,
        addr: CanonicalSocketAddr,
        mut known_aliases: HashSet<CanonicalPeerAddress>,
        disconnect_kind: DiscoveredDisconnectKind,
        now: Instant,
    ) -> Result<(), error::FatalError> {
        let simultaneous_dial = self.net.take_simultaneous_dial(addr);
        let canonical_peer_addr = CanonicalPeerAddress::from(addr);
        if known_aliases.is_empty()
            && self.is_known_peer(&canonical_peer_addr)?
        {
            let _: bool = known_aliases.insert(canonical_peer_addr.clone());
        }
        if !known_aliases.is_empty() {
            match disconnect_kind {
                DiscoveredDisconnectKind::NonReconnectable => {
                    let () = self.forget_discovered_peer(addr)?;
                    for peer_addr in &known_aliases {
                        let () = self.clear_retry_state(peer_addr);
                        let _: bool = self
                            .net
                            .reconnect_blocked_peers
                            .write()
                            .insert(peer_addr.clone());
                    }
                }
                DiscoveredDisconnectKind::Unverified
                | DiscoveredDisconnectKind::Verified => {
                    if let Some(peer_addr) = Self::preferred_reconnect_address(
                        &canonical_peer_addr,
                        &known_aliases,
                    ) {
                        let () = self.schedule_known_retry(
                            peer_addr,
                            known_aliases,
                            now,
                        )?;
                    }
                }
            }
        } else {
            match disconnect_kind {
                DiscoveredDisconnectKind::NonReconnectable => {
                    let () = self.forget_discovered_peer(addr)?;
                }
                DiscoveredDisconnectKind::Unverified => {
                    if simultaneous_dial {
                        let delay =
                            self.discovery_pool.record_simultaneous_dial_retry(
                                addr,
                                now,
                                &mut self.rng,
                            );
                        tracing::debug!(
                            %addr,
                            ?delay,
                            "retrying simultaneous discovered dial after delay"
                        );
                        let () = self.schedule_discovered_retry(addr, delay);
                    } else {
                        let () =
                            self.record_discovered_dial_failure(addr, now)?;
                    }
                }
                DiscoveredDisconnectKind::Verified => {
                    let () = self.discovery_pool.record_cooldown(addr, now);
                }
            }
        }
        let () = self.refill_outbound_slots(now)?;
        Ok(())
    }
}
