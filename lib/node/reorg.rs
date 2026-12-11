//! Connect, disconnect, and reorganize sidechain tips

use error_fatality::Fatality as _;
use fallible_iterator::FallibleIterator;
use nonempty::NonEmpty;
use sneed::{DbError, EnvError, RoTxn, RwTxn, RwTxnError};

use crate::{
    archive::Archive,
    mempool::MemPool,
    node::error::net_task::Error,
    state::{self, State},
    types::{
        BlockHash, Body, Header, MerkleRoot, Tip,
        authorization::BatchVerificationContext, proto::mainchain,
    },
};

#[allow(clippy::too_many_arguments)]
fn connect_tip(
    rwtxn: &mut RwTxn<'_>,
    archive: &Archive,
    batch_verification_ctxt: &BatchVerificationContext,
    mempool: &MemPool,
    state: &State,
    header: &Header,
    body: &Body,
    two_way_peg_data: &mainchain::TwoWayPegData,
) -> Result<(), Error> {
    let block_hash = header.hash();
    let prev_main_height =
        archive.get_main_height(rwtxn, header.prev_main_hash)?;
    // 2WPD events are connected BEFORE the block's transactions, so
    // that txs can spend eg. recreated unsuccessful-withdrawal outputs.
    let () = state.connect_two_way_peg_data(rwtxn, two_way_peg_data)?;
    let prevalidated = state.prevalidate_block(
        rwtxn,
        batch_verification_ctxt,
        header,
        prev_main_height,
        body,
    )?;
    if tracing::enabled!(tracing::Level::DEBUG) {
        let height = state.try_get_height(rwtxn)?;
        let merkle_root = state.connect_prevalidated_block(
            rwtxn,
            header,
            body,
            prevalidated,
        )?;
        tracing::debug!(?height, %merkle_root, %block_hash, "connected body")
    } else {
        let _: MerkleRoot = state.connect_prevalidated_block(
            rwtxn,
            header,
            body,
            prevalidated,
        )?;
    }
    let () = state.connect_header(rwtxn, header)?;
    // Withdrawal bundles are constructed AFTER the block's
    // transactions, so that txs in this block can still cancel
    // withdrawal outputs before they are selected.
    let () = state.maybe_create_withdrawal_bundle(rwtxn)?;
    let accumulator = state.get_accumulator(rwtxn)?;
    // TODO: are these needed?
    {
        let () = archive.put_header(rwtxn, header)?;
        let () = archive.put_body(rwtxn, block_hash, body)?;
    }
    let () = archive.put_accumulator(rwtxn, block_hash, &accumulator)?;
    for transaction in &body.transactions {
        let () = mempool.delete(rwtxn, transaction.txid())?;
    }
    let () = mempool.regenerate_proofs(rwtxn, &accumulator)?;
    Ok(())
}

pub(in crate::node) fn disconnect_tip(
    rwtxn: &mut RwTxn<'_>,
    archive: &Archive,
    mempool: &MemPool,
    state: &State,
) -> Result<(), Error> {
    let tip_block_hash =
        state.try_get_tip(rwtxn)?.ok_or(state::Error::NoTip)?;
    let tip_header = archive.get_header(rwtxn, tip_block_hash)?;
    let tip_body = archive.get_body(rwtxn, tip_block_hash)?;
    // The tip connected the mainchain events after its parent's
    // `prev_main_hash`, up to and including its own, so disconnect those.
    let two_way_peg_data = {
        let parent_prev_main_hash = tip_header
            .prev_side_hash
            .map(|parent| archive.get_header(rwtxn, parent))
            .transpose()?
            .map(|header| header.prev_main_hash);
        let block_infos: Vec<_> = archive
            .main_ancestors(rwtxn, tip_header.prev_main_hash)
            .take_while(|ancestor| {
                Ok(Some(ancestor) != parent_prev_main_hash.as_ref())
            })
            .filter_map(|ancestor| {
                let block_info =
                    archive.get_main_block_info(rwtxn, &ancestor)?;
                if block_info.events.is_empty() {
                    Ok(None)
                } else {
                    let height = archive.get_main_height(rwtxn, ancestor)?;
                    let block_info = mainchain::two_way_peg_data::BlockInfo {
                        height,
                        inner: block_info,
                    };
                    Ok(Some((ancestor, block_info)))
                }
            })
            .collect()?;
        mainchain::TwoWayPegData {
            block_info: block_infos.into_iter().rev().collect(),
        }
    };
    let () = state.disconnect_withdrawal_bundle_creation(rwtxn)?;
    let () = state.disconnect_tip_body(rwtxn, &tip_header, &tip_body)?;
    let () = state.disconnect_two_way_peg_data(rwtxn, &two_way_peg_data)?;
    let () = state.disconnect_tip_header(rwtxn, &tip_header)?;
    // TODO: revert accumulator only necessary because rustreexo does not
    // support undo yet
    {
        match state.try_get_tip(rwtxn)? {
            Some(new_tip) => {
                let accumulator = archive.get_accumulator(rwtxn, new_tip)?;
                let () = state
                    .utreexo_accumulator
                    .put(rwtxn, &(), &accumulator)
                    .map_err(DbError::from)?;
            }
            None => {
                state
                    .utreexo_accumulator
                    .delete(rwtxn, &())
                    .map_err(DbError::from)?;
            }
        };
    }
    for transaction in tip_body.authorized_transactions().iter().rev() {
        mempool.put(rwtxn, transaction)?;
    }
    let accumulator = state.get_accumulator(rwtxn)?;
    mempool.regenerate_proofs(rwtxn, &accumulator)?;
    Ok(())
}

fn get_current_tip(
    rotxn: &RoTxn,
    archive: &Archive,
    state: &State,
) -> Result<Option<Tip>, Error> {
    state
        .try_get_tip(rotxn)?
        .map(|tip_hash| {
            let bmm_verification =
                archive.get_best_main_verification(rotxn, tip_hash)?;
            Ok::<_, Error>(Tip {
                block_hash: tip_hash,
                main_block_hash: bmm_verification,
            })
        })
        .transpose()
}

/// Load the new tip and its ancestors up to, but excluding, the common
/// ancestor.
fn get_blocks_to_apply(
    rotxn: &RoTxn,
    archive: &Archive,
    new_tip: Tip,
    common_ancestor: Option<BlockHash>,
) -> Result<NonEmpty<(Header, Body)>, Error> {
    let header = archive.get_header(rotxn, new_tip.block_hash)?;
    let body = archive.get_body(rotxn, new_tip.block_hash)?;
    let ancestors = if let Some(prev_side_hash) = header.prev_side_hash {
        archive
            .ancestors(rotxn, prev_side_hash)
            .take_while(|block_hash| {
                Ok(common_ancestor.is_none_or(|common_ancestor| {
                    *block_hash != common_ancestor
                }))
            })
            .map(|block_hash| {
                let header = archive.get_header(rotxn, block_hash)?;
                let body = archive.get_body(rotxn, block_hash)?;
                Ok((header, body))
            })
            .collect()?
    } else {
        Vec::new()
    };
    Ok(NonEmpty {
        head: (header, body),
        tail: ancestors,
    })
}

fn disconnect_to_common_ancestor(
    rwtxn: &mut RwTxn<'_>,
    archive: &Archive,
    mempool: &MemPool,
    state: &State,
    tip: Option<Tip>,
    tip_height: Option<u32>,
    common_ancestor: Option<BlockHash>,
) -> Result<(), Error> {
    if let Some(tip_height) = tip_height {
        let common_ancestor_height =
            if let Some(common_ancestor) = common_ancestor {
                Some(archive.get_height(rwtxn, common_ancestor)?)
            } else {
                None
            };
        tracing::debug!(
            ?tip,
            ?tip_height,
            ?common_ancestor,
            ?common_ancestor_height,
            "Disconnecting tip until common ancestor is reached"
        );
        let disconnects =
            if let Some(common_ancestor_height) = common_ancestor_height {
                tip_height - common_ancestor_height
            } else {
                tip_height + 1
            };
        for _ in 0..disconnects {
            let () = disconnect_tip(rwtxn, archive, mempool, state)?;
        }
    }
    let tip_hash = state.try_get_tip(rwtxn)?;
    assert_eq!(tip_hash, common_ancestor);
    Ok(())
}

#[repr(transparent)]
struct TwoWayPegDataBatch {
    /// Newest first, so that `pop` returns the next entry to apply.
    remaining:
        Vec<(bitcoin::BlockHash, mainchain::two_way_peg_data::BlockInfo)>,
}

impl TwoWayPegDataBatch {
    /// Load mainchain block infos after the common ancestor's `prev_main_hash`
    /// and through the new tip's `prev_main_hash`.
    fn from_archive(
        rotxn: &RoTxn,
        archive: &Archive,
        common_ancestor: Option<BlockHash>,
        new_tip_header: &Header,
    ) -> Result<Self, Error> {
        let common_ancestor_header =
            if let Some(common_ancestor) = common_ancestor {
                Some(archive.get_header(rotxn, common_ancestor)?)
            } else {
                None
            };
        let common_ancestor_prev_main_hash =
            common_ancestor_header.map(|header| header.prev_main_hash);
        let remaining = archive
            .main_ancestors(rotxn, new_tip_header.prev_main_hash)
            .take_while(|ancestor| {
                Ok(Some(ancestor) != common_ancestor_prev_main_hash.as_ref())
            })
            .map(|ancestor| {
                let height = archive.get_main_height(rotxn, ancestor)?;
                let block_info =
                    archive.get_main_block_info(rotxn, &ancestor)?;
                let block_info = mainchain::two_way_peg_data::BlockInfo {
                    height,
                    inner: block_info,
                };
                Ok((ancestor, block_info))
            })
            .collect()
            .map_err(Error::from)?;
        Ok(Self { remaining })
    }

    /// Pop entries through `header.prev_main_hash`, returning the resulting
    /// two-way-peg data for the header.
    fn take_for_block(&mut self, header: &Header) -> mainchain::TwoWayPegData {
        let mut two_way_peg_data = mainchain::TwoWayPegData::default();
        while let Some((block_hash, block_info)) = self.remaining.pop() {
            two_way_peg_data.block_info.replace(block_hash, block_info);
            if block_hash == header.prev_main_hash {
                break;
            }
        }
        two_way_peg_data
    }
}

/// Re-org to the specified tip, if it is better than the current tip.
/// The new tip block and all ancestor blocks must exist in the node's archive.
/// A result of `Ok(true)` indicates a successful re-org.
/// A result of `Ok(false)` indicates that no re-org was attempted.
// a state error means a peer sent an invalid block; it must not be fatal
pub(in crate::node) fn reorg_to_tip<ThreadLocalStorage>(
    env: &sneed::Env<ThreadLocalStorage>,
    archive: &Archive,
    batch_verification_ctxt: &BatchVerificationContext,
    mempool: &MemPool,
    state: &State,
    new_tip: Tip,
) -> Result<bool, Error> {
    let mut rwtxn = env.write_txn().map_err(EnvError::from)?;
    let tip_height = state.try_get_height(&rwtxn)?;
    let tip = get_current_tip(&rwtxn, archive, state)?;
    if let Some(tip) = tip {
        // check that new tip is better than current tip
        if archive.better_tip(&rwtxn, tip, new_tip)? != Some(new_tip) {
            tracing::debug!(
                ?tip,
                ?new_tip,
                "New tip is not better than current tip"
            );
            return Ok(false);
        }
    }
    let common_ancestor = if let Some(tip) = tip {
        archive.last_common_ancestor(
            &rwtxn,
            tip.block_hash,
            new_tip.block_hash,
        )?
    } else {
        None
    };
    // Check that all necessary bodies exist before disconnecting tip
    let blocks_to_apply =
        get_blocks_to_apply(&rwtxn, archive, new_tip, common_ancestor)?;
    let () = disconnect_to_common_ancestor(
        &mut rwtxn,
        archive,
        mempool,
        state,
        tip,
        tip_height,
        common_ancestor,
    )?;
    let mut two_way_peg_data_batch = TwoWayPegDataBatch::from_archive(
        &rwtxn,
        archive,
        common_ancestor,
        &blocks_to_apply.head.0,
    )?;
    // Apply blocks until new tip is reached
    for (header, body) in blocks_to_apply.into_iter().rev() {
        let two_way_peg_data = two_way_peg_data_batch.take_for_block(&header);
        let () = match connect_tip(
            &mut rwtxn,
            archive,
            batch_verification_ctxt,
            mempool,
            state,
            &header,
            &body,
            &two_way_peg_data,
        ) {
            Ok(()) => (),
            Err(err) => {
                if !err.is_fatal() {
                    // The stored body for this block failed validation (e.g. a peer
                    // supplied a body whose contents do not match the header's merkle
                    // root). Abort the reorg and discard the invalid body from the
                    // archive so that the block is reported missing again and the real
                    // body is re-requested, instead of the archive staying poisoned.
                    drop(rwtxn);
                    let mut rwtxn = env.write_txn()?;
                    let () = archive.delete_body(
                        &mut rwtxn,
                        header.hash(),
                        &body,
                    )?;
                    rwtxn.commit()?;
                }
                return Err(err);
            }
        };
        let new_tip = get_current_tip(&rwtxn, archive, state)?.unwrap();
        if let Some(tip) = tip
            && archive.better_tip(&rwtxn, tip, new_tip)? != Some(new_tip)
        {
            continue;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        tracing::info!("synced to tip: {}", new_tip.block_hash);
        rwtxn = env.write_txn().map_err(EnvError::from)?;
    }
    let tip = state.try_get_tip(&rwtxn)?;
    assert_eq!(tip, Some(new_tip.block_hash));
    rwtxn.commit().map_err(RwTxnError::from)?;
    tracing::info!("synced to tip: {}", new_tip.block_hash);
    Ok(true)
}
