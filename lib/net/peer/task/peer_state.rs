//! Peer tip comparison and synchronization state checks.

use std::{cmp::Ordering, collections::HashSet};

use fallible_iterator::FallibleIterator;
use futures::channel::mpsc;

use crate::{
    archive,
    net::peer::{
        BanReason, ConnectionContext, Info, PeerState, PeerStateId, TipInfo,
        error::blocking_task, message, request_queue, task::TaskRunner,
    },
    types::{BlockHash, BmmResult, Tip},
};

impl TaskRunner {
    /// Check if peer tip is better, requesting headers if necessary.
    /// `peer_tip_main_height` MUST be the mainchain height of
    /// `peer_tip_info.tip.main_block_hash`.
    /// Returns `Some(true)` if the peer tip is better and headers are available,
    /// `Some(false)` if the peer tip is better and headers were requested,
    /// and `None` if the peer tip is not better.
    fn check_peer_tip_and_request_headers(
        ctxt: &ConnectionContext,
        request_queue: &request_queue::Sender,
        tip_info: Option<&TipInfo>,
        peer_tip_info: &TipInfo,
        peer_state_id: PeerStateId,
    ) -> Result<Option<bool>, blocking_task::TaskError> {
        let peer_tip_main_height = {
            let rotxn = ctxt.env.read_txn()?;
            let Some(peer_tip_main_header_info) =
                ctxt.archive.try_get_main_header_info(
                    &rotxn,
                    peer_tip_info.tip.main_block_hash.as_ref(),
                )?
            else {
                return Ok(None);
            };
            // If the peer's mainchain tip is not an ancestor of ours, then ignore
            // the peer tip.
            {
                let Some(side_tips_tip) = ctxt
                    .archive
                    .side_tips()
                    .get_mainchain_tip(&rotxn)
                    .map_err(archive::Error::from)?
                    .try_block_hash()
                else {
                    return Ok(None);
                };
                if !ctxt.archive.is_main_descendant(
                    &rotxn,
                    peer_tip_info.tip.main_block_hash.get(),
                    side_tips_tip.get(),
                )? {
                    return Ok(None);
                }
            }
            peer_tip_main_header_info.height
        };
        // The height attached to a headers request is only used to size the
        // read budget for the response. The peer-supplied height is untrusted,
        // so clamp it: a block at height `h` requires `h` distinct mainchain
        // blocks, so the peer tip's height cannot exceed the mainchain height
        // of the mainchain block that its BMM commitment lives in.
        let headers_height =
            peer_tip_info.block_height.min(peer_tip_main_height);
        // Check if the peer tip is better, requesting headers if necessary
        let Some(tip_info) = tip_info else {
            // No tip.
            // Request headers from peer if necessary
            let rotxn = ctxt.env.read_txn()?;
            if ctxt
                .archive
                .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                .is_none()
            {
                let request = message::GetHeadersRequest {
                    start: HashSet::new(),
                    end: peer_tip_info.tip.block_hash,
                    height: Some(headers_height),
                    peer_state_id: Some(peer_state_id),
                };
                let _: bool = request_queue.send_request(request.into())?;
                return Ok(Some(false));
            } else {
                return Ok(Some(true));
            }
        };
        match (
            tip_info.total_work.cmp(&peer_tip_info.total_work),
            tip_info.block_height.cmp(&peer_tip_info.block_height),
        ) {
            (Ordering::Less | Ordering::Equal, Ordering::Less) => {
                // No tip ancestor can have greater height,
                // so peer tip is better.
                // Request headers if necessary
                let rotxn = ctxt.env.read_txn()?;
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    Ok(Some(false))
                } else {
                    Ok(Some(true))
                }
            }
            (Ordering::Equal | Ordering::Greater, Ordering::Greater) => {
                // No peer tip ancestor can have greater height,
                // so tip is better.
                // Nothing to do in this case
                Ok(None)
            }
            (Ordering::Less, Ordering::Equal) => {
                // Within the same mainchain lineage, prefer lower work
                // Otherwise, prefer tip with greater work
                let rotxn = ctxt.env.read_txn()?;
                if ctxt.archive.shared_mainchain_lineage(
                    &rotxn,
                    tip_info.tip.main_block_hash.get(),
                    peer_tip_info.tip.main_block_hash.get(),
                )? {
                    // Nothing to do in this case
                    return Ok(None);
                }
                // Request headers if necessary
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    Ok(Some(false))
                } else {
                    Ok(Some(true))
                }
            }
            (Ordering::Greater, Ordering::Equal) => {
                // Within the same mainchain lineage, prefer lower work
                // Otherwise, prefer tip with greater work
                let rotxn = ctxt.env.read_txn()?;
                if !ctxt.archive.shared_mainchain_lineage(
                    &rotxn,
                    tip_info.tip.main_block_hash.get(),
                    peer_tip_info.tip.main_block_hash.get(),
                )? {
                    // Nothing to do in this case
                    return Ok(None);
                }
                // Request headers if necessary
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    Ok(Some(false))
                } else {
                    Ok(Some(true))
                }
            }
            (Ordering::Less, Ordering::Greater) => {
                // Need to check if tip ancestor before common
                // mainchain ancestor had greater or equal height
                let rotxn = ctxt.env.read_txn()?;
                let main_ancestor = ctxt.archive.last_common_main_ancestor(
                    &rotxn,
                    tip_info.tip.main_block_hash.get(),
                    peer_tip_info.tip.main_block_hash.get(),
                )?;
                let tip_ancestor_height = ctxt
                    .archive
                    .ancestors(&rotxn, tip_info.tip.block_hash)
                    .find_map(|tip_ancestor| {
                        let header =
                            ctxt.archive.get_header(&rotxn, tip_ancestor)?;
                        if !ctxt.archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            main_ancestor,
                        )? {
                            return Ok(None);
                        }
                        if header.prev_main_hash == main_ancestor {
                            return Ok(None);
                        }
                        ctxt.archive.get_height(&rotxn, tip_ancestor).map(Some)
                    })?;
                if tip_ancestor_height >= Some(peer_tip_info.block_height) {
                    // Nothing to do in this case
                    return Ok(None);
                }
                // Request headers if necessary
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    Ok(Some(false))
                } else {
                    Ok(Some(true))
                }
            }
            (Ordering::Greater, Ordering::Less) => {
                // Need to check if peer's tip ancestor before common
                // mainchain ancestor had greater or equal height
                let rotxn = ctxt.env.read_txn()?;
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    return Ok(Some(false));
                }
                let main_ancestor = ctxt.archive.last_common_main_ancestor(
                    &rotxn,
                    tip_info.tip.main_block_hash.get(),
                    peer_tip_info.tip.main_block_hash.get(),
                )?;
                let peer_tip_ancestor_height = ctxt
                    .archive
                    .ancestors(&rotxn, peer_tip_info.tip.block_hash)
                    .find_map(|peer_tip_ancestor| {
                        let header = ctxt
                            .archive
                            .get_header(&rotxn, peer_tip_ancestor)?;
                        if !ctxt.archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            main_ancestor,
                        )? {
                            return Ok(None);
                        }
                        if header.prev_main_hash == main_ancestor {
                            return Ok(None);
                        }
                        ctxt.archive
                            .get_height(&rotxn, peer_tip_ancestor)
                            .map(Some)
                    })?;
                if peer_tip_ancestor_height < Some(tip_info.block_height) {
                    // Nothing to do in this case
                    Ok(None)
                } else {
                    Ok(Some(true))
                }
            }
            (Ordering::Equal, Ordering::Equal) => {
                // If the peer tip is the same as the tip, nothing to do
                if peer_tip_info.tip.block_hash == tip_info.tip.block_hash {
                    return Ok(None);
                }
                // Need to compare tip ancestor and peer's tip ancestor
                // before common mainchain ancestor
                let rotxn = ctxt.env.read_txn()?;
                if ctxt
                    .archive
                    .try_get_header(&rotxn, peer_tip_info.tip.block_hash)?
                    .is_none()
                {
                    let start =
                        HashSet::from_iter(ctxt.archive.get_block_locator(
                            &rotxn,
                            tip_info.tip.block_hash,
                        )?);
                    let request = message::GetHeadersRequest {
                        start,
                        end: peer_tip_info.tip.block_hash,
                        height: Some(headers_height),
                        peer_state_id: Some(peer_state_id),
                    };
                    let _: bool = request_queue.send_request(request.into())?;
                    return Ok(Some(false));
                }
                let main_ancestor = ctxt.archive.last_common_main_ancestor(
                    &rotxn,
                    tip_info.tip.main_block_hash.get(),
                    peer_tip_info.tip.main_block_hash.get(),
                )?;
                let main_ancestor_height =
                    ctxt.archive.get_main_height(&rotxn, main_ancestor)?;
                let (tip_ancestor_height, tip_ancestor_work) = ctxt
                    .archive
                    .ancestors(&rotxn, tip_info.tip.block_hash)
                    .find_map(|tip_ancestor| {
                        let header =
                            ctxt.archive.get_header(&rotxn, tip_ancestor)?;
                        if !ctxt.archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            main_ancestor,
                        )? {
                            return Ok(None);
                        }
                        if header.prev_main_hash == main_ancestor {
                            return Ok(None);
                        }
                        let height =
                            ctxt.archive.get_height(&rotxn, tip_ancestor)?;
                        // Find mainchain block hash to get total work
                        let main_block = {
                            let prev_height = ctxt.archive.get_main_height(
                                &rotxn,
                                header.prev_main_hash,
                            )?;
                            let height = prev_height + 1;
                            ctxt.archive.get_nth_main_ancestor(
                                &rotxn,
                                main_ancestor,
                                main_ancestor_height - height,
                            )?
                        };
                        let work =
                            ctxt.archive.get_total_work(&rotxn, main_block)?;
                        Ok(Some((height, work)))
                    })?
                    .map_or((None, None), |(height, work)| {
                        (Some(height), Some(work))
                    });
                let (peer_tip_ancestor_height, peer_tip_ancestor_work) = ctxt
                    .archive
                    .ancestors(&rotxn, peer_tip_info.tip.block_hash)
                    .find_map(|peer_tip_ancestor| {
                        let header = ctxt
                            .archive
                            .get_header(&rotxn, peer_tip_ancestor)?;
                        if !ctxt.archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            main_ancestor,
                        )? {
                            return Ok(None);
                        }
                        if header.prev_main_hash == main_ancestor {
                            return Ok(None);
                        }
                        let height = ctxt
                            .archive
                            .get_height(&rotxn, peer_tip_ancestor)?;
                        // Find mainchain block hash to get total work
                        let main_block = {
                            let prev_height = ctxt.archive.get_main_height(
                                &rotxn,
                                header.prev_main_hash,
                            )?;
                            let height = prev_height + 1;
                            ctxt.archive.get_nth_main_ancestor(
                                &rotxn,
                                main_ancestor,
                                main_ancestor_height - height,
                            )?
                        };
                        let work =
                            ctxt.archive.get_total_work(&rotxn, main_block)?;
                        Ok(Some((height, work)))
                    })?
                    .map_or((None, None), |(height, work)| {
                        (Some(height), Some(work))
                    });
                match (
                    tip_ancestor_work.cmp(&peer_tip_ancestor_work),
                    tip_ancestor_height.cmp(&peer_tip_ancestor_height),
                ) {
                    (Ordering::Less | Ordering::Equal, Ordering::Equal)
                    | (_, Ordering::Greater) => {
                        // Peer tip is not better, nothing to do
                        Ok(None)
                    }
                    (Ordering::Greater, Ordering::Equal)
                    | (_, Ordering::Less) => {
                        // Peer tip is better
                        Ok(Some(true))
                    }
                }
            }
        }
    }

    /// * Check claimed work
    /// * Check that BMM commitment matches peer tip
    /// * Check if peer tip is better, requesting headers if necessary
    /// * If peer tip is better:
    ///   * request headers if missing
    ///   * verify BMM
    ///   * request missing bodies
    ///   * notify net task / node that new tip is ready
    pub(in crate::net::peer::task) fn process_peer_state(
        ctxt: &ConnectionContext,
        info_tx: &mpsc::UnboundedSender<Info>,
        request_queue: &request_queue::Sender,
        peer_state: &PeerState,
    ) -> Result<(), blocking_task::TaskError> {
        let Some(peer_tip_info) = peer_state.tip_info else {
            // Nothing to do in this case
            return Ok(());
        };
        let tip_info = 'tip_info: {
            let rotxn = ctxt.env.read_txn()?;
            let Some(tip) = ctxt.state.try_get_tip(&rotxn)? else {
                break 'tip_info None;
            };
            let tip_height = ctxt
                .state
                .try_get_height(&rotxn)?
                .expect("Height should be known for tip");
            let bmm_verification =
                ctxt.archive.get_best_main_verification(&rotxn, tip)?;
            let total_work = ctxt
                .archive
                .get_total_work(&rotxn, bmm_verification.get())?;
            let tip = Tip {
                block_hash: tip,
                main_block_hash: bmm_verification,
            };
            Some(TipInfo {
                tip,
                block_height: tip_height,
                total_work,
            })
        };
        // Check claimed work and verify BMM commitment
        {
            let rotxn = ctxt.env.read_txn()?;
            if ctxt
                .archive
                .try_get_main_header_info(
                    &rotxn,
                    peer_tip_info.tip.main_block_hash.as_ref(),
                )?
                .is_none()
            {
                return Ok(());
            }
            let computed_total_work = ctxt.archive.get_total_work(
                &rotxn,
                peer_tip_info.tip.main_block_hash.get(),
            )?;
            if peer_tip_info.total_work != computed_total_work {
                let ban_reason = BanReason::IncorrectTotalWork {
                    tip: peer_tip_info.tip,
                    total_work: peer_tip_info.total_work,
                };
                return Err(blocking_task::TaskError::PeerBan(ban_reason));
            }
            let bmm_commitment = ctxt
                .archive
                .get_main_block_info(
                    &rotxn,
                    peer_tip_info.tip.main_block_hash.as_ref(),
                )?
                .bmm_commitment;
            if bmm_commitment != Some(peer_tip_info.tip.block_hash) {
                let ban_reason =
                    BanReason::BmmVerificationFailed(peer_tip_info.tip);
                return Err(blocking_task::TaskError::PeerBan(ban_reason));
            }
        };
        // Check if the peer tip is better, requesting headers if necessary
        match Self::check_peer_tip_and_request_headers(
            ctxt,
            request_queue,
            tip_info.as_ref(),
            &peer_tip_info,
            peer_state.into(),
        )? {
            Some(false) | None => return Ok(()),
            Some(true) => (),
        }
        // Check BMM now that headers are available
        {
            let rotxn = ctxt.env.read_txn()?;
            let Some(BmmResult::Verified) = ctxt.archive.try_get_bmm_result(
                &rotxn,
                peer_tip_info.tip.block_hash,
                peer_tip_info.tip.main_block_hash,
            )?
            else {
                let ban_reason =
                    BanReason::BmmVerificationFailed(peer_tip_info.tip);
                return Err(blocking_task::TaskError::PeerBan(ban_reason));
            };
        }
        // Request missing bodies, or notify that a new tip is ready
        let (common_ancestor, missing_bodies): (
            Option<BlockHash>,
            Vec<BlockHash>,
        ) = {
            let rotxn = ctxt.env.read_txn()?;
            let common_ancestor = if let Some(tip_info) = tip_info {
                ctxt.archive.last_common_ancestor(
                    &rotxn,
                    tip_info.tip.block_hash,
                    peer_tip_info.tip.block_hash,
                )?
            } else {
                None
            };
            const MAX_BLOCK_REQUESTS: usize = 100;
            let start_height = if let Some(common_ancestor) = common_ancestor {
                ctxt.archive.get_height(&rotxn, common_ancestor)?
            } else {
                0
            };
            let missing_bodies = ctxt
                .archive
                .iter_missing_bodies(
                    &rotxn,
                    peer_tip_info.tip.block_hash,
                    start_height,
                )
                .take(MAX_BLOCK_REQUESTS)
                .collect()?;
            (common_ancestor, missing_bodies)
        };
        if missing_bodies.is_empty() {
            let info = Info::NewTipReady(peer_tip_info.tip);
            info_tx
                .unbounded_send(info)
                .map_err(|_| blocking_task::TaskError::SendInfo)?;
        } else {
            // Request missing bodies
            missing_bodies.into_iter().try_for_each(|block_hash| {
                let request = message::GetBlockRequest {
                    block_hash,
                    descendant_tip: Some(peer_tip_info.tip),
                    peer_state_id: Some(peer_state.into()),
                    ancestor: common_ancestor,
                };
                let _: bool = request_queue.send_request(request.into())?;
                Ok::<_, blocking_task::TaskError>(())
            })?;
        }
        Ok(())
    }
}
