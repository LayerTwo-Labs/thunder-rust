//! Peer connection task

use std::{
    cmp::Ordering,
    collections::HashSet,
    sync::{Arc, atomic::AtomicBool},
};

use bitcoin::hashes::Hash as _;
use fallible_iterator::FallibleIterator;
use futures::{StreamExt as _, channel::mpsc};
use hashlink::LinkedHashMap;
use quinn::SendStream;
use sneed::{EnvError, RoTxn};
use thunder_types::Block;

use crate::{
    archive,
    net::peer::{
        BanReason, Connection, ConnectionContext, Info, MIN_PEER_VERSION,
        PeerState, PeerStateId, Request, TipInfo,
        error::{self, Error, blocking_task},
        mailbox::{
            self, BlockingTaskFn, ForwardResponseItem, ForwardResponseResult,
            InternalMessage, MailboxItem,
        },
        message::{self, Heartbeat, RequestMessage, ResponseMessage},
        request_queue,
    },
    types::{
        AuthorizedTransaction, BlockHash, BmmResult, Header,
        NonZeroBitcoinBlockHash, Tip, VERSION, Version,
    },
    util::join_set,
};

/// Maximum number of peer states retained per connection.
/// Peer states are retained so that follow-up internal messages can be
/// associated with the peer state that prompted them. A peer chooses the
/// contents of its own heartbeats, so it can produce an unlimited number of
/// distinct peer states; the cache must therefore be bounded.
const MAX_PEER_STATES: usize = 256;

/// Maximum number of heartbeats with a peer mainchain tip outside our
/// mainchain tip's ancestry while our own mainchain tip stays unchanged,
/// before disconnecting the peer without reconnecting.
const MAX_UNKNOWN_MAINCHAIN_TIP_HEARTBEATS: usize = 16;

type PeerStateChanged = bool;

/// Mutable per-connection state owned by [`ConnectionTask::run`].
#[derive(Debug)]
struct TaskState {
    /// Current peer state
    peer_state: Option<PeerStateId>,
    /// Known peer states, bounded to [`MAX_PEER_STATES`]
    peer_states: LinkedHashMap<PeerStateId, PeerState>,
    /// Local mainchain tip last observed on this connection
    local_mainchain_tip: bitcoin::BlockHash,
    /// Heartbeats received with a peer mainchain tip outside
    /// `local_mainchain_tip`'s ancestry while `local_mainchain_tip` stayed
    /// unchanged (not necessarily consecutive)
    unknown_mainchain_tip_heartbeats: usize,
}

impl Default for TaskState {
    fn default() -> Self {
        Self {
            peer_state: None,
            peer_states: LinkedHashMap::new(),
            local_mainchain_tip: bitcoin::BlockHash::all_zeros(),
            unknown_mainchain_tip_heartbeats: 0,
        }
    }
}

impl TaskState {
    /// Update the local mainchain tip, resetting the unknown peer tip counter
    /// if the local tip has changed (indicating we may be syncing toward the
    /// peer).
    fn update_local_tip(&mut self, local_tip: bitcoin::BlockHash) {
        if self.local_mainchain_tip != local_tip {
            self.local_mainchain_tip = local_tip;
            self.unknown_mainchain_tip_heartbeats = 0;
        }
    }

    /// Validate a peer's state against our local mainchain tip ancestry and
    /// cache it if valid, evicting the least recently received states if the
    /// cache is full. Returns whether the peer state changed.
    fn handle_peer_state(
        &mut self,
        rotxn: &RoTxn,
        archive: &archive::Archive,
        peer_state: PeerState,
    ) -> Result<PeerStateChanged, error::task::HandlePeerState> {
        if let Some(peer_tip_info) = peer_state.tip_info {
            let peer_main_tip = peer_tip_info.tip.main_block_hash;
            let local_main_tip = archive
                .side_tips()
                .get_mainchain_tip(rotxn)
                .map_err(archive::Error::from)?
                .block_hash();
            self.update_local_tip(local_main_tip);
            let Some(local_main_tip) =
                NonZeroBitcoinBlockHash::new(local_main_tip)
            else {
                return Ok(false);
            };
            let in_ancestry = archive
                .try_get_main_header_info(rotxn, peer_main_tip.as_ref())?
                .is_some()
                && archive.is_main_descendant(
                    rotxn,
                    peer_main_tip.get(),
                    local_main_tip.get(),
                )?;
            if !in_ancestry {
                self.unknown_mainchain_tip_heartbeats += 1;
                if self.unknown_mainchain_tip_heartbeats
                    >= MAX_UNKNOWN_MAINCHAIN_TIP_HEARTBEATS
                {
                    return Err(error::task::UnknownPeerMainchainTip {
                        peer_main_tip,
                        local_main_tip,
                    }
                    .into());
                }
                return Ok(false);
            }
        }
        let peer_state_id = (&peer_state).into();
        // Inserts at the back of the linked list, so that evicting from the
        // front evicts the least recently received peer state
        self.peer_states.insert(peer_state_id, peer_state);
        while self.peer_states.len() > MAX_PEER_STATES {
            let _evicted = self.peer_states.pop_front();
        }
        let changed = self.peer_state != Some(peer_state_id);
        self.peer_state = Some(peer_state_id);
        Ok(changed)
    }
}

/// Refuse peers whose consensus rules differ from ours, before acting on
/// anything they send. Closes the connection without reconnecting.
fn check_peer_version(version: Version) -> Result<(), Error> {
    if version < MIN_PEER_VERSION {
        Err(Error::IncompatibleVersion { version })
    } else {
        Ok(())
    }
}

pub(in crate::net::peer) struct ConnectionTask {
    pub connection: Connection,
    pub ctxt: ConnectionContext,
    pub info_tx: mpsc::UnboundedSender<Info>,
    /// Sender for the task's mailbox
    pub mailbox_rx: mailbox::Receiver,
    /// Receiver for the task's mailbox
    pub mailbox_tx: mailbox::Sender,
    /// `True` if a valid message has been received successfully
    pub received_msg_successfully: Arc<AtomicBool>,
}

impl ConnectionTask {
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
    fn handle_peer_state(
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

    fn handle_get_block(
        ctxt: &ConnectionContext,
        forward_response_spawner: &join_set::Spawner<ForwardResponseResult>,
        response_tx: SendStream,
        block_hash: BlockHash,
    ) {
        let env = ctxt.env.clone();
        let archive = ctxt.archive.clone();
        forward_response_spawner.spawn_blocking(move || {
            let (header, body) = {
                let rotxn = env.read_txn()?;
                let header = archive.try_get_header(&rotxn, block_hash)?;
                let body = archive.try_get_body(&rotxn, block_hash)?;
                (header, body)
            };
            let response = match (header, body) {
                (Some(header), Some(body)) => {
                    ResponseMessage::Block(Box::new(Block { header, body }))
                }
                (_, _) => ResponseMessage::NoBlock { block_hash },
            };
            let serialized_response = bincode::serialize(&response)?;
            Ok(ForwardResponseItem {
                serialized_response,
                response_tx,
            })
        });
    }

    fn handle_get_headers(
        ctxt: &ConnectionContext,
        forward_response_spawner: &join_set::Spawner<ForwardResponseResult>,
        response_tx: SendStream,
        start: HashSet<BlockHash>,
        end: BlockHash,
    ) {
        let env = ctxt.env.clone();
        let archive = ctxt.archive.clone();
        forward_response_spawner.spawn_blocking(move || {
            let response = {
                let rotxn = env.read_txn()?;
                if archive.try_get_header(&rotxn, end)?.is_some() {
                    let mut headers: Vec<Header> = archive
                        .ancestor_headers(&rotxn, end)
                        .take_while(|(block_hash, _)| {
                            Ok(!start.contains(block_hash))
                        })
                        .map(|(_, header)| Ok(header))
                        .collect()?;
                    headers.reverse();
                    ResponseMessage::Headers(headers)
                } else {
                    ResponseMessage::NoHeader { block_hash: end }
                }
            };
            let serialized_response = bincode::serialize(&response)?;
            Ok(ForwardResponseItem {
                serialized_response,
                response_tx,
            })
        });
    }

    async fn handle_push_tx(
        ctxt: &ConnectionContext,
        info_tx: &mpsc::UnboundedSender<Info>,
        response_tx: SendStream,
        tx: AuthorizedTransaction,
    ) -> Result<(), Error> {
        let txid = tx.transaction.txid();
        let validate_tx_result = {
            let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
            let main_tip = ctxt
                .archive
                .side_tips()
                .get_mainchain_tip(&rotxn)
                .map_err(archive::Error::from)?;
            let main_tip_height = ctxt
                .archive
                .get_main_height(&rotxn, main_tip.block_hash())?;
            ctxt.state.validate_transaction(
                &rotxn,
                &ctxt.batch_verification_ctxt,
                main_tip_height,
                &tx,
            )
        };
        match validate_tx_result {
            Err(err) => {
                Connection::send_response(
                    ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionRejected(txid),
                )
                .await?;
                Err(Error::from(err))
            }
            Ok(_) => {
                Connection::send_response(
                    ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionAccepted(txid),
                )
                .await?;
                info_tx
                    .unbounded_send(Info::NewTransaction(tx))
                    .map_err(|_| Error::SendInfo)?;
                Ok(())
            }
        }
    }

    async fn handle_peer_request(
        ctxt: &Arc<ConnectionContext>,
        info_tx: &mpsc::UnboundedSender<Info>,
        mailbox_sender: &mailbox::Sender,
        task_state: &mut TaskState,
        response_tx: SendStream,
        request_msg: RequestMessage,
    ) -> Result<(), Error> {
        match request_msg {
            RequestMessage::Heartbeat(heartbeat) => {
                let new_peer_state = heartbeat.0;
                let () = check_peer_version(new_peer_state.version)?;
                let state_changed = {
                    let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
                    task_state.handle_peer_state(
                        &rotxn,
                        &ctxt.archive,
                        new_peer_state,
                    )?
                };
                if state_changed {
                    let ctxt = Arc::clone(ctxt);
                    let info_tx = info_tx.clone();
                    let request_queue = mailbox_sender.request_tx.clone();
                    let () = mailbox_sender
                        .blocking_task_queue_tx
                        .unbounded_send(Box::new(move || {
                            Self::handle_peer_state(
                                &ctxt,
                                &info_tx,
                                &request_queue,
                                &new_peer_state,
                            )
                        }))
                        .map_err(|_| Error::SendBlockingTask)?;
                }
                Ok(())
            }
            RequestMessage::Request(Request::GetBlock(
                message::GetBlockRequest {
                    block_hash,
                    descendant_tip: _,
                    ancestor: _,
                    peer_state_id: _,
                },
            )) => {
                let () = Self::handle_get_block(
                    ctxt,
                    &mailbox_sender.forward_response_spawner,
                    response_tx,
                    block_hash,
                );
                Ok(())
            }
            RequestMessage::Request(Request::GetHeaders(
                message::GetHeadersRequest {
                    start,
                    end,
                    height: _,
                    peer_state_id: _,
                },
            )) => {
                let () = Self::handle_get_headers(
                    ctxt,
                    &mailbox_sender.forward_response_spawner,
                    response_tx,
                    start,
                    end,
                );
                Ok(())
            }
            RequestMessage::Request(Request::PushTransaction(
                message::PushTransactionRequest { transaction },
            )) => {
                Self::handle_push_tx(ctxt, info_tx, response_tx, transaction)
                    .await
            }
        }
    }

    fn handle_internal_message(
        ctxt: &Arc<ConnectionContext>,
        info_tx: &mpsc::UnboundedSender<Info>,
        request_queue: &request_queue::Sender,
        blocking_task_queue_tx: &mpsc::UnboundedSender<BlockingTaskFn>,
        task_state: &TaskState,
        msg: InternalMessage,
    ) -> Result<(), Error> {
        match msg {
            InternalMessage::ForwardRequest(request) => {
                let _: bool = request_queue.send_request(request)?;
            }
            InternalMessage::Headers(peer_state_id)
            | InternalMessage::BodiesAvailable(peer_state_id) => {
                let Some(peer_state) =
                    task_state.peer_states.get(&peer_state_id).copied()
                else {
                    // The peer state may have been evicted from the bounded
                    // cache, so dropping the message is preferable to killing
                    // the connection
                    let err = Error::MissingPeerState(peer_state_id);
                    tracing::warn!("{err}");
                    return Ok(());
                };
                let ctxt = Arc::clone(ctxt);
                let info_tx = info_tx.clone();
                let request_queue = request_queue.clone();
                let () = blocking_task_queue_tx
                    .unbounded_send(Box::new(move || {
                        Self::handle_peer_state(
                            &ctxt,
                            &info_tx,
                            &request_queue,
                            &peer_state,
                        )
                    }))
                    .map_err(|_| Error::SendBlockingTask)?;
            }
        }
        Ok(())
    }

    pub async fn run(self) -> Result<(), Error> {
        let ctxt = Arc::new(self.ctxt);
        let mut task_state = TaskState::default();
        let mut mailbox_stream = self
            .mailbox_rx
            .into_stream(self.connection, &self.received_msg_successfully);
        while let Some(mailbox_item) = mailbox_stream.next().await {
            match mailbox_item {
                MailboxItem::Error(err) => return Err(err.into()),
                MailboxItem::InternalMessage(msg) => {
                    let () = Self::handle_internal_message(
                        &ctxt,
                        &self.info_tx,
                        &self.mailbox_tx.request_tx,
                        &self.mailbox_tx.blocking_task_queue_tx,
                        &task_state,
                        msg,
                    )?;
                }
                MailboxItem::ForwardResponse(ForwardResponseItem {
                    serialized_response,
                    response_tx,
                }) => {
                    let magic_bytes = ctxt.magic_bytes;
                    self.mailbox_tx.send_response_spawner.spawn(async move {
                        Connection::send_serialized_response(
                            magic_bytes,
                            response_tx,
                            &serialized_response,
                        )
                        .await
                    });
                }
                MailboxItem::Heartbeat => {
                    let tip_info = 'tip_info: {
                        let rotxn =
                            ctxt.env.read_txn().map_err(EnvError::from)?;
                        let Some(tip) = ctxt.state.try_get_tip(&rotxn)? else {
                            break 'tip_info None;
                        };
                        let tip_height = ctxt
                            .state
                            .try_get_height(&rotxn)?
                            .expect("Height for tip should be known");
                        let bmm_verification = ctxt
                            .archive
                            .get_best_main_verification(&rotxn, tip)?;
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
                    let heartbeat_msg = Heartbeat(PeerState {
                        tip_info,
                        version: *VERSION,
                    });
                    self.mailbox_tx.request_tx.send_heartbeat(heartbeat_msg)?;
                }
                MailboxItem::PeerRequest((request, response_tx)) => {
                    let () = Self::handle_peer_request(
                        &ctxt,
                        &self.info_tx,
                        &self.mailbox_tx,
                        &mut task_state,
                        response_tx,
                        request,
                    )
                    .await?;
                }
                MailboxItem::PeerResponse(peer_response) => {
                    let info = match peer_response.response {
                        Ok(resp) => Info::Response(Box::new((
                            resp,
                            peer_response.request,
                        ))),
                        Err(err) => Info::Error {
                            err: err.into(),
                            resolved_peer_addr: ctxt.resolved_address.clone(),
                        },
                    };
                    if self.info_tx.unbounded_send(info).is_err() {
                        tracing::error!("Failed to send response info")
                    };
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_PEER_STATES, TaskState};
    use crate::{
        archive::Archive,
        net::peer::{PeerState, PeerStateId},
        types::Version,
    };

    fn peer_state(patch: u64) -> PeerState {
        PeerState {
            tip_info: None,
            version: Version {
                major: 0,
                minor: 0,
                patch,
            },
        }
    }

    /// A peer controls the contents of its own heartbeats, so it can send
    /// arbitrarily many distinct peer states over a single connection. The
    /// per-connection cache of known peer states must stay bounded, retaining
    /// the most recently received states.
    #[test]
    fn peer_state_cache_is_bounded() -> anyhow::Result<()> {
        let temp_dir = temp_dir::TempDir::new()?;
        let mut opts = heed::EnvOpenOptions::new();
        opts.map_size(64 * 1024 * 1024).max_dbs(Archive::NUM_DBS);
        let env = unsafe { sneed::Env::open(&opts, temp_dir.path()) }?;
        let archive = Archive::new(&env)?;
        let rotxn = env.read_txn()?;
        let mut task_state = TaskState::default();
        let peer_state_ids: Vec<PeerStateId> = (0..2 * MAX_PEER_STATES)
            .map(|patch| {
                let state = peer_state(patch as u64);
                let _changed =
                    task_state.handle_peer_state(&rotxn, &archive, state)?;
                Ok::<_, anyhow::Error>(PeerStateId::from(&state))
            })
            .collect::<Result<_, _>>()?;
        assert_eq!(task_state.peer_states.len(), MAX_PEER_STATES);
        for (idx, peer_state_id) in peer_state_ids.iter().enumerate() {
            assert_eq!(
                task_state.peer_states.contains_key(peer_state_id),
                idx >= peer_state_ids.len() - MAX_PEER_STATES,
                "unexpected cache membership for peer state {idx}"
            );
        }
        Ok(())
    }
}
