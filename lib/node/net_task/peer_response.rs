//! Handle peer responses

use std::{collections::HashSet, net::SocketAddr, time::Instant};

use fallible_iterator::{FallibleIterator, IteratorExt};
use futures::channel::mpsc::UnboundedSender;
use sneed::{EnvError, RoTxn, RwTxnError};

use crate::{
    net::{PeerConnectionMessage, PeerRequest, PeerResponse, peer_message},
    node::{
        error::net_task::Error,
        net_task::{
            DescendantTips, NetTask, NetTaskContext, NewTipReadyMessage,
        },
    },
    types::{Block, BmmResult, Header, Tip},
};

fn disconnect_invalid_responder(
    ctxt: &NetTaskContext,
    addr: SocketAddr,
) -> Result<(), Error> {
    let is_peer_exchange = ctxt
        .net
        .try_with_active_peer_connection(addr, |handle| {
            handle.is_peer_exchange()
        })
        .unwrap_or(false);
    let () = ctxt.net.remove_active_peer(addr);
    if is_peer_exchange {
        let () = ctxt.net.forget_discovered_peer(&ctxt.env, addr)?;
    }
    Ok(())
}

fn notify_descendant_tip_sources(
    ctxt: &NetTaskContext,
    rotxn: &RoTxn,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    tip: Option<Tip>,
    descendant_tip: Tip,
    sources: HashSet<SocketAddr>,
) -> Result<(), Error> {
    let common_ancestor_height = if let Some(tip) = tip
        && let Some(common_ancestor) = ctxt.archive.last_common_ancestor(
            rotxn,
            descendant_tip.block_hash,
            tip.block_hash,
        )? {
        Some(ctxt.archive.get_height(rotxn, common_ancestor)?)
    } else {
        None
    };
    let earliest_missing_body = ctxt
        .archive
        .iter_missing_bodies(
            rotxn,
            descendant_tip.block_hash,
            common_ancestor_height.map_or(0, |height| height + 1),
        )
        .next()?;
    // If a better tip is ready, send a notification
    'better_tip: {
        let next_tip =
            if let Some(earliest_missing_body) = earliest_missing_body {
                descendant_tips
                    .entry(earliest_missing_body)
                    .or_default()
                    .entry(descendant_tip)
                    .or_default()
                    .extend(sources.iter().cloned());

                // Parent of the earlist missing body
                ctxt.archive
                    .get_header(rotxn, earliest_missing_body)?
                    .prev_side_hash
                    .map(|tip_hash| {
                        let bmm_verification = ctxt
                            .archive
                            .get_best_main_verification(rotxn, tip_hash)?;
                        Ok::<_, Error>(Tip {
                            block_hash: tip_hash,
                            main_block_hash: bmm_verification,
                        })
                    })
                    .transpose()?
            } else {
                Some(descendant_tip)
            };
        let Some(next_tip) = next_tip else {
            break 'better_tip;
        };
        if let Some(tip) = tip
            && ctxt.archive.better_tip(rotxn, tip, next_tip)? != Some(next_tip)
        {
            break 'better_tip;
        } else {
            tracing::debug!(
                new_tip = ?next_tip,
                "sending new tip ready to sources"
            );
            for addr in sources {
                tracing::trace!(%addr, new_tip = ?next_tip, "sending new tip ready");
                let () = new_tip_ready_tx
                    .unbounded_send((next_tip, Some(addr), None))
                    .map_err(|err| {
                        Error::SendNewTipReady(err.into_send_error())
                    })?;
            }
        }
    }
    Ok(())
}

fn notify_new_tips_after_block(
    ctxt: &NetTaskContext,
    rotxn: &RoTxn,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    addr: SocketAddr,
    block: &Block,
    descendant_tip: Tip,
) -> Result<(), Error> {
    let block_hash = block.header.hash();
    let tip = ctxt
        .state
        .try_get_tip(rotxn)?
        .map(|tip_hash| {
            let bmm_verification =
                ctxt.archive.get_best_main_verification(rotxn, tip_hash)?;
            Ok::<_, Error>(Tip {
                block_hash: tip_hash,
                main_block_hash: bmm_verification,
            })
        })
        .transpose()?;
    // Find the BMM verification that is an ancestor of
    // `main_descendant_tip`
    let main_block_hash = ctxt
        .archive
        .get_bmm_results(rotxn, block_hash)?
        .into_iter()
        .map(Result::<_, Error>::Ok)
        .transpose_into_fallible()
        .find_map(|(main_block_hash, bmm_result)| match bmm_result {
            BmmResult::Failed => Ok(None),
            BmmResult::Verified => {
                if ctxt.archive.is_main_descendant(
                    rotxn,
                    main_block_hash.get(),
                    descendant_tip.main_block_hash.get(),
                )? {
                    Ok(Some(main_block_hash))
                } else {
                    Ok(None)
                }
            }
        })?
        .unwrap();
    let block_tip = Tip {
        block_hash,
        main_block_hash,
    };

    if block.header.prev_side_hash == tip.map(|tip| tip.block_hash) {
        tracing::trace!(
            ?block_tip,
            %addr,
            "sending new tip ready, originating from peer"
        );

        let () = new_tip_ready_tx
            .unbounded_send((block_tip, Some(addr), None))
            .map_err(|err| Error::SendNewTipReady(err.into_send_error()))?;
    }
    let Some(block_descendant_tips) = descendant_tips.remove(&block_hash)
    else {
        return Ok(());
    };
    for (descendant_tip, sources) in block_descendant_tips {
        let () = notify_descendant_tip_sources(
            ctxt,
            rotxn,
            descendant_tips,
            new_tip_ready_tx,
            tip,
            descendant_tip,
            sources,
        )?;
    }
    Ok(())
}

fn handle_block_response(
    ctxt: &NetTaskContext,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    addr: SocketAddr,
    req: peer_message::GetBlockRequest,
    resp: &PeerResponse,
    block: &Block,
) -> Result<(), Error> {
    let block_hash = req.block_hash;
    let descendant_tip = req.descendant_tip.unwrap();
    let ancestor = req.ancestor;
    let peer_state_id = req.peer_state_id.unwrap();
    if block.header.hash() != block_hash {
        // Invalid response
        tracing::warn!(
            %addr,
            ?req,
            ?resp,
            "Invalid response from peer; unexpected block hash"
        );
        return disconnect_invalid_responder(ctxt, addr);
    }
    {
        let mut rwtxn = ctxt.env.write_txn().map_err(EnvError::from)?;
        let () = ctxt.archive.put_body(&mut rwtxn, block_hash, &block.body)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
    }
    let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
    // Notify the peer connection if all requested block bodies are
    // now available
    {
        let ancestor_height = if let Some(ancestor) = ancestor {
            Some(ctxt.archive.get_height(&rotxn, ancestor)?)
        } else {
            None
        };
        let earliest_missing_body = ctxt
            .archive
            .iter_missing_bodies(
                &rotxn,
                block_hash,
                ancestor_height.map_or(0, |height| height + 1),
            )
            .next()?;
        if let Some(earliest_missing_body) = earliest_missing_body {
            descendant_tips
                .entry(earliest_missing_body)
                .or_default()
                .entry(descendant_tip)
                .or_default()
                .insert(addr);
        } else {
            let message = PeerConnectionMessage::BodiesAvailable(peer_state_id);
            let _: bool = ctxt.net.push_internal_message(message, addr);
        }
    }
    notify_new_tips_after_block(
        ctxt,
        &rotxn,
        descendant_tips,
        new_tip_ready_tx,
        addr,
        block,
        descendant_tip,
    )
}

fn store_headers(
    ctxt: &NetTaskContext,
    headers: &[Header],
) -> Result<(), Error> {
    let mut rwtxn = ctxt.env.write_txn().map_err(EnvError::from)?;
    for header in headers {
        let block_hash = header.hash();
        if ctxt.archive.try_get_header(&rwtxn, block_hash)?.is_none() {
            if let Some(parent) = header.prev_side_hash
                && ctxt.archive.try_get_header(&rwtxn, parent)?.is_none()
            {
                break;
            } else {
                ctxt.archive.put_header(&mut rwtxn, header)?;
            }
        }
    }
    rwtxn.commit().map_err(RwTxnError::from)?;
    Ok(())
}

fn handle_headers_response(
    ctxt: &NetTaskContext,
    addr: SocketAddr,
    req: peer_message::GetHeadersRequest,
    headers: Vec<Header>,
) -> Result<(), Error> {
    let end = req.end;
    let height = req.height.unwrap();
    let peer_state_id = req.peer_state_id.unwrap();
    // check that the end header is as requested
    let Some(end_header) = headers.last() else {
        tracing::warn!(%addr, ?req, "Invalid response from peer; missing end header");
        return disconnect_invalid_responder(ctxt, addr);
    };
    let end_header_hash = end_header.hash();
    if end_header_hash != end {
        tracing::warn!(%addr, ?req, ?end_header,"Invalid response from peer; unexpected end header");
        return disconnect_invalid_responder(ctxt, addr);
    }
    // Must be at least one header due to previous check
    let start_hash = headers.first().unwrap().prev_side_hash;
    // check that the first header is after a start block
    if let Some(start_hash) = start_hash
        && !req.start.contains(&start_hash)
    {
        tracing::warn!(%addr, ?req, %start_hash, "Invalid response from peer; invalid start hash");
        return disconnect_invalid_responder(ctxt, addr);
    }
    // check that the end header height is as expected
    {
        let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
        let start_height = if let Some(start_hash) = start_hash {
            Some(ctxt.archive.get_height(&rotxn, start_hash)?)
        } else {
            None
        };
        let end_height = match start_height {
            Some(start_height) => start_height + headers.len() as u32,
            None => headers.len() as u32 - 1,
        };
        if end_height != height {
            tracing::warn!(%addr, ?req, ?start_hash, "Invalid response from peer; invalid end height");
            return disconnect_invalid_responder(ctxt, addr);
        }
    }
    // check that headers are sequential based on prev_side_hash,
    // and no header builds on an invalidated block.
    {
        let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
        let mut prev_side_hash = start_hash;
        for header in &headers {
            if header.prev_side_hash != prev_side_hash {
                tracing::warn!(%addr, ?req, ?headers,"Invalid response from peer; non-sequential headers");
                return disconnect_invalid_responder(ctxt, addr);
            }
            if ctxt.archive.invalidated_block(&rotxn, &header.hash())? {
                tracing::warn!(%addr, ?req, ?headers,"Invalid response from peer; invalidated block header");
                return disconnect_invalid_responder(ctxt, addr);
            }
            prev_side_hash = Some(header.hash());
        }
    }
    let () = store_headers(ctxt, &headers)?;
    // Notify peer connection that headers are available
    let message = PeerConnectionMessage::Headers(peer_state_id);
    let _: bool = ctxt.net.push_internal_message(message, addr);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::node::net_task) fn handle<R>(
    ctxt: &NetTaskContext,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    pending_reconnects: &HashSet<SocketAddr>,
    reserved_outbound_slots: usize,
    addr: SocketAddr,
    resp: PeerResponse,
    req: PeerRequest,
    rng: &mut R,
) -> Result<(), Error>
where
    R: rand::CryptoRng,
{
    tracing::debug!(?req, ?resp, "starting response handler");
    match (req, resp) {
        (
            PeerRequest::GetBlock(
                req @ peer_message::GetBlockRequest {
                    descendant_tip: Some(_),
                    peer_state_id: Some(_),
                    ..
                },
            ),
            ref resp @ PeerResponse::Block(ref block),
        ) => handle_block_response(
            ctxt,
            descendant_tips,
            new_tip_ready_tx,
            addr,
            req,
            resp,
            block,
        ),
        (
            PeerRequest::GetBlock(peer_message::GetBlockRequest {
                block_hash: req_block_hash,
                descendant_tip: Some(_),
                ancestor: _,
                peer_state_id: Some(_),
            }),
            PeerResponse::NoBlock {
                block_hash: resp_block_hash,
            },
        ) if req_block_hash == resp_block_hash => Ok(()),
        (
            PeerRequest::GetHeaders(
                req @ peer_message::GetHeadersRequest {
                    height: Some(_),
                    peer_state_id: Some(_),
                    ..
                },
            ),
            PeerResponse::Headers(headers),
        ) => handle_headers_response(ctxt, addr, req, headers),
        (
            PeerRequest::GetHeaders(peer_message::GetHeadersRequest {
                start: _,
                end,
                height: _,
                peer_state_id: _,
            }),
            PeerResponse::NoHeader { block_hash },
        ) if end == block_hash => Ok(()),
        (PeerRequest::GetPeers(_), PeerResponse::Peers(peers)) => {
            let inserted = ctxt.net.add_untried_peers(
                addr,
                peers.into_iter().collect(),
                Instant::now(),
                rng,
            );
            if inserted > 0 {
                let () = NetTask::refill_outbound_peers(
                    ctxt,
                    pending_reconnects,
                    reserved_outbound_slots,
                    rng,
                )?;
            }
            Ok(())
        }
        (
            PeerRequest::PushTransaction(
                peer_message::PushTransactionRequest { transaction: _ },
            ),
            PeerResponse::TransactionAccepted(_),
        ) => Ok(()),
        (
            PeerRequest::PushTransaction(
                peer_message::PushTransactionRequest { transaction: _ },
            ),
            PeerResponse::TransactionRejected(_),
        ) => Ok(()),
        (
            req @ (PeerRequest::AnnounceListening(_)
            | PeerRequest::AnnouncePeer(_)
            | PeerRequest::GetBlock(_)
            | PeerRequest::GetHeaders(_)
            | PeerRequest::GetPeers(_)
            | PeerRequest::PushTransaction(_)),
            resp,
        ) => {
            // Invalid response
            tracing::warn!(%addr, ?req, ?resp,"Invalid response from peer");
            disconnect_invalid_responder(ctxt, addr)
        }
    }
}
