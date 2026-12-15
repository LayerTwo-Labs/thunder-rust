//! Handle peer responses

use std::collections::HashSet;

use fallible_iterator::{FallibleIterator, IteratorExt};
use futures::channel::mpsc::UnboundedSender;
use sneed::{EnvError, RoTxn, RwTxnError};

use crate::{
    net::{ConnectionKey, PeerConnectionMessage, peer_message},
    node::{
        error::net_task::Error,
        net_task::{DescendantTips, NetTaskContext, NewTipReadyMessage},
    },
    types::{Block, BmmResult, Header, Tip},
};

fn disconnect_invalid_responder(
    ctxt: &NetTaskContext,
    key: ConnectionKey,
) -> Result<(), Error> {
    let () = ctxt.net.disconnect_invalid_peer(&ctxt.env, key)?;
    Ok(())
}

fn notify_descendant_tip_sources(
    ctxt: &NetTaskContext,
    rotxn: &RoTxn,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    tip: Option<Tip>,
    descendant_tip: Tip,
    sources: HashSet<ConnectionKey>,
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
            for key in sources {
                tracing::trace!(%key, new_tip = ?next_tip, "sending new tip ready");
                let () = new_tip_ready_tx
                    .unbounded_send((next_tip, Some(key), None))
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
    key: ConnectionKey,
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
            %key,
            "sending new tip ready, originating from peer"
        );

        let () = new_tip_ready_tx
            .unbounded_send((block_tip, Some(key), None))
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

pub(in crate::node::net_task) fn handle_block(
    ctxt: &NetTaskContext,
    descendant_tips: &mut DescendantTips,
    new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
    key: ConnectionKey,
    req: peer_message::GetBlockRequest,
    block: &Block,
) -> Result<(), Error> {
    let block_hash = req.block_hash;
    let descendant_tip = req.descendant_tip.unwrap();
    let ancestor = req.ancestor;
    let peer_state_id = req.peer_state_id.unwrap();
    if block.header.hash() != block_hash {
        // Invalid response
        tracing::warn!(
            %key,
            ?req,
            ?block,
            "Invalid response from peer; unexpected block hash"
        );
        return disconnect_invalid_responder(ctxt, key);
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
                .insert(key);
        } else {
            let message = PeerConnectionMessage::BodiesAvailable(peer_state_id);
            let _: bool = ctxt.net.push_internal_message(message, key);
        }
    }
    notify_new_tips_after_block(
        ctxt,
        &rotxn,
        descendant_tips,
        new_tip_ready_tx,
        key,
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

pub(in crate::node::net_task) fn handle_headers(
    ctxt: &NetTaskContext,
    key: ConnectionKey,
    req: peer_message::GetHeadersRequest,
    headers: Vec<Header>,
) -> Result<(), Error> {
    let end = req.end;
    let height = req.height.unwrap();
    let peer_state_id = req.peer_state_id.unwrap();
    // check that the end header is as requested
    let Some(end_header) = headers.last() else {
        tracing::warn!(%key, ?req, "Invalid response from peer; missing end header");
        return disconnect_invalid_responder(ctxt, key);
    };
    let end_header_hash = end_header.hash();
    if end_header_hash != end {
        tracing::warn!(%key, ?req, ?end_header,"Invalid response from peer; unexpected end header");
        return disconnect_invalid_responder(ctxt, key);
    }
    // Must be at least one header due to previous check
    let start_hash = headers.first().unwrap().prev_side_hash;
    // check that the first header is after a start block
    if let Some(start_hash) = start_hash
        && !req.start.contains(&start_hash)
    {
        tracing::warn!(%key, ?req, %start_hash, "Invalid response from peer; invalid start hash");
        return disconnect_invalid_responder(ctxt, key);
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
            tracing::warn!(%key, ?req, ?start_hash, "Invalid response from peer; invalid end height");
            return disconnect_invalid_responder(ctxt, key);
        }
    }
    // check that headers are sequential based on prev_side_hash,
    // and no header builds on an invalidated block.
    {
        let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
        let mut prev_side_hash = start_hash;
        for header in &headers {
            if header.prev_side_hash != prev_side_hash {
                tracing::warn!(%key, ?req, ?headers,"Invalid response from peer; non-sequential headers");
                return disconnect_invalid_responder(ctxt, key);
            }
            if ctxt.archive.invalidated_block(&rotxn, &header.hash())? {
                tracing::warn!(%key, ?req, ?headers,"Invalid response from peer; invalidated block header");
                return disconnect_invalid_responder(ctxt, key);
            }
            prev_side_hash = Some(header.hash());
        }
    }
    let () = store_headers(ctxt, &headers)?;
    // Notify peer connection that headers are available
    let message = PeerConnectionMessage::Headers(peer_state_id);
    let _: bool = ctxt.net.push_internal_message(message, key);
    Ok(())
}
