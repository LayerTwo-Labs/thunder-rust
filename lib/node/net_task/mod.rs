//! Task to manage peers and their responses

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use error_fatality::Nested as _;
use futures::{
    StreamExt,
    channel::{
        mpsc::{self, UnboundedReceiver, UnboundedSender},
        oneshot,
    },
    stream,
};
use sneed::{EnvError, RwTxnError};
use thunder_types::authorization::BatchVerificationContext;
use tokio::task::JoinHandle;

use crate::{
    archive::{self, Archive},
    mempool::{self, MemPool},
    net::{self, ConnectionKey, Net},
    node::{
        FatalErrorTx,
        error::net_task::Error,
        mainchain_task::MainchainTaskHandle,
        reorg::{disconnect_tip, reorg_to_tip},
        supervise,
    },
    state::State,
    types::{
        AuthorizedTransaction, BlockHash, Tip,
        proto::mainchain::Event as MainchainBlockEvent,
    },
    util::ErrorChain,
};

mod peer_response;
#[cfg(test)]
mod test;

#[derive(Clone)]
struct NetTaskContext {
    archive: Archive,
    batch_verification_ctxt: BatchVerificationContext,
    env: sneed::Env<heed::WithoutTls>,
    mempool: MemPool,
    net: Net,
    state: State,
}

/// Message indicating a tip that is ready to reorg to, with the peer connection
/// key that caused the request, if it originated from a peer.
/// If the request originates from this node, then the key is `None`.
/// An optional oneshot sender can be used to receive the result of attempting
/// to reorg to the new tip, on the corresponding oneshot receiver.
type NewTipReadyMessage =
    (Tip, Option<ConnectionKey>, Option<oneshot::Sender<bool>>);

/// Attempt to switch to a descendant tip once a body has been stored, if all
/// other ancestor bodies are available. Each descendant tip maps to the peers
/// that sent that tip.
type DescendantTips = HashMap<BlockHash, HashMap<Tip, HashSet<ConnectionKey>>>;

#[derive(Debug)]
enum MailboxItem {
    MainchainBlockEvent(MainchainBlockEvent),
    NetEvent(Result<net::Event, Error>),
    // Apply new tip from peer or self.
    // An optional oneshot sender can be used receive the result of
    // attempting to reorg to the new tip, on the corresponding oneshot
    // receiver.
    NewTipReady(Tip, Option<ConnectionKey>, Option<oneshot::Sender<bool>>),
}

struct NetTask {
    ctxt: NetTaskContext,
    mainchain_task: MainchainTaskHandle,
    mainchain_task_event_rx: UnboundedReceiver<MainchainBlockEvent>,
    net_driver: net::Driver,
    /// Receive a tip that is ready to reorg to, with the connection key of
    /// the peer connection that caused the request, if it originated from a
    /// peer. If the request originates from this node, then the connection key
    /// is `None`.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_rx: UnboundedReceiver<NewTipReadyMessage>,
    /// Push a tip that is ready to reorg to, with the connection key of the
    /// peer connection that caused the request, if it originated from a peer.
    /// If the request originates from this node, then the connection key is
    /// `None`.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_tx: UnboundedSender<NewTipReadyMessage>,
}

impl NetTask {
    fn handle_mainchain_block_event(
        ctxt: &NetTaskContext,
        _event: MainchainBlockEvent,
    ) -> Result<(), Error> {
        let mut rwtxn = ctxt.env.write_txn().map_err(EnvError::from)?;
        while let Some(state_tip) = ctxt.state.try_get_tip(&rwtxn)?
            && !ctxt
                .archive
                .side_tips()
                .sidechain_tips()
                .contains_key(&rwtxn, &state_tip)
                .map_err(archive::Error::from)?
        {
            let () = disconnect_tip(
                &mut rwtxn,
                &ctxt.archive,
                &ctxt.mempool,
                &ctxt.state,
            )?;
        }
        let best_side_tip = ctxt
            .archive
            .side_tips()
            .best_side_tip(&rwtxn)
            .map_err(archive::Error::from)?;
        rwtxn.commit()?;
        if let Some(best_side_tip) = best_side_tip {
            let best_side_tip = Tip {
                block_hash: best_side_tip.block_hash,
                main_block_hash: best_side_tip.info.main_block_hash,
            };
            match reorg_to_tip(
                &ctxt.env,
                &ctxt.archive,
                &ctxt.batch_verification_ctxt,
                &ctxt.mempool,
                &ctxt.state,
                best_side_tip,
            )
            .into_nested()?
            {
                Ok(completed_reorg) => {
                    let _: bool = completed_reorg;
                }
                Err(err) => tracing::warn!(
                    ?best_side_tip,
                    err = format!("{:#}", ErrorChain::new(&err)),
                    "rejecting invalid best side tip"
                ),
            }
        }
        Ok(())
    }

    fn handle_new_tip_ready(
        ctxt: &NetTaskContext,
        new_tip: Tip,
        key: Option<ConnectionKey>,
        resp_tx: Option<oneshot::Sender<bool>>,
    ) -> Result<(), Error> {
        let reorg_result = (|| {
            {
                let rotxn = ctxt
                    .env
                    .read_txn()
                    .map_err(|err| Error::DbEnv(err.into()))?;
                if !ctxt
                    .archive
                    .side_tips()
                    .sidechain_tips()
                    .contains_key(&rotxn, &new_tip.block_hash)
                    .map_err(archive::Error::from)?
                {
                    return Ok(false);
                }
                {
                    let Some(side_tips_tip) = ctxt
                        .archive
                        .side_tips()
                        .get_mainchain_tip(&rotxn)
                        .map_err(archive::Error::from)?
                        .try_block_hash()
                    else {
                        return Ok(false);
                    };
                    if !ctxt.archive.is_main_descendant(
                        &rotxn,
                        new_tip.main_block_hash.get(),
                        side_tips_tip.get(),
                    )? {
                        return Ok(false);
                    }
                }
            }
            reorg_to_tip(
                &ctxt.env,
                &ctxt.archive,
                &ctxt.batch_verification_ctxt,
                &ctxt.mempool,
                &ctxt.state,
                new_tip,
            )
        })()
        .into_nested()?;
        let reorg_applied = match reorg_result {
            Ok(applied) => applied,
            // an invalid block must not kill the net task; drop the
            // peer and keep running
            Err(err) => {
                tracing::warn!(
                    ?new_tip,
                    ?key,
                    err = format!("{:#}", ErrorChain::new(&err)),
                    "rejecting invalid tip from peer"
                );
                if let Some(key) = key {
                    let () = ctxt.net.disconnect_invalid_peer(key);
                }
                false
            }
        };
        if let Some(resp_tx) = resp_tx {
            let () = resp_tx
                .send(reorg_applied)
                .map_err(|_| Error::SendReorgResultOneshot)?;
        }
        Ok(())
    }

    fn handle_new_transaction(
        ctxt: &NetTaskContext,
        key: ConnectionKey,
        mut new_tx: AuthorizedTransaction,
    ) -> Result<(), Error> {
        let mut rwtxn = ctxt.env.write_txn().map_err(EnvError::from)?;
        let () = ctxt
            .state
            .regenerate_proof(&rwtxn, &mut new_tx.transaction)?;
        match ctxt.mempool.put(&mut rwtxn, &new_tx) {
            Ok(()) => (),
            // Peers relay to all their peers, so the same
            // transaction routinely arrives more than once,
            // and a conflicting one can arrive from another
            // peer. Not relaying it stops it circulating.
            Err(mempool::Error::UtxoDoubleSpent) => {
                tracing::debug!(
                    txid = %new_tx.transaction.txid(),
                    %key,
                    "ignoring transaction that conflicts with the mempool"
                );
                return Ok(());
            }
            Err(err) => return Err(err.into()),
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        // broadcast
        let () = ctxt
            .net
            .push_tx(HashSet::from_iter([key.socket_addr()]), &new_tx);
        Ok(())
    }

    fn handle_net_event(
        ctxt: &NetTaskContext,
        descendant_tips: &mut DescendantTips,
        new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
        event: net::Event,
    ) -> Result<(), Error> {
        tracing::trace!(?event, "mailbox item: received net event");
        match event {
            net::Event::BlockResponse { block, key, req } => {
                let () = peer_response::handle_block(
                    ctxt,
                    descendant_tips,
                    new_tip_ready_tx,
                    key,
                    req,
                    &block,
                )?;
            }
            net::Event::HeadersResponse { headers, key, req } => {
                let () =
                    peer_response::handle_headers(ctxt, key, req, headers)?;
            }
            net::Event::NewTipReady { key, tip } => {
                tracing::debug!(
                    ?tip,
                    %key,
                    "mailbox item: received NewTipReady from peer, sending on channel"
                );
                new_tip_ready_tx
                    .unbounded_send((tip, Some(key), None))
                    .map_err(|err| {
                        Error::SendNewTipReady(err.into_send_error())
                    })?;
            }
            net::Event::NewTransaction { key, tx } => {
                let () = Self::handle_new_transaction(ctxt, key, *tx)?;
            }
        }
        Ok(())
    }

    async fn run(self) -> Result<(), Error> {
        let () = self
            .mainchain_task
            .wait_until_initial_mainchain_sync_complete()
            .await
            .map_err(|_| Error::MainchainNotSynced)?;
        tracing::debug!("starting net task");
        let mainchain_task_event_stream = self
            .mainchain_task_event_rx
            .map(MailboxItem::MainchainBlockEvent);
        let net_event_stream = self
            .net_driver
            .into_stream()
            .map(|event| event.map_err(Error::from))
            .map(MailboxItem::NetEvent);
        let new_tip_ready_stream =
            self.new_tip_ready_rx.map(|(tip, key, resp_tx)| {
                MailboxItem::NewTipReady(tip, key, resp_tx)
            });
        let mut mailbox_stream = stream::select_all([
            mainchain_task_event_stream.boxed(),
            net_event_stream.boxed(),
            new_tip_ready_stream.boxed(),
        ]);
        let mut descendant_tips = DescendantTips::new();
        while let Some(mailbox_item) = mailbox_stream.next().await {
            tracing::trace!(?mailbox_item, "received new mailbox item");
            match mailbox_item {
                MailboxItem::MainchainBlockEvent(event) => {
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_mainchain_block_event(&self.ctxt, event)
                    })?;
                }
                MailboxItem::NetEvent(res) => {
                    let event = res?;
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_net_event(
                            &self.ctxt,
                            &mut descendant_tips,
                            &self.new_tip_ready_tx,
                            event,
                        )
                    })?;
                }
                MailboxItem::NewTipReady(new_tip, key, resp_tx) => {
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_new_tip_ready(
                            &self.ctxt, new_tip, key, resp_tx,
                        )
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Handle to the net task.
/// Task is aborted on drop.
#[derive(Clone)]
pub(in crate::node) struct NetTaskHandle {
    task: Arc<JoinHandle<()>>,
    /// Push a tip that is ready to reorg to, with the connection key of the
    /// peer connection that caused the request, if it originated from a peer.
    /// If the request originates from this node, then the connection key is
    /// `None`.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_tx: UnboundedSender<NewTipReadyMessage>,
}

impl NetTaskHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runtime: &tokio::runtime::Runtime,
        env: sneed::Env<heed::WithoutTls>,
        archive: Archive,
        batch_verification_ctxt: BatchVerificationContext,
        mainchain_task: MainchainTaskHandle,
        mainchain_task_event_rx: UnboundedReceiver<MainchainBlockEvent>,
        mempool: MemPool,
        net: Net,
        net_driver: net::Driver,
        state: State,
        fatal_error_tx: FatalErrorTx,
    ) -> Self {
        let ctxt = NetTaskContext {
            archive,
            batch_verification_ctxt,
            env,
            mempool,
            net,
            state,
        };
        let (new_tip_ready_tx, new_tip_ready_rx) = mpsc::unbounded();
        let task = NetTask {
            ctxt,
            mainchain_task,
            mainchain_task_event_rx,
            net_driver,
            new_tip_ready_tx: new_tip_ready_tx.clone(),
            new_tip_ready_rx,
        };
        let task = runtime.spawn(supervise("Net", task.run(), fatal_error_tx));
        NetTaskHandle {
            task: Arc::new(task),
            new_tip_ready_tx,
        }
    }

    /// Push a tip that is ready to reorg to, and await successful application.
    /// A result of Ok(true) indicates that the tip was applied and reorged
    /// to successfully.
    /// A result of Ok(false) indicates that the tip was not reorged to.
    pub async fn new_tip_ready_confirm(
        &self,
        new_tip: Tip,
    ) -> Result<bool, Error> {
        tracing::debug!(?new_tip, "sending new tip ready confirm");

        let (oneshot_tx, oneshot_rx) = oneshot::channel();
        let () = self
            .new_tip_ready_tx
            .unbounded_send((new_tip, None, Some(oneshot_tx)))
            .map_err(|err| Error::SendNewTipReady(err.into_send_error()))?;
        oneshot_rx.await.map_err(Error::ReceiveReorgResultOneshot)
    }
}

impl Drop for NetTaskHandle {
    // If only one reference exists (ie. within self), abort the net task.
    fn drop(&mut self) {
        // use `Arc::get_mut` since `Arc::into_inner` requires ownership of the
        // Arc, and cloning would increase the reference count
        if let Some(task) = Arc::get_mut(&mut self.task) {
            tracing::debug!("dropping net task handle, aborting task");
            task.abort()
        }
    }
}
