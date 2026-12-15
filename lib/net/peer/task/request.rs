//! Requests received on a peer connection.

use std::{
    collections::HashSet,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{self, AtomicBool},
    },
    time::Instant,
};

use fallible_iterator::FallibleIterator;
use futures::channel::mpsc;
use quinn::SendStream;
use sneed::EnvError;

use crate::{
    archive,
    net::{
        peer::{
            AtomicStatus, Connection, ConnectionContext, ConnectionStatus,
            Info, MIN_PEER_EXCHANGE_VERSION, PeerState, Request,
            error::{Error, blocking_task},
            mailbox::{self, ForwardResponseItem, ForwardResponseResult},
            message::{
                self, AnnounceListeningRequest, GetPeersRequest,
                RequestMessage, ResponseMessage,
            },
            task::{
                ConnectionTask, DirectionalTaskState, TaskState,
                check_peer_version,
            },
        },
        peer_exchange::select_peers,
    },
    types::{AuthorizedTransaction, Block, BlockHash, Header},
    util::join_set,
};

impl ConnectionTask {
    async fn handle_get_block(
        ctxt: &ConnectionContext,
        response_tx: SendStream,
        block_hash: BlockHash,
    ) -> Result<(), Error> {
        let (header, body) = {
            let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
            let header = ctxt.archive.try_get_header(&rotxn, block_hash)?;
            let body = ctxt.archive.try_get_body(&rotxn, block_hash)?;
            (header, body)
        };
        let resp = match (header, body) {
            (Some(header), Some(body)) => {
                ResponseMessage::Block(Box::new(Block { header, body }))
            }
            (_, _) => ResponseMessage::NoBlock { block_hash },
        };
        let () = Connection::send_response(ctxt.magic_bytes, response_tx, resp)
            .await?;
        Ok(())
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
        let _abort_handle: Option<tokio::task::AbortHandle> =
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

    async fn handle_get_peers<R>(
        ctxt: &ConnectionContext,
        requester: SocketAddr,
        rng: &mut R,
        response_tx: SendStream,
    ) -> Result<(), Error>
    where
        R: rand::CryptoRng,
    {
        let peers = match ctxt.active_peers.upgrade() {
            Some(active_peers) => {
                let active_peers_read = active_peers.read();
                select_peers(&active_peers_read, ctxt.network, requester, rng)
            }
            None => Vec::new(),
        };
        let () = Connection::send_response(
            ctxt.magic_bytes,
            response_tx,
            ResponseMessage::Peers(peers),
        )
        .await?;
        Ok(())
    }

    fn handle_heartbeat(
        ctxt: &Arc<ConnectionContext>,
        heartbeat_verified: &Arc<AtomicBool>,
        info_tx: &mpsc::UnboundedSender<Info>,
        mailbox_sender: &mailbox::Sender,
        status: &Arc<AtomicStatus>,
        task_state: &mut TaskState,
        new_peer_state: PeerState,
    ) -> Result<(), Error> {
        let () = check_peer_version(new_peer_state.version)?;
        let is_first_heartbeat = task_state.peer_state.is_none();
        let state_changed = {
            let rotxn = ctxt.env.read_txn().map_err(EnvError::from)?;
            task_state.handle_peer_state(
                &rotxn,
                &ctxt.archive,
                new_peer_state,
            )?
        };
        if !state_changed {
            return Ok(());
        }
        let is_outbound = match task_state.directional_state {
            DirectionalTaskState::Inbound { .. } => false,
            DirectionalTaskState::Outbound => true,
        };
        let ctxt = Arc::clone(ctxt);
        let heartbeat_verified = Arc::clone(heartbeat_verified);
        let info_tx = info_tx.clone();
        let request_queue = mailbox_sender.request_tx.clone();
        let status = Arc::clone(status);
        mailbox_sender
            .blocking_task_queue_tx
            .unbounded_send(Box::new(move || {
                let () = Self::handle_peer_state(
                    &ctxt,
                    &info_tx,
                    &request_queue,
                    &new_peer_state,
                )?;
                if new_peer_state.version >= MIN_PEER_EXCHANGE_VERSION {
                    let _prev: ConnectionStatus = status.upgrade(
                        ConnectionStatus::ConnectedPeerExchange,
                        atomic::Ordering::AcqRel,
                    );
                    if is_outbound {
                        let _: bool = request_queue
                            .send_request(AnnounceListeningRequest.into())?;
                        let _: bool = request_queue
                            .send_request(GetPeersRequest.into())?;
                    }
                }
                if is_first_heartbeat {
                    heartbeat_verified.store(true, atomic::Ordering::Release);
                    info_tx
                        .unbounded_send(Info::FirstHeartbeat)
                        .map_err(|_| blocking_task::TaskError::SendInfo)?;
                }
                Ok(())
            }))
            .map_err(|_| Error::SendBlockingTask)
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
                let () = Connection::send_response(
                    ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionRejected(txid),
                )
                .await?;
                Err(Error::from(err))
            }
            Ok(_fee) => {
                let () = Connection::send_response(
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

    #[allow(clippy::too_many_arguments)]
    pub(in crate::net::peer::task) async fn handle_peer_request<R>(
        ctxt: &Arc<ConnectionContext>,
        heartbeat_verified: &Arc<AtomicBool>,
        info_tx: &mpsc::UnboundedSender<Info>,
        mailbox_sender: &mailbox::Sender,
        peer_addr: SocketAddr,
        rng: &mut R,
        status: &Arc<AtomicStatus>,
        task_state: &mut TaskState,
        response_tx: SendStream,
        request_msg: RequestMessage,
    ) -> Result<(), Error>
    where
        R: rand::CryptoRng,
    {
        match request_msg {
            RequestMessage::Heartbeat(heartbeat) => Self::handle_heartbeat(
                ctxt,
                heartbeat_verified,
                info_tx,
                mailbox_sender,
                status,
                task_state,
                heartbeat.0,
            ),
            RequestMessage::Request(Request::AnnounceListening(_)) => {
                let _prev: ConnectionStatus = status.upgrade(
                    ConnectionStatus::ConnectedListening,
                    atomic::Ordering::AcqRel,
                );
                match task_state.directional_state {
                    DirectionalTaskState::Inbound { .. } => {}
                    DirectionalTaskState::Outbound => {
                        let _: bool = mailbox_sender
                            .request_tx
                            .send_request(AnnounceListeningRequest.into())?;
                        let _: bool = mailbox_sender
                            .request_tx
                            .send_request(GetPeersRequest.into())?;
                    }
                }
                Ok(())
            }
            RequestMessage::Request(Request::AnnouncePeer(addr)) => {
                let _prev: ConnectionStatus = status.upgrade(
                    ConnectionStatus::ConnectedPeerExchange,
                    atomic::Ordering::AcqRel,
                );
                match task_state.directional_state {
                    DirectionalTaskState::Inbound { .. } => {}
                    DirectionalTaskState::Outbound => {
                        let _: bool = mailbox_sender
                            .request_tx
                            .send_request(AnnounceListeningRequest.into())?;
                        let _: bool = mailbox_sender
                            .request_tx
                            .send_request(GetPeersRequest.into())?;
                    }
                }
                if task_state
                    .incoming_announcement_limiter
                    .try_allow(addr, Instant::now())
                {
                    info_tx
                        .unbounded_send(Info::PeerAnnounced(addr))
                        .map_err(|_| Error::SendInfo)?;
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
            )) => Self::handle_get_block(ctxt, response_tx, block_hash).await,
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
            RequestMessage::Request(Request::GetPeers(_)) => {
                let _prev: ConnectionStatus = status.upgrade(
                    ConnectionStatus::ConnectedPeerExchange,
                    atomic::Ordering::AcqRel,
                );
                match &mut task_state.directional_state {
                    DirectionalTaskState::Inbound {
                        can_serve_get_peers: can_serve @ true,
                    } => {
                        *can_serve = false;
                        Self::handle_get_peers(
                            ctxt,
                            peer_addr,
                            rng,
                            response_tx,
                        )
                        .await
                    }
                    DirectionalTaskState::Inbound {
                        can_serve_get_peers: false,
                    }
                    | DirectionalTaskState::Outbound => {
                        // Dropping response_tx closes the stream so the
                        // requester sees EOF.
                        tracing::debug!("ignoring unexpected GetPeers request");
                        Ok(())
                    }
                }
            }
            RequestMessage::Request(Request::PushTransaction(
                message::PushTransactionRequest { transaction },
            )) => {
                Self::handle_push_tx(ctxt, info_tx, response_tx, transaction)
                    .await
            }
        }
    }
}
