//! Requests received on a peer connection.

use std::{collections::HashSet, net::SocketAddr, sync::Arc, time::Instant};

use fallible_iterator::FallibleIterator;
use quinn::SendStream;
use sneed::EnvError;

use crate::{
    archive,
    net::{
        CanonicalSocketAddr,
        peer::{
            AtomicConnectionStage, Connection, ConnectionStage, Info,
            MIN_PEER_EXCHANGE_VERSION, PeerState, Request,
            error::{self, Error},
            mailbox::ForwardResponseItem,
            message::{self, GetPeersRequest, RequestMessage, ResponseMessage},
            request_queue,
            task::{
                DirectionalTaskState, InboundGetPeersState,
                MAX_PENDING_ANNOUNCEMENTS, TaskRunner, check_peer_version,
            },
        },
        peer_exchange::select_peers,
    },
    types::{AuthorizedTransaction, Block, BlockHash, Header, Version},
};

fn enable_peer_exchange(
    stage: &AtomicConnectionStage,
    is_outbound: bool,
    request_queue: &request_queue::Sender,
) -> Result<(), error::request_queue::SendRequest> {
    let prev = stage.upgrade(ConnectionStage::PeerExchangeEnabled);
    if !prev.supports_peer_exchange() && is_outbound {
        let _: bool = request_queue.send_request(Request::AnnounceListening)?;
        let _: bool = request_queue.send_request(GetPeersRequest.into())?;
    }
    Ok(())
}

impl TaskRunner {
    fn is_outbound(&self) -> bool {
        match self.state.directional_state {
            DirectionalTaskState::Inbound { .. } => false,
            DirectionalTaskState::Outbound => true,
        }
    }

    fn handle_announce_listening(&mut self) -> Result<(), Error> {
        let initial_heartbeat_accepted =
            self.stage.load().initial_heartbeat_accepted();
        match &mut self.state.directional_state {
            DirectionalTaskState::Inbound {
                pending_announce_listening,
                ..
            } => {
                if initial_heartbeat_accepted {
                    let prev: ConnectionStage =
                        self.stage.upgrade(ConnectionStage::PeerListening);
                    if !prev.peer_is_listening() {
                        let () = self
                            .info_tx
                            .unbounded_send(Info::PeerListening)
                            .map_err(|_| Error::SendInfo)?;
                    }
                } else {
                    *pending_announce_listening = true;
                }
            }
            DirectionalTaskState::Outbound => {
                tracing::debug!(
                    "ignoring AnnounceListening on outbound connection"
                );
            }
        }
        Ok(())
    }

    fn handle_announce_peer(&mut self, addr: SocketAddr) -> Result<(), Error> {
        let initial_heartbeat_accepted =
            self.stage.load().initial_heartbeat_accepted();
        if initial_heartbeat_accepted {
            match &mut self.state.directional_state {
                DirectionalTaskState::Inbound { .. } => {
                    let _prev: ConnectionStage = self
                        .stage
                        .upgrade(ConnectionStage::PeerExchangeEnabled);
                }
                DirectionalTaskState::Outbound => {}
            }
        }
        let addr = CanonicalSocketAddr::new(addr);
        if !self
            .state
            .incoming_announcement_limiter
            .try_allow(addr, Instant::now())
        {
            return Ok(());
        }
        if initial_heartbeat_accepted {
            self.info_tx
                .unbounded_send(Info::PeerAddressAnnounced(addr))
                .map_err(|_| Error::SendInfo)?;
        } else {
            if self.state.pending_announcements.len()
                >= MAX_PENDING_ANNOUNCEMENTS
            {
                let _dropped = self.state.pending_announcements.pop_front();
            }
            self.state.pending_announcements.push_back(addr);
        }
        Ok(())
    }

    async fn handle_get_block(
        &self,
        response_tx: SendStream,
        block_hash: BlockHash,
    ) -> Result<(), Error> {
        let (header, body) = {
            let rotxn = self.ctxt.env.read_txn().map_err(EnvError::from)?;
            let header =
                self.ctxt.archive.try_get_header(&rotxn, block_hash)?;
            let body = self.ctxt.archive.try_get_body(&rotxn, block_hash)?;
            (header, body)
        };
        let resp = match (header, body) {
            (Some(header), Some(body)) => {
                ResponseMessage::Block(Box::new(Block { header, body }))
            }
            (_, _) => ResponseMessage::NoBlock { block_hash },
        };
        let () =
            Connection::send_response(self.ctxt.magic_bytes, response_tx, resp)
                .await?;
        Ok(())
    }

    fn handle_get_headers(
        &self,
        response_tx: SendStream,
        start: HashSet<BlockHash>,
        end: BlockHash,
    ) {
        let env = self.ctxt.env.clone();
        let archive = self.ctxt.archive.clone();
        let _abort_handle: Option<tokio::task::AbortHandle> = self
            .mailbox_tx
            .forward_response_spawner
            .spawn_blocking(move || {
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

    fn queue_peers_response(&mut self, response_tx: SendStream) {
        let peers = match self.ctxt.active_peers.upgrade() {
            Some(active_peers) => {
                let active_peers_read = active_peers.read();
                select_peers(
                    &active_peers_read,
                    self.ctxt.network,
                    self.peer_addr,
                    &mut self.rng,
                )
            }
            None => Vec::new(),
        };
        let magic_bytes = self.ctxt.magic_bytes;
        let _abort_handle: Option<tokio::task::AbortHandle> =
            self.mailbox_tx.send_response_spawner.spawn(async move {
                Connection::send_response(
                    magic_bytes,
                    response_tx,
                    ResponseMessage::Peers(peers),
                )
                .await
            });
    }

    fn handle_get_peers_request(
        &mut self,
        response_tx: SendStream,
    ) -> Result<(), Error> {
        let initial_heartbeat_accepted =
            self.stage.load().initial_heartbeat_accepted();
        match &mut self.state.directional_state {
            DirectionalTaskState::Inbound { get_peers, .. } => {
                match get_peers {
                    InboundGetPeersState::NotRequested => {
                        if initial_heartbeat_accepted {
                            let _prev: ConnectionStage = self
                                .stage
                                .upgrade(ConnectionStage::PeerExchangeEnabled);
                            *get_peers = InboundGetPeersState::Served;
                            let () = self.queue_peers_response(response_tx);
                            Ok(())
                        } else {
                            *get_peers =
                                InboundGetPeersState::PendingInitialHeartbeat(
                                    response_tx,
                                );
                            Ok(())
                        }
                    }
                    InboundGetPeersState::PendingInitialHeartbeat(_)
                    | InboundGetPeersState::Served => {
                        // Dropping response_tx closes the stream so the
                        // requester sees EOF.
                        tracing::debug!("ignoring unexpected GetPeers request");
                        Ok(())
                    }
                }
            }
            DirectionalTaskState::Outbound => {
                // Dropping response_tx closes the stream so the
                // requester sees EOF.
                tracing::debug!("ignoring unexpected GetPeers request");
                Ok(())
            }
        }
    }

    fn handle_heartbeat(
        &mut self,
        new_peer_state: PeerState,
    ) -> Result<(), Error> {
        let () = check_peer_version(new_peer_state.version)?;
        let is_first_heartbeat = self.state.peer_state.is_none();
        let state_changed = {
            let rotxn = self.ctxt.env.read_txn().map_err(EnvError::from)?;
            self.state.record_peer_state(
                &rotxn,
                &self.ctxt.archive,
                new_peer_state,
            )?
        };
        if !state_changed {
            return Ok(());
        }
        let ctxt = Arc::clone(&self.ctxt);
        let initial_heartbeat_accepted_tx = if is_first_heartbeat {
            self.initial_heartbeat_accepted_tx.take()
        } else {
            None
        };
        let info_tx = self.info_tx.clone();
        let request_queue = self.mailbox_tx.request_tx.clone();
        self.mailbox_tx
            .blocking_task_queue_tx
            .unbounded_send(Box::new(move || {
                let () = Self::process_peer_state(
                    &ctxt,
                    &info_tx,
                    &request_queue,
                    &new_peer_state,
                )?;
                if let Some(tx) = initial_heartbeat_accepted_tx {
                    let _send_err: Result<(), Version> =
                        tx.send(new_peer_state.version);
                }
                Ok(())
            }))
            .map_err(|_| Error::SendBlockingTask)
    }

    pub(in crate::net::peer::task) fn handle_initial_heartbeat_accepted(
        &mut self,
        version: Version,
    ) -> Result<(), Error> {
        let _prev: ConnectionStage = self
            .stage
            .upgrade(ConnectionStage::InitialHeartbeatAccepted);
        let () = self
            .info_tx
            .unbounded_send(Info::InitialHeartbeatAccepted)
            .map_err(|_| Error::SendInfo)?;
        let supports_peer_exchange = version >= MIN_PEER_EXCHANGE_VERSION;
        if supports_peer_exchange {
            let () = enable_peer_exchange(
                &self.stage,
                self.is_outbound(),
                &self.mailbox_tx.request_tx,
            )?;
        }
        let pending_response_tx = match &mut self.state.directional_state {
            DirectionalTaskState::Inbound {
                get_peers,
                pending_announce_listening,
            } => {
                if *pending_announce_listening {
                    *pending_announce_listening = false;
                    let prev: ConnectionStage =
                        self.stage.upgrade(ConnectionStage::PeerListening);
                    if !prev.peer_is_listening() {
                        let () = self
                            .info_tx
                            .unbounded_send(Info::PeerListening)
                            .map_err(|_| Error::SendInfo)?;
                    }
                }
                match std::mem::replace(get_peers, InboundGetPeersState::Served)
                {
                    InboundGetPeersState::PendingInitialHeartbeat(
                        response_tx,
                    ) => Some(response_tx),
                    state @ (InboundGetPeersState::NotRequested
                    | InboundGetPeersState::Served) => {
                        *get_peers = state;
                        None
                    }
                }
            }
            DirectionalTaskState::Outbound => None,
        };
        if supports_peer_exchange {
            for addr in self.state.pending_announcements.drain(..) {
                let () = self
                    .info_tx
                    .unbounded_send(Info::PeerAddressAnnounced(addr))
                    .map_err(|_| Error::SendInfo)?;
            }
        } else {
            self.state.pending_announcements.clear();
        }
        if let Some(response_tx) = pending_response_tx {
            let () = self.queue_peers_response(response_tx);
        }
        Ok(())
    }

    async fn handle_push_tx(
        &self,
        response_tx: SendStream,
        tx: AuthorizedTransaction,
    ) -> Result<(), Error> {
        let txid = tx.transaction.txid();
        let validate_tx_result = {
            let rotxn = self.ctxt.env.read_txn().map_err(EnvError::from)?;
            let main_tip = self
                .ctxt
                .archive
                .side_tips()
                .get_mainchain_tip(&rotxn)
                .map_err(archive::Error::from)?;
            main_tip.tip_info.map(|tip_info| {
                self.ctxt.state.validate_transaction(
                    &rotxn,
                    &self.ctxt.batch_verification_ctxt,
                    tip_info.height,
                    &tx,
                )
            })
        };
        match validate_tx_result {
            None => {
                let () = Connection::send_response(
                    self.ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionRejected(txid),
                )
                .await?;
                Ok(())
            }
            Some(Err(err)) => {
                let () = Connection::send_response(
                    self.ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionRejected(txid),
                )
                .await?;
                Err(Error::from(err))
            }
            Some(Ok(_fee)) => {
                let () = Connection::send_response(
                    self.ctxt.magic_bytes,
                    response_tx,
                    ResponseMessage::TransactionAccepted(txid),
                )
                .await?;
                self.info_tx
                    .unbounded_send(Info::NewTransaction(tx))
                    .map_err(|_| Error::SendInfo)?;
                Ok(())
            }
        }
    }

    pub(in crate::net::peer::task) async fn handle_peer_request(
        &mut self,
        response_tx: SendStream,
        request_msg: RequestMessage,
    ) -> Result<(), Error> {
        match request_msg {
            RequestMessage::Heartbeat(heartbeat) => {
                self.handle_heartbeat(heartbeat.0)
            }
            RequestMessage::Request(Request::AnnounceListening) => {
                self.handle_announce_listening()
            }
            RequestMessage::Request(Request::AnnouncePeer(addr)) => {
                self.handle_announce_peer(addr)
            }
            RequestMessage::Request(Request::GetBlock(
                message::GetBlockRequest {
                    block_hash,
                    descendant_tip: _,
                    ancestor: _,
                    peer_state_id: _,
                },
            )) => self.handle_get_block(response_tx, block_hash).await,
            RequestMessage::Request(Request::GetHeaders(
                message::GetHeadersRequest {
                    start,
                    end,
                    height: _,
                    peer_state_id: _,
                },
            )) => {
                let () = self.handle_get_headers(response_tx, start, end);
                Ok(())
            }
            RequestMessage::Request(Request::GetPeers(_)) => {
                self.handle_get_peers_request(response_tx)
            }
            RequestMessage::Request(Request::PushTransaction(
                message::PushTransactionRequest { transaction },
            )) => self.handle_push_tx(response_tx, transaction).await,
        }
    }
}
