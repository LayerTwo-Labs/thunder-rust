//! Network driver loop combining incoming handshakes, outbound dialing, and
//! peer connection lifecycle events into a stream of domain-level peer events.

use std::{collections::HashSet, net::SocketAddr};

use error_fatality::{Nested as _, Split};
use futures::{
    Stream, StreamExt as _,
    channel::mpsc,
    stream::{self, BoxStream},
};
use rand::rngs::ChaCha20Rng;
use sneed::Env;
use tokio_stream::StreamNotifyClose;

use crate::{
    net::{
        CanonicalPeerAddress, CanonicalSocketAddr, ConnectionKey,
        MAX_CONCURRENT_HANDSHAKES, Net, PeerRequest, PeerResponse,
        RemovedInvalidPeer,
        dialer::{ConnectResultTx, Dialer, DialerEvent},
        error, peer,
        peer_exchange::VerifiedReachablePeers,
        peer_message,
    },
    types::{
        AuthorizedTransaction, Block, Header, Tip, net::ResolvedPeerAddress,
    },
    util::ErrorChain,
};

/// Domain-level peer events forwarded from [`crate::net`] to the node.
#[derive(Debug)]
pub(crate) enum Event {
    BlockResponse {
        block: Box<Block>,
        key: ConnectionKey,
        req: peer_message::GetBlockRequest,
    },
    HeadersResponse {
        headers: Vec<Header>,
        key: ConnectionKey,
        req: peer_message::GetHeadersRequest,
    },
    NewTipReady {
        key: ConnectionKey,
        tip: Tip,
    },
    NewTransaction {
        key: ConnectionKey,
        tx: Box<AuthorizedTransaction>,
    },
}

/// Internal commands sent from [`Net`] methods to [`Driver`].
#[derive(Debug)]
pub(in crate::net) enum DriverCommand {
    Connect {
        peer_addr: CanonicalPeerAddress,
        resolved_addr: ResolvedPeerAddress,
        result_tx: ConnectResultTx,
    },
    /// Disconnect requested through the public API.
    Disconnect {
        key: ConnectionKey,
        known_aliases: HashSet<CanonicalPeerAddress>,
        was_discovered: bool,
        was_outbound: bool,
    },
    Forget(CanonicalPeerAddress),
    Invalidate(RemovedInvalidPeer),
}

#[derive(Debug)]
enum DriverItem {
    AcceptConnection(
        Result<Option<SocketAddr>, <error::AcceptConnection as Split>::Fatal>,
    ),
    Command(DriverCommand),
    Dialer(DialerEvent),
    PeerInfo(Option<(ConnectionKey, Option<peer::Info>)>),
}

fn accept_connections(
    env: Env<heed::WithoutTls>,
    net: Net,
) -> BoxStream<'static, DriverItem> {
    // Handshakes run concurrently: a peer that abandons one must not keep the
    // others waiting until it times out.
    stream::unfold(Some(net), |net| async move {
        let net = net?;
        match net.next_incoming().await {
            Ok(incoming) => Some((Ok((net.clone(), incoming)), Some(net))),
            // The endpoint is gone: report it once, then end.
            Err(err) => Some((Err(err), None)),
        }
    })
    .map(move |next| {
        let env = env.clone();
        async move {
            match next {
                Ok((net, incoming)) => net.accept_incoming(env, incoming).await,
                Err(err) => Err(err),
            }
            .into_nested()
        }
    })
    .buffer_unordered(MAX_CONCURRENT_HANDSHAKES)
    .filter_map(async |item| match item {
        Ok(Ok(maybe_socket_addr)) => Some(Ok(maybe_socket_addr)),
        Ok(Err(non_fatal_err)) => {
            let non_fatal_err: <error::AcceptConnection as Split>::Jfyi =
                non_fatal_err;
            tracing::error!(
                "Failed to accept connection: {:#}",
                ErrorChain::new(&non_fatal_err)
            );
            None
        }
        Err(fatal_err) => Some(Err(fatal_err)),
    })
    .map(DriverItem::AcceptConnection)
    .boxed()
}

struct DriverState {
    dialer: Dialer,
    net: Net,
    started: bool,
}

impl DriverState {
    fn reject_invalid_response(
        &mut self,
        key: ConnectionKey,
        request: &PeerRequest,
        response: &PeerResponse,
    ) -> Result<Option<Event>, error::FatalError> {
        tracing::warn!(%key, ?request, ?response, "Invalid response from peer");
        if let Some(RemovedInvalidPeer {
            key,
            known_aliases,
            was_outbound,
        }) = self.net.remove_invalid_peer(key)
        {
            let () = self.dialer.on_invalid_peer(
                key,
                known_aliases,
                was_outbound,
            )?;
        }
        Ok(None)
    }

    fn handle_peer_response(
        &mut self,
        key: ConnectionKey,
        request: PeerRequest,
        response: PeerResponse,
    ) -> Result<Option<Event>, error::FatalError> {
        match (request, response) {
            (PeerRequest::GetPeers(_), PeerResponse::Peers(peers)) => {
                let () = self.dialer.on_peers_discovered(
                    key.addr,
                    peers.into_iter().map(CanonicalSocketAddr::new).collect(),
                )?;
                Ok(None)
            }
            (
                PeerRequest::GetBlock(
                    req @ peer_message::GetBlockRequest {
                        descendant_tip: Some(_),
                        peer_state_id: Some(_),
                        ..
                    },
                ),
                PeerResponse::Block(block),
            ) => Ok(Some(Event::BlockResponse { block, key, req })),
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
            ) if req_block_hash == resp_block_hash => Ok(None),
            (
                PeerRequest::GetHeaders(
                    req @ peer_message::GetHeadersRequest {
                        height: Some(_),
                        peer_state_id: Some(_),
                        ..
                    },
                ),
                PeerResponse::Headers(headers),
            ) => Ok(Some(Event::HeadersResponse { headers, key, req })),
            (
                PeerRequest::GetHeaders(peer_message::GetHeadersRequest {
                    start: _,
                    end,
                    height: _,
                    peer_state_id: _,
                }),
                PeerResponse::NoHeader { block_hash },
            ) if end == block_hash => Ok(None),
            (
                PeerRequest::PushTransaction(_),
                PeerResponse::TransactionAccepted(_)
                | PeerResponse::TransactionRejected(_),
            ) => Ok(None),
            (
                request @ (PeerRequest::AnnounceListening
                | PeerRequest::AnnouncePeer(_)
                | PeerRequest::GetBlock(_)
                | PeerRequest::GetHeaders(_)
                | PeerRequest::GetPeers(_)
                | PeerRequest::PushTransaction(_)),
                response @ (PeerResponse::Block(_)
                | PeerResponse::Headers(_)
                | PeerResponse::NoBlock { .. }
                | PeerResponse::NoHeader { .. }
                | PeerResponse::Peers(_)
                | PeerResponse::TransactionAccepted(_)
                | PeerResponse::TransactionRejected(_)),
            ) => self.reject_invalid_response(key, &request, &response),
        }
    }

    fn handle_peer_info(
        &mut self,
        key: ConnectionKey,
        peer_info: peer::Info,
    ) -> Result<Option<Event>, error::FatalError> {
        tracing::trace!(%key, ?peer_info, "driver item: received peer info");
        match peer_info {
            peer::Info::Connected => {
                let () = self.dialer.on_peer_connected(key);
                Ok(None)
            }
            peer::Info::Error {
                err,
                resolved_peer_addr,
            } => {
                let () =
                    self.dialer.on_peer_error(key, err, resolved_peer_addr)?;
                Ok(None)
            }
            peer::Info::InitialHeartbeatAccepted => {
                let () = self.dialer.on_initial_heartbeat_accepted(key)?;
                Ok(None)
            }
            peer::Info::PeerListening => {
                let () = self.dialer.on_peer_listening(key);
                Ok(None)
            }
            peer::Info::NewTipReady(tip) => {
                if !self.net.has_active_connection(key) {
                    return Ok(None);
                }
                Ok(Some(Event::NewTipReady { key, tip }))
            }
            peer::Info::NewTransaction(tx) => {
                if !self.net.has_active_connection(key) {
                    return Ok(None);
                }
                Ok(Some(Event::NewTransaction {
                    key,
                    tx: Box::new(tx),
                }))
            }
            peer::Info::PeerAddressAnnounced(announced_addr) => {
                if !self.net.has_active_connection(key) {
                    return Ok(None);
                }
                let () = self.dialer.on_peers_discovered(
                    key.addr,
                    HashSet::from([announced_addr]),
                )?;
                Ok(None)
            }
            peer::Info::Response(boxed) => {
                if !self.net.has_active_connection(key) {
                    return Ok(None);
                }
                let (response, request) = *boxed;
                self.handle_peer_response(key, request, response)
            }
        }
    }

    fn handle_item(
        &mut self,
        item: DriverItem,
    ) -> Result<Option<Event>, error::FatalError> {
        match item {
            DriverItem::AcceptConnection(res) => {
                match res {
                    Ok(None) => {}
                    Ok(Some(addr)) => {
                        tracing::trace!(
                            %addr,
                            "accepted new incoming connection"
                        );
                    }
                    Err(fatal_err) => {
                        return Err(error::FatalError::AcceptConnection(
                            fatal_err,
                        ));
                    }
                }
                Ok(None)
            }
            DriverItem::Command(cmd) => {
                match cmd {
                    DriverCommand::Connect {
                        peer_addr,
                        resolved_addr,
                        result_tx,
                    } => {
                        let () = self.dialer.on_connect_requested(
                            peer_addr,
                            resolved_addr,
                            result_tx,
                        )?;
                    }
                    DriverCommand::Disconnect {
                        key,
                        known_aliases,
                        was_discovered,
                        was_outbound,
                    } => {
                        let () = self.dialer.on_manual_disconnect(
                            key,
                            known_aliases,
                            was_discovered,
                            was_outbound,
                        )?;
                    }
                    DriverCommand::Forget(peer_addr) => {
                        let () = self.dialer.on_peer_forgotten(peer_addr);
                    }
                    DriverCommand::Invalidate(RemovedInvalidPeer {
                        key,
                        known_aliases,
                        was_outbound,
                    }) => {
                        let () = self.dialer.on_invalid_peer(
                            key,
                            known_aliases,
                            was_outbound,
                        )?;
                    }
                }
                Ok(None)
            }
            DriverItem::Dialer(event) => {
                let () = self.dialer.handle_event(event)?;
                Ok(None)
            }
            DriverItem::PeerInfo(None) => {
                Err(error::FatalError::PeerInfoRxClosed)
            }
            DriverItem::PeerInfo(Some((key, None))) => {
                tracing::warn!(%key, "Connection to peer closed");
                let () = self.dialer.on_connection_closed(key)?;
                Ok(None)
            }
            DriverItem::PeerInfo(Some((key, Some(peer_info)))) => {
                self.handle_peer_info(key, peer_info)
            }
        }
    }
}

/// Drives incoming handshakes, outbound dialing, and peer-exchange state for a
/// [`Net`] instance. Must be polled via [`Self::into_stream`] to make progress.
#[must_use]
pub(crate) struct Driver {
    driver_cmd_rx: mpsc::UnboundedReceiver<DriverCommand>,
    env: Env<heed::WithoutTls>,
    net: Net,
    peer_info_rx: mpsc::UnboundedReceiver<(ConnectionKey, Option<peer::Info>)>,
    rng: ChaCha20Rng,
    verified_reachable_peers: VerifiedReachablePeers,
}

impl Driver {
    pub(in crate::net) fn new(
        net: Net,
        env: Env<heed::WithoutTls>,
        verified_reachable_peers: VerifiedReachablePeers,
        peer_info_rx: mpsc::UnboundedReceiver<(
            ConnectionKey,
            Option<peer::Info>,
        )>,
        driver_cmd_rx: mpsc::UnboundedReceiver<DriverCommand>,
        rng: ChaCha20Rng,
    ) -> Self {
        Self {
            driver_cmd_rx,
            env,
            net,
            peer_info_rx,
            rng,
            verified_reachable_peers,
        }
    }

    pub(crate) fn into_stream(
        self,
    ) -> impl Stream<Item = Result<Event, error::FatalError>> {
        let Self {
            driver_cmd_rx,
            env,
            net,
            peer_info_rx,
            rng,
            verified_reachable_peers,
        } = self;
        let (dialer, dialer_stream) = Dialer::new(
            net.clone(),
            env.clone(),
            verified_reachable_peers,
            rng,
        );
        let accept_stream = accept_connections(env.clone(), net.clone());
        let peer_info_stream =
            StreamNotifyClose::new(peer_info_rx).map(DriverItem::PeerInfo);
        let cmd_stream = driver_cmd_rx.map(DriverItem::Command);
        let internal_stream = stream::select_all([
            accept_stream,
            dialer_stream.map(DriverItem::Dialer).boxed(),
            peer_info_stream.boxed(),
            cmd_stream.boxed(),
        ]);
        let state = DriverState {
            dialer,
            net,
            started: false,
        };
        stream::try_unfold(
            (state, internal_stream),
            |(mut state, mut internal_stream)| async move {
                if !state.started {
                    state.started = true;
                    let () =
                        tokio::task::block_in_place(|| state.dialer.start())?;
                }
                while let Some(item) = internal_stream.next().await {
                    if let Some(event) =
                        tokio::task::block_in_place(|| state.handle_item(item))?
                    {
                        return Ok(Some((event, (state, internal_stream))));
                    }
                    // Return control to the outer stream before handling
                    // another internal item.
                    tokio::task::yield_now().await;
                }
                Ok(None)
            },
        )
    }
}
