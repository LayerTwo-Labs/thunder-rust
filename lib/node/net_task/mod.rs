//! Task to manage peers and their responses

use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};

use error_fatality::{Nested as _, Split};
use futures::{
    StreamExt,
    channel::{
        mpsc::{self, UnboundedReceiver, UnboundedSender},
        oneshot,
    },
    stream,
};
use rand::{RngExt as _, SeedableRng, rngs::ChaCha20Rng};
use sneed::{EnvError, RwTxnError};
use tokio::{
    task::JoinHandle,
    time::{MissedTickBehavior, interval},
};
use tokio_stream::{StreamNotifyClose, wrappers::IntervalStream};

use crate::{
    archive::{self, Archive},
    mempool::{self, MemPool},
    net::{
        self, DialKnownPeersHandle, Net, PeerConnectionInfo, PeerInfoRx,
        error::peer::Recoverable as _,
    },
    node::{
        FatalErrorTx,
        error::net_task::Error,
        reorg::{disconnect_tip, reorg_to_tip},
        supervise,
    },
    state::State,
    types::{
        AuthorizedTransaction, BlockHash, Tip,
        net::{PeerAddress, ResolvedPeerAddress},
        proto::mainchain::Event as MainchainBlockEvent,
    },
    util::{ErrorChain, join_set},
};

mod peer_response;
#[cfg(test)]
mod test;

/// Reconnect delays for one peer address, so that a connection that keeps
/// failing is retried less and less often instead of every 10s forever.
#[derive(Debug, Default)]
struct ReconnectBackoff {
    /// Reconnects in a row that did not stay up for [`Self::STABLE`]
    failures: u32,
    /// When the last reconnect was scheduled to happen
    last_scheduled_dial_at: Option<Instant>,
}

impl ReconnectBackoff {
    const BASE: Duration = Duration::from_secs(10);
    const MAX: Duration = Duration::from_secs(10 * 60);
    /// A connection that stayed up at least this long resets the backoff
    const STABLE: Duration = Duration::from_secs(5 * 60);

    /// Delay before the next reconnect: [`Self::BASE`], doubled for each
    /// failure in a row, capped at [`Self::MAX`], plus up to 25% jitter so
    /// that two peers do not keep retrying in step.
    fn next_delay<R>(&mut self, now: Instant, mut rng: R) -> Duration
    where
        R: rand::CryptoRng,
    {
        if self
            .last_scheduled_dial_at
            .is_none_or(|last_scheduled_dial_at| {
                now.saturating_duration_since(last_scheduled_dial_at)
                    >= Self::STABLE
            })
        {
            self.failures = 0;
        }
        let factor = 1u32.checked_shl(self.failures).unwrap_or(u32::MAX);
        let delay = Self::BASE.saturating_mul(factor).min(Self::MAX);
        let jitter = rng.random_range(0f64..=0.25);
        let delay = delay.mul_f64(1.0 + jitter);
        self.failures = self.failures.saturating_add(1);
        self.last_scheduled_dial_at = Some(now + delay);
        delay
    }
}

#[derive(Clone)]
struct NetTaskContext {
    env: sneed::Env<heed::WithoutTls>,
    archive: Archive,
    mempool: MemPool,
    net: Net,
    state: State,
}

/// Message indicating a tip that is ready to reorg to, with the address of the
/// peer connection that caused the request, if it originated from a peer.
/// If the request originates from this node, then the socket address is
/// None.
/// An optional oneshot sender can be used receive the result of attempting
/// to reorg to the new tip, on the corresponding oneshot receiver.
type NewTipReadyMessage =
    (Tip, Option<SocketAddr>, Option<oneshot::Sender<bool>>);

/// Attempt to switch to a descendant tip once a body has been stored, if all
/// other ancestor bodies are available. Each descendant tip maps to the peers
/// that sent that tip.
type DescendantTips = HashMap<BlockHash, HashMap<Tip, HashSet<SocketAddr>>>;

#[derive(Debug)]
enum MailboxItem {
    AcceptConnection(
        Result<
            Option<SocketAddr>,
            <net::error::AcceptConnection as Split>::Fatal,
        >,
    ),
    MainchainBlockEvent(MainchainBlockEvent),
    // Apply new tip from peer or self.
    // An optional oneshot sender can be used receive the result of
    // attempting to reorg to the new tip, on the corresponding oneshot
    // receiver.
    NewTipReady(Tip, Option<SocketAddr>, Option<oneshot::Sender<bool>>),
    PeerInfo(Option<(SocketAddr, Option<PeerConnectionInfo>)>),
    // Signal to reconnect to a peer
    ReconnectPeer(ResolvedPeerAddress),
    /// Periodically refill outbound peer slots from verified and untried pools
    RefillOutboundPeers,
    /// A startup dial to a known peer finished
    StartupDialFinished {
        peer_addr: PeerAddress,
        remaining: usize,
        res: Result<
            Result<(), net::error::DialKnownPeer>,
            tokio::task::JoinError,
        >,
    },
}

struct NetTask {
    ctxt: NetTaskContext,
    dial_known_peers_handle: DialKnownPeersHandle,
    mainchain_task_event_rx: UnboundedReceiver<MainchainBlockEvent>,
    /// Receive a tip that is ready to reorg to, with the address of the peer
    /// connection that caused the request, if it originated from a peer.
    /// If the request originates from this node, then the socket address is
    /// None.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_rx: UnboundedReceiver<NewTipReadyMessage>,
    /// Push a tip that is ready to reorg to, with the address of the peer
    /// connection that caused the request, if it originated from a peer.
    /// If the request originates from this node, then the socket address is
    /// None.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_tx: UnboundedSender<NewTipReadyMessage>,
    peer_info_rx: PeerInfoRx,
    rng: ChaCha20Rng,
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
                &ctxt.net.batch_verification_ctxt,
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

    fn accept_connections(
        env: sneed::Env<heed::WithoutTls>,
        net: Net,
    ) -> impl futures::Stream<Item = MailboxItem> {
        // Handshakes run concurrently: a peer that abandons one must not
        // keep the others waiting until it times out.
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
                    Ok((net, incoming)) => {
                        net.accept_incoming(env, incoming).await
                    }
                    Err(err) => Err(err),
                }
                .into_nested()
            }
        })
        .buffer_unordered(net::MAX_CONCURRENT_HANDSHAKES)
        .filter_map(async |item| match item {
            Ok(Ok(maybe_socket_addr)) => Some(Ok(maybe_socket_addr)),
            Ok(Err(non_fatal_err)) => {
                // type the error explicitly
                let non_fatal_err:
                    <net::error::AcceptConnection as Split>::Jfyi =
                    non_fatal_err;
                tracing::error!(
                    "Failed to accept connection: {:#}",
                    ErrorChain::new(&non_fatal_err)
                );
                None
            }
            Err(fatal_err) => Some(Err(fatal_err)),
        })
        .map(MailboxItem::AcceptConnection)
    }

    fn handle_new_tip_ready(
        ctxt: &NetTaskContext,
        new_tip: Tip,
        addr: Option<SocketAddr>,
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
                &ctxt.net.batch_verification_ctxt,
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
                    ?addr,
                    err = format!("{:#}", ErrorChain::new(&err)),
                    "rejecting invalid tip from peer"
                );
                if let Some(addr) = addr {
                    let () = ctxt.net.remove_active_peer(addr);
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

    pub(in crate::node::net_task) fn refill_outbound_peers<R>(
        ctxt: &NetTaskContext,
        pending_reconnects: &HashSet<SocketAddr>,
        reserved_outbound_slots: usize,
        rng: &mut R,
    ) -> Result<(), <net::Error as Split>::Fatal>
    where
        R: rand::CryptoRng,
    {
        match ctxt
            .net
            .fill_outbound_slots(
                &ctxt.env,
                pending_reconnects,
                reserved_outbound_slots,
                Instant::now(),
                rng,
            )
            .into_nested()?
        {
            Ok(_dialed) => {}
            Err(non_fatal_err) => {
                let non_fatal_err: <net::Error as Split>::Jfyi = non_fatal_err;
                tracing::debug!(
                    "non-fatal error filling outbound slots: {:#}",
                    ErrorChain::new(&non_fatal_err),
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_peer_connection_error(
        ctxt: &NetTaskContext,
        reconnect_peer_spawner: &join_set::Spawner<ResolvedPeerAddress>,
        reconnect_backoff: &mut HashMap<PeerAddress, ReconnectBackoff>,
        pending_reconnects: &mut HashSet<SocketAddr>,
        reserved_outbound_slots: usize,
        rng: &mut ChaCha20Rng,
        addr: SocketAddr,
        err: net::PeerConnectionError,
        resolved_peer_addr: ResolvedPeerAddress,
    ) -> Result<(), Error> {
        const RECONNECT_DELAY: Duration = Duration::from_secs(10);
        let err_msg = format!("{:#}", ErrorChain::new(&err));
        tracing::error!(
            %addr,
            err = err_msg,
            "Peer connection error",
        );
        let conn_info =
            ctxt.net
                .try_with_active_peer_connection(addr, |conn_handle| {
                    (
                        conn_handle.eligible_for_reconnect(),
                        conn_handle.is_outbound(),
                        conn_handle.is_peer_exchange(),
                    )
                });
        let () = ctxt.net.remove_active_peer(addr);
        let Some((eligible_for_reconnect, outbound, is_peer_exchange)) =
            conn_info
        else {
            return Ok(());
        };
        // Leave reconnecting to the dialer. An inbound peer's source
        // address may be a NAT mapping rather than a listening endpoint.
        if !outbound {
            tracing::debug!(
                %addr,
                "inbound peer disconnected, not reconnecting"
            );
            return Ok(());
        }
        let may_reconnect = err.may_reconnect();
        if is_peer_exchange && !may_reconnect {
            let () = ctxt.net.forget_discovered_peer(&ctxt.env, addr)?;
        }
        if eligible_for_reconnect && may_reconnect {
            if is_peer_exchange {
                let _: bool = pending_reconnects.insert(addr);
            }
            let delay = reconnect_backoff
                .entry(resolved_peer_addr.as_peer_address().to_owned())
                .or_default()
                .next_delay(Instant::now(), rng);
            tracing::info!(
                %addr,
                ?delay,
                "reconnecting to peer after delay"
            );
            let _abort_handle = reconnect_peer_spawner.spawn(async move {
                tokio::time::sleep(delay).await;
                resolved_peer_addr
            });
        } else if let (_, Some(resolved_peer_addr)) =
            resolved_peer_addr.pop_first_ip_addr()
        {
            let _abort_handle = reconnect_peer_spawner.spawn(async move {
                tokio::time::sleep(RECONNECT_DELAY).await;
                resolved_peer_addr
            });
        } else if reserved_outbound_slots == 0 {
            let () = Self::refill_outbound_peers(
                ctxt,
                pending_reconnects,
                reserved_outbound_slots,
                rng,
            )?;
        }
        Ok(())
    }

    fn handle_new_transaction(
        ctxt: &NetTaskContext,
        addr: SocketAddr,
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
                    %addr,
                    "ignoring transaction that conflicts with the mempool"
                );
                return Ok(());
            }
            Err(err) => return Err(err.into()),
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        // broadcast
        let () = ctxt.net.push_tx(HashSet::from_iter([addr]), &new_tx);
        Ok(())
    }

    fn handle_reconnect_peer(
        ctxt: &NetTaskContext,
        resolved_peer_address: ResolvedPeerAddress,
        reserved_outbound_slots: usize,
    ) -> Result<(), <net::Error as Split>::Fatal> {
        let peer_address = resolved_peer_address.as_peer_address().to_owned();
        match ctxt
            .net
            .reconnect_peer(
                ctxt.env.clone(),
                resolved_peer_address,
                reserved_outbound_slots,
            )
            .into_nested()?
        {
            Ok(_dialed) => {}
            Err(non_fatal_err) => {
                let non_fatal_err: <net::Error as Split>::Jfyi = non_fatal_err;
                tracing::error!(
                    %peer_address,
                    "Failed to connect to peer: {:#}",
                    ErrorChain::new(&non_fatal_err),
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_peer_connection_info(
        ctxt: &NetTaskContext,
        descendant_tips: &mut DescendantTips,
        new_tip_ready_tx: &UnboundedSender<NewTipReadyMessage>,
        reconnect_peer_spawner: &join_set::Spawner<ResolvedPeerAddress>,
        reconnect_backoff: &mut HashMap<PeerAddress, ReconnectBackoff>,
        pending_reconnects: &mut HashSet<SocketAddr>,
        reserved_outbound_slots: usize,
        rng: &mut ChaCha20Rng,
        peer: (SocketAddr, PeerConnectionInfo),
    ) -> Result<(), Error> {
        let (addr, peer_info) = peer;
        tracing::trace!(%addr, ?peer_info, "mailbox item: received PeerInfo");
        match peer_info {
            PeerConnectionInfo::Error {
                err,
                resolved_peer_addr,
            } => Self::handle_peer_connection_error(
                ctxt,
                reconnect_peer_spawner,
                reconnect_backoff,
                pending_reconnects,
                reserved_outbound_slots,
                rng,
                addr,
                err,
                resolved_peer_addr,
            )?,
            PeerConnectionInfo::FirstHeartbeat => {
                let () =
                    ctxt.net.handle_first_heartbeat(&ctxt.env, addr, rng)?;
            }
            PeerConnectionInfo::NewTipReady(new_tip) => {
                tracing::debug!(
                    ?new_tip,
                    %addr,
                    "mailbox item: received NewTipReady from peer, sending on channel"
                );
                new_tip_ready_tx
                    .unbounded_send((new_tip, Some(addr), None))
                    .map_err(|err| {
                        Error::SendNewTipReady(err.into_send_error())
                    })?;
            }
            PeerConnectionInfo::NewTransaction(new_tx) => {
                let () = Self::handle_new_transaction(ctxt, addr, new_tx)?;
            }
            PeerConnectionInfo::PeerAnnounced(announced_addr) => {
                let inserted = ctxt.net.add_untried_peers(
                    addr,
                    HashSet::from([announced_addr]),
                    Instant::now(),
                    rng,
                );
                if inserted > 0 {
                    let () = Self::refill_outbound_peers(
                        ctxt,
                        pending_reconnects,
                        reserved_outbound_slots,
                        rng,
                    )?;
                }
            }
            PeerConnectionInfo::Response(boxed) => {
                let (resp, req) = *boxed;
                tracing::trace!(
                    resp = format!("{resp:#?}"),
                    req = format!("{req:#?}"),
                    "mail box: received PeerConnectionInfo::Response"
                );
                let () = peer_response::handle(
                    ctxt,
                    descendant_tips,
                    new_tip_ready_tx,
                    pending_reconnects,
                    reserved_outbound_slots,
                    addr,
                    resp,
                    req,
                    rng,
                )?;
            }
        }
        Ok(())
    }

    async fn run(mut self) -> Result<(), Error> {
        const PEER_EXCHANGE_REFILL_INTERVAL: Duration = Duration::from_secs(10);
        tracing::debug!("starting net task");
        let mut pending_reconnects = HashSet::new();
        // Reserve outbound capacity for known-peer startup dials in progress.
        let mut reserved_outbound_slots =
            self.dial_known_peers_handle.num_pending_dials();
        if reserved_outbound_slots == 0 {
            let () = tokio::task::block_in_place(|| {
                Self::refill_outbound_peers(
                    &self.ctxt,
                    &pending_reconnects,
                    reserved_outbound_slots,
                    &mut self.rng,
                )
            })?;
        }
        let accept_connections = Self::accept_connections(
            self.ctxt.env.clone(),
            self.ctxt.net.clone(),
        );
        let dial_known_peers_stream = stream::unfold(
            self.dial_known_peers_handle,
            |mut handle| async move {
                let (peer_addr, res) = handle.join_next().await?;
                let remaining = handle.num_pending_dials();
                Some((
                    MailboxItem::StartupDialFinished {
                        peer_addr,
                        remaining,
                        res,
                    },
                    handle,
                ))
            },
        );
        let mainchain_task_event_stream = self
            .mainchain_task_event_rx
            .map(MailboxItem::MainchainBlockEvent);
        let new_tip_ready_stream =
            self.new_tip_ready_rx.map(|(block_hash, addr, resp_tx)| {
                MailboxItem::NewTipReady(block_hash, addr, resp_tx)
            });
        let peer_info_stream = StreamNotifyClose::new(self.peer_info_rx)
            .map(MailboxItem::PeerInfo);
        let (reconnect_peer_spawner, reconnect_peer_rx) = join_set::new();
        let reconnect_peer_stream = reconnect_peer_rx
            .map(|addr| MailboxItem::ReconnectPeer(addr.unwrap()));
        let refill_stream = {
            let mut ticker = interval(PEER_EXCHANGE_REFILL_INTERVAL);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            IntervalStream::new(ticker)
                .skip(1)
                .map(|_| MailboxItem::RefillOutboundPeers)
        };
        let mut mailbox_stream = stream::select_all([
            accept_connections.boxed(),
            dial_known_peers_stream.boxed(),
            mainchain_task_event_stream.boxed(),
            new_tip_ready_stream.boxed(),
            peer_info_stream.boxed(),
            reconnect_peer_stream.boxed(),
            refill_stream.boxed(),
        ]);
        let mut descendant_tips = DescendantTips::new();
        // Backoff state for peers that this node dialed
        let mut reconnect_backoff =
            HashMap::<PeerAddress, ReconnectBackoff>::new();
        while let Some(mailbox_item) = mailbox_stream.next().await {
            tracing::trace!(?mailbox_item, "received new mailbox item");
            match mailbox_item {
                MailboxItem::AcceptConnection(res) => match res {
                    // We received a connection new incoming network connection, but no peer
                    // was added
                    Ok(None) => {
                        continue;
                    }
                    Ok(Some(addr)) => {
                        tracing::trace!(%addr, "accepted new incoming connection");
                    }
                    Err(fatal_err) => {
                        // explicitly type error
                        let fatal_err: <net::error::AcceptConnection as Split>::Fatal =
                            fatal_err;
                        tracing::error!(
                            "failed to accept connection: {:#}",
                            ErrorChain::new(&fatal_err)
                        );
                    }
                },
                MailboxItem::MainchainBlockEvent(event) => {
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_mainchain_block_event(&self.ctxt, event)
                    })?;
                }
                MailboxItem::NewTipReady(new_tip, addr, resp_tx) => {
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_new_tip_ready(
                            &self.ctxt, new_tip, addr, resp_tx,
                        )
                    })?;
                }
                MailboxItem::PeerInfo(None) => {
                    return Err(Error::PeerInfoRxClosed);
                }
                MailboxItem::PeerInfo(Some((addr, None))) => {
                    // peer connection is closed, remove it
                    tracing::warn!(%addr, "Connection to peer closed");
                    let () = self.ctxt.net.remove_active_peer(addr);
                }
                MailboxItem::PeerInfo(Some((addr, Some(peer_info)))) => {
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_peer_connection_info(
                            &self.ctxt,
                            &mut descendant_tips,
                            &self.new_tip_ready_tx,
                            &reconnect_peer_spawner,
                            &mut reconnect_backoff,
                            &mut pending_reconnects,
                            reserved_outbound_slots,
                            &mut self.rng,
                            (addr, peer_info),
                        )
                    })?;
                }
                MailboxItem::ReconnectPeer(resolved_peer_address) => {
                    if let ResolvedPeerAddress::Static(addr) =
                        &resolved_peer_address
                    {
                        let _: bool = pending_reconnects.remove(addr);
                    }
                    let () = tokio::task::block_in_place(|| {
                        Self::handle_reconnect_peer(
                            &self.ctxt,
                            resolved_peer_address,
                            reserved_outbound_slots,
                        )
                    })?;
                }
                MailboxItem::RefillOutboundPeers => {
                    if reserved_outbound_slots == 0 {
                        let () = tokio::task::block_in_place(|| {
                            Self::refill_outbound_peers(
                                &self.ctxt,
                                &pending_reconnects,
                                reserved_outbound_slots,
                                &mut self.rng,
                            )
                        })?;
                    }
                }
                MailboxItem::StartupDialFinished {
                    peer_addr,
                    remaining,
                    res,
                } => {
                    match res {
                        Ok(Ok(())) | Ok(Err(_)) => {}
                        Err(source) => {
                            return Err(Error::StartupDialTask {
                                peer_addr,
                                source,
                            });
                        }
                    }
                    reserved_outbound_slots = remaining;
                    if reserved_outbound_slots == 0 {
                        let () = tokio::task::block_in_place(|| {
                            Self::refill_outbound_peers(
                                &self.ctxt,
                                &pending_reconnects,
                                reserved_outbound_slots,
                                &mut self.rng,
                            )
                        })?;
                    }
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
    /// Push a tip that is ready to reorg to, with the address of the peer
    /// connection that caused the request, if it originated from a peer.
    /// If the request originates from this node, then the socket address is
    /// None.
    /// An optional oneshot sender can be used receive the result of attempting
    /// to reorg to the new tip, on the corresponding oneshot receiver.
    new_tip_ready_tx: UnboundedSender<NewTipReadyMessage>,
}

impl NetTaskHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn new<R>(
        runtime: &tokio::runtime::Runtime,
        env: sneed::Env<heed::WithoutTls>,
        archive: Archive,
        dial_known_peers_handle: DialKnownPeersHandle,
        mainchain_task_event_rx: UnboundedReceiver<MainchainBlockEvent>,
        mempool: MemPool,
        net: Net,
        peer_info_rx: PeerInfoRx,
        mut rng: R,
        state: State,
        fatal_error_tx: FatalErrorTx,
    ) -> Self
    where
        R: rand::CryptoRng,
    {
        let ctxt = NetTaskContext {
            env,
            archive,
            mempool,
            net,
            state,
        };
        let (new_tip_ready_tx, new_tip_ready_rx) = mpsc::unbounded();
        let task = NetTask {
            ctxt,
            dial_known_peers_handle,
            mainchain_task_event_rx,
            new_tip_ready_tx: new_tip_ready_tx.clone(),
            new_tip_ready_rx,
            peer_info_rx,
            rng: ChaCha20Rng::from_rng(&mut rng),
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
