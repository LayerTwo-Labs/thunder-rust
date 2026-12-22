//! Peer connection task

use std::{collections::VecDeque, sync::Arc};

use bitcoin::hashes::Hash as _;
use futures::{
    StreamExt as _,
    channel::{mpsc, oneshot},
};
use hashlink::LinkedHashMap;
use quinn::SendStream;
use rand::rngs::ChaCha20Rng;
use sneed::{EnvError, RoTxn};

use crate::{
    archive,
    net::{
        CanonicalSocketAddr,
        peer::{
            AtomicConnectionStage, Connection, ConnectionContext, Info,
            MIN_PEER_VERSION, PeerState, PeerStateId, TipInfo,
            error::{self, Error},
            mailbox::{
                self, ForwardResponseItem, InternalMessage, MailboxItem,
            },
            message::{self, Heartbeat},
        },
        peer_exchange::AnnouncementRateLimiter,
    },
    types::{NonZeroBitcoinBlockHash, Tip, VERSION, Version},
};

mod peer_state;
mod request;

/// Maximum number of peer states retained per connection.
/// Peer states are retained so that follow-up internal messages can be
/// associated with the peer state that prompted them. A peer chooses the
/// contents of its own heartbeats, so it can produce an unlimited number of
/// distinct peer states; the cache must therefore be bounded.
const MAX_PEER_STATES: usize = 256;

/// Maximum number of announcements buffered before initial heartbeat
/// acceptance, matching the announcement limiter's rolling-window capacity.
const MAX_PENDING_ANNOUNCEMENTS: usize = 16;

/// Maximum number of heartbeats with a peer mainchain tip outside our
/// mainchain tip's ancestry while our own mainchain tip stays unchanged,
/// before disconnecting the peer without reconnecting.
const MAX_UNKNOWN_MAINCHAIN_TIP_HEARTBEATS: usize = 16;

type PeerStateChanged = bool;

#[derive(Debug)]
enum InboundGetPeersState {
    NotRequested,
    PendingInitialHeartbeat(SendStream),
    Served,
}

/// Direction-specific connection task state.
#[derive(Debug)]
enum DirectionalTaskState {
    /// Inbound connection: may serve at most one `GetPeers` request once the
    /// peer's initial heartbeat has been accepted.
    Inbound {
        get_peers: InboundGetPeersState,
        pending_announce_listening: bool,
    },
    /// Outbound connection.
    Outbound,
}

/// Mutable per-connection state owned by [`ConnectionTask::run`].
#[derive(Debug)]
struct TaskState {
    /// Direction-specific connection state
    directional_state: DirectionalTaskState,
    incoming_announcement_limiter: AnnouncementRateLimiter,
    /// Local mainchain tip last observed on this connection
    local_mainchain_tip: bitcoin::BlockHash,
    /// Current peer state
    peer_state: Option<PeerStateId>,
    /// Known peer states, bounded to [`MAX_PEER_STATES`]
    peer_states: LinkedHashMap<PeerStateId, PeerState>,
    /// Peer announcements received before the initial heartbeat was accepted,
    /// bounded by `incoming_announcement_limiter`.
    pending_announcements: VecDeque<CanonicalSocketAddr>,
    /// Heartbeats received with a peer mainchain tip outside
    /// `local_mainchain_tip`'s ancestry while `local_mainchain_tip` stayed
    /// unchanged (not necessarily consecutive)
    unknown_mainchain_tip_heartbeats: usize,
}

impl Default for TaskState {
    fn default() -> Self {
        Self {
            directional_state: DirectionalTaskState::Outbound,
            incoming_announcement_limiter: AnnouncementRateLimiter::default(),
            local_mainchain_tip: bitcoin::BlockHash::all_zeros(),
            peer_state: None,
            peer_states: LinkedHashMap::new(),
            pending_announcements: VecDeque::new(),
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
    fn record_peer_state(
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
            let () = self.update_local_tip(local_main_tip);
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

pub(in crate::net::peer::task) struct TaskRunner {
    pub ctxt: Arc<ConnectionContext>,
    pub info_tx: mpsc::UnboundedSender<Info>,
    pub initial_heartbeat_accepted_tx: Option<oneshot::Sender<Version>>,
    /// Sender for the task's mailbox
    pub mailbox_tx: mailbox::Sender,
    pub peer_addr: CanonicalSocketAddr,
    pub rng: ChaCha20Rng,
    /// Atomic connection lifecycle and peer-exchange capability stage
    pub stage: Arc<AtomicConnectionStage>,
    pub state: TaskState,
}

impl TaskRunner {
    fn handle_internal_message(
        &self,
        msg: InternalMessage,
    ) -> Result<(), Error> {
        match msg {
            InternalMessage::ForwardRequest(request) => match request {
                message::Request::AnnouncePeer(addr) => {
                    if self.stage.load().supports_peer_exchange() {
                        let _: bool = self.mailbox_tx.request_tx.send_request(
                            message::Request::AnnouncePeer(addr),
                        )?;
                    }
                }
                request @ (message::Request::AnnounceListening
                | message::Request::GetBlock(_)
                | message::Request::GetHeaders(_)
                | message::Request::GetPeers(_)
                | message::Request::PushTransaction(_)) => {
                    let _: bool =
                        self.mailbox_tx.request_tx.send_request(request)?;
                }
            },
            InternalMessage::Headers(peer_state_id)
            | InternalMessage::BodiesAvailable(peer_state_id) => {
                let Some(peer_state) =
                    self.state.peer_states.get(&peer_state_id).copied()
                else {
                    // The peer state may have been evicted from the bounded
                    // cache, so dropping the message is preferable to killing
                    // the connection
                    let err = Error::MissingPeerState(peer_state_id);
                    tracing::warn!("{err}");
                    return Ok(());
                };
                let ctxt = Arc::clone(&self.ctxt);
                let info_tx = self.info_tx.clone();
                let request_queue = self.mailbox_tx.request_tx.clone();
                let () = self
                    .mailbox_tx
                    .blocking_task_queue_tx
                    .unbounded_send(Box::new(move || {
                        Self::process_peer_state(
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

    fn send_heartbeat(&self) -> Result<(), Error> {
        let tip_info = 'tip_info: {
            let rotxn = self.ctxt.env.read_txn().map_err(EnvError::from)?;
            let Some(tip) = self.ctxt.state.try_get_tip(&rotxn)? else {
                break 'tip_info None;
            };
            let tip_height = self
                .ctxt
                .state
                .try_get_height(&rotxn)?
                .expect("Height for tip should be known");
            let bmm_verification =
                self.ctxt.archive.get_best_main_verification(&rotxn, tip)?;
            let total_work = self
                .ctxt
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
        let () = self.mailbox_tx.request_tx.send_heartbeat(heartbeat_msg)?;
        Ok(())
    }
}

pub(in crate::net::peer) struct ConnectionTask {
    pub connection: Connection,
    pub ctxt: ConnectionContext,
    pub info_tx: mpsc::UnboundedSender<Info>,
    /// Receiver for the task's mailbox
    pub mailbox_rx: mailbox::Receiver,
    /// Sender for the task's mailbox
    pub mailbox_tx: mailbox::Sender,
    pub rng: ChaCha20Rng,
    /// Atomic connection lifecycle and peer-exchange capability stage
    pub stage: Arc<AtomicConnectionStage>,
}

impl ConnectionTask {
    pub async fn run(self) -> Result<(), Error> {
        let Self {
            connection,
            ctxt,
            info_tx,
            mailbox_rx,
            mailbox_tx,
            rng,
            stage,
        } = self;
        let peer_addr = connection.addr();
        let directional_state = match connection.inner.side() {
            quinn::Side::Server => DirectionalTaskState::Inbound {
                get_peers: InboundGetPeersState::NotRequested,
                pending_announce_listening: false,
            },
            quinn::Side::Client => DirectionalTaskState::Outbound,
        };
        let (initial_heartbeat_accepted_tx, initial_heartbeat_accepted_rx) =
            oneshot::channel();
        let mut runner = TaskRunner {
            ctxt: Arc::new(ctxt),
            info_tx,
            initial_heartbeat_accepted_tx: Some(initial_heartbeat_accepted_tx),
            mailbox_tx,
            peer_addr,
            rng,
            stage,
            state: TaskState {
                directional_state,
                ..TaskState::default()
            },
        };
        let mut mailbox_stream = mailbox_rx.into_stream(
            connection,
            Arc::clone(&runner.stage),
            initial_heartbeat_accepted_rx,
        );
        while let Some(mailbox_item) = mailbox_stream.next().await {
            match mailbox_item {
                MailboxItem::Error(err) => return Err(err.into()),
                MailboxItem::ForwardResponse(ForwardResponseItem {
                    serialized_response,
                    response_tx,
                }) => {
                    let magic_bytes = runner.ctxt.magic_bytes;
                    let _abort_handle: Option<tokio::task::AbortHandle> =
                        runner.mailbox_tx.send_response_spawner.spawn(
                            async move {
                                Connection::send_serialized_response(
                                    magic_bytes,
                                    response_tx,
                                    &serialized_response,
                                )
                                .await
                            },
                        );
                }
                MailboxItem::Heartbeat => {
                    let () = runner.send_heartbeat()?;
                }
                MailboxItem::InitialHeartbeatAccepted(version) => {
                    let () =
                        runner.handle_initial_heartbeat_accepted(version)?;
                }
                MailboxItem::InternalMessage(msg) => {
                    let () = runner.handle_internal_message(msg)?;
                }
                MailboxItem::PeerRequest((request, response_tx)) => {
                    let () = runner
                        .handle_peer_request(response_tx, request)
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
                            resolved_peer_addr: runner
                                .ctxt
                                .resolved_address
                                .clone(),
                        },
                    };
                    if runner.info_tx.unbounded_send(info).is_err() {
                        tracing::error!("Failed to send response info")
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        archive::Archive,
        net::peer::{
            PeerState, PeerStateId,
            task::{MAX_PEER_STATES, PeerStateChanged, TaskState},
        },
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
                let _changed: PeerStateChanged =
                    task_state.record_peer_state(&rotxn, &archive, state)?;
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
