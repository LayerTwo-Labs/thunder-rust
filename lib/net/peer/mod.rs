use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{self, AtomicU8, AtomicU64},
    },
};

use bitcoin::Work;
use borsh::BorshSerialize;
use futures::channel::mpsc;
use quinn::{RecvStream, SendStream};
use rand::rngs::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use thunder_types::authorization::BatchVerificationContext;
use tokio::{spawn, task::JoinHandle, time::Duration};

use crate::{
    archive::Archive,
    net::{CanonicalPeerAddress, CanonicalSocketAddr},
    state::State,
    types::{
        AuthorizedTransaction, Hash, Network, Tip, Version, hash,
        net::{PeerConnectionStatus, ResolvedPeerAddress},
    },
    util::{ErrorChain, WeakRoLock},
};

mod channel_pool;
pub(in crate::net) mod error;
pub(in crate::net) mod mailbox;
pub mod message;
mod request_queue;
mod task;

pub use error::Error as ConnectionError;
pub use mailbox::InternalMessage;
use message::{Heartbeat, RequestMessage, RequestMessageRef};
pub use message::{Request, ResponseMessage};
use task::ConnectionTask;

#[derive(Debug, Error)]
pub enum BanReason {
    #[error(
        "BMM verification failed for block hash {} at {}",
        .0.block_hash,
        .0.main_block_hash
    )]
    BmmVerificationFailed(Tip),
    #[error(
        "Incorrect total work for block {} at {}: {total_work}",
        tip.block_hash,
        tip.main_block_hash
    )]
    IncorrectTotalWork { tip: Tip, total_work: Work },
}

fn borsh_serialize_work<W>(work: &Work, writer: &mut W) -> borsh::io::Result<()>
where
    W: borsh::io::Write,
{
    borsh::BorshSerialize::serialize(&work.to_le_bytes(), writer)
}

#[derive(BorshSerialize, Clone, Copy, Debug, Deserialize, Serialize)]
pub struct TipInfo {
    block_height: u32,
    tip: Tip,
    #[borsh(serialize_with = "borsh_serialize_work")]
    total_work: Work,
}

#[derive(BorshSerialize, Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PeerState {
    tip_info: Option<TipInfo>,
    version: Version,
}

/// Oldest peer version that follows the same consensus rules as this node.
/// 0.19.0 changed consensus (withdrawal bundle output order, and so
/// M6IDs), so chains from older peers do not validate.
pub const MIN_PEER_VERSION: Version = Version {
    major: 0,
    minor: 19,
    patch: 0,
};

/// Older peers close the connection on an unknown request discriminant.
pub(in crate::net) const MIN_PEER_EXCHANGE_VERSION: Version = Version {
    major: 0,
    minor: 19,
    patch: 5,
};

/// Unique identifier for a peer state
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct PeerStateId(Hash);

impl From<&PeerState> for PeerStateId {
    fn from(peer_state: &PeerState) -> Self {
        Self(hash(peer_state))
    }
}

impl std::fmt::Debug for PeerStateId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const_hex::encode(self.0).fmt(f)
    }
}

impl std::fmt::Display for PeerStateId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const_hex::encode(self.0).fmt(f)
    }
}

type ResponseResult =
    Result<ResponseMessage, error::connection::ReceiveResponse>;

pub struct PeerResponseItem {
    pub request: Request,
    pub response: ResponseResult,
}

/// Info to send to the net task / node
#[must_use]
#[derive(Debug)]
pub enum Info {
    /// QUIC transport connection established.
    Connected,
    Error {
        err: ConnectionError,
        resolved_peer_addr: ResolvedPeerAddress,
    },
    /// First heartbeat accepted by the peer state checks.
    InitialHeartbeatAccepted,
    /// New tip ready (body and header exist in archive, BMM verified)
    NewTipReady(Tip),
    NewTransaction(AuthorizedTransaction),
    PeerAddressAnnounced(CanonicalSocketAddr),
    /// Peer announced listening after its first heartbeat was accepted.
    PeerListening,
    Response(Box<(ResponseMessage, Request)>),
}

#[derive(Clone)]
pub struct Connection {
    pub(in crate::net) inner: quinn::Connection,
    pub magic_bytes: message::MagicBytes,
}

impl Connection {
    // 100KB limit for reading requests (tx size could be ~100KB)
    pub const READ_REQUEST_LIMIT: usize = 100 * 1024;

    pub const HEARTBEAT_SEND_INTERVAL: Duration = Duration::from_secs(1);

    pub const HEARTBEAT_TIMEOUT_INTERVAL: Duration = Duration::from_secs(5);

    pub const MIN_READ_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);

    pub(in crate::net) fn addr(&self) -> CanonicalSocketAddr {
        CanonicalSocketAddr::new(self.inner.remote_address())
    }

    /// Timeout for reading a full response from a peer, scaled to the maximum
    /// permitted response size.
    /// Bounds the wait for an unresponsive peer while leaving ample time for a
    /// large but steadily-progressing response.
    const fn response_read_timeout(
        read_response_limit: NonZeroUsize,
    ) -> Duration {
        // Minimum sustained throughput, in bytes per second, that a peer
        // streaming a response body is expected to achieve.
        // Used to scale the response read timeout to `read_response_limit`, so
        // a large (up to 10MB) block response is given proportionally more
        // time. Deliberately conservative so a slow or congested link is not
        // aborted; a peer that stops making progress entirely still hits the
        // timeout.
        const MIN_READ_RESPONSE_THROUGHPUT: u64 = 64 * 1024;

        let body_allowance = Duration::from_secs(
            read_response_limit.get() as u64 / MIN_READ_RESPONSE_THROUGHPUT,
        );
        Self::MIN_READ_RESPONSE_TIMEOUT.saturating_add(body_allowance)
    }

    pub fn new(
        connection: quinn::Connection,
        magic_bytes: message::MagicBytes,
    ) -> Self {
        Self {
            inner: connection,
            magic_bytes,
        }
    }

    pub async fn from_connecting(
        connecting: quinn::Connecting,
        magic_bytes: message::MagicBytes,
    ) -> Result<Self, quinn::ConnectionError> {
        let addr = connecting.remote_address();
        tracing::trace!(%addr, "connecting to peer");
        let connection = connecting.await?;
        tracing::info!(%addr, "connected successfully to peer");
        Ok(Self {
            inner: connection,
            magic_bytes,
        })
    }

    async fn receive_request(
        &self,
    ) -> Result<(RequestMessage, SendStream), error::connection::ReceiveRequest>
    {
        let (tx, mut rx) = self.inner.accept_bi().await?;
        tracing::trace!(recv_id = %rx.id(), "Receiving request");
        let mut magic_bytes = [0u8; message::MAGIC_BYTES_LEN];
        rx.read_exact(&mut magic_bytes)
            .await
            .map_err(error::connection::Receive::ReadMagic)?;
        if magic_bytes != self.magic_bytes {
            return Err(
                error::connection::Receive::BadMagic(magic_bytes).into()
            );
        }
        let msg_bytes = rx.read_to_end(Connection::READ_REQUEST_LIMIT).await?;
        let msg: RequestMessage = bincode::deserialize(&msg_bytes)
            .map_err(error::connection::Receive::DeserializeMessage)?;
        tracing::trace!(
            recv_id = %rx.id(),
            ?msg,
            "Received request"
        );
        Ok((msg, tx))
    }

    async fn send_heartbeat(
        &self,
        heartbeat: &Heartbeat,
    ) -> Result<(), error::connection::SendHeartbeat> {
        let (mut send, _recv) = self.inner.open_bi().await?;
        tracing::trace!(
            heartbeat = ?heartbeat,
            send_id = %send.id(),
            "Sending heartbeat"
        );
        let message = RequestMessageRef::from(heartbeat);
        let mut message_buf = self.magic_bytes.to_vec();
        bincode::serialize_into::<&mut Vec<_>, _>(&mut message_buf, &message)
            .map_err(error::connection::Send::SerializeMessage)?;
        send.write_all(&message_buf).await.map_err(|err| {
            error::connection::Send::Write {
                stream_id: send.id(),
                source: err,
            }
        })?;
        send.finish()?;
        Ok(())
    }

    async fn receive_response(
        expected_magic_bytes: message::MagicBytes,
        mut recv: RecvStream,
        read_response_limit: NonZeroUsize,
    ) -> ResponseResult {
        tracing::trace!(recv_id = %recv.id(), "Receiving response");
        let mut magic_bytes = [0u8; message::MAGIC_BYTES_LEN];
        recv.read_exact(&mut magic_bytes)
            .await
            .map_err(error::connection::Receive::ReadMagic)?;
        if magic_bytes != expected_magic_bytes {
            return Err(
                error::connection::Receive::BadMagic(magic_bytes).into()
            );
        }
        let response_bytes =
            recv.read_to_end(read_response_limit.get()).await?;
        let response: ResponseMessage =
            bincode::deserialize(&response_bytes)
                .map_err(error::connection::Receive::DeserializeMessage)?;
        tracing::trace!(
            recv_id = %recv.id(),
            ?response,
            "Received response"
        );
        Ok(response)
    }

    async fn send_request(
        &self,
        request: &Request,
    ) -> Result<Option<ResponseResult>, error::connection::SendRequest> {
        let (mut send, recv) = self.inner.open_bi().await?;
        tracing::trace!(
            request = ?request,
            send_id = %send.id(),
            "Sending request"
        );
        let message = RequestMessageRef::from(request);
        let mut message_buf = self.magic_bytes.to_vec();
        bincode::serialize_into::<&mut Vec<_>, _>(&mut message_buf, &message)
            .map_err(error::connection::Send::SerializeMessage)?;
        send.write_all(&message_buf).await.map_err(|err| {
            error::connection::Send::Write {
                stream_id: send.id(),
                source: err,
            }
        })?;
        send.finish()?;
        let Some(read_response_limit) = request.read_response_limit() else {
            return Ok(None);
        };
        // Bound the wait for a response so an unresponsive peer that holds the
        // bi-stream open cannot pin the outbound request channel indefinitely.
        // The timeout scales with the maximum response size, so a large (up to
        // 10MB) block response on a slow or congested link is not aborted.
        let response = match tokio::time::timeout(
            Self::response_read_timeout(read_response_limit),
            Self::receive_response(self.magic_bytes, recv, read_response_limit),
        )
        .await
        {
            Ok(response) => response,
            Err(_elapsed) => Err(error::connection::Receive::Timeout.into()),
        };
        Ok(Some(response))
    }

    // Send a pre-serialized response, where the response does not include
    // magic bytes
    async fn send_serialized_response(
        magic_bytes: message::MagicBytes,
        mut response_tx: SendStream,
        serialized_response: &[u8],
    ) -> Result<(), error::connection::SendResponse> {
        tracing::trace!(
            send_id = %response_tx.id(),
            "Sending response"
        );
        async {
            response_tx.write_all(&magic_bytes).await?;
            response_tx.write_all(serialized_response).await
        }
        .await
        .map_err(|err| {
            {
                error::connection::Send::Write {
                    stream_id: response_tx.id(),
                    source: err,
                }
            }
            .into()
        })
    }

    async fn send_response(
        magic_bytes: message::MagicBytes,
        mut response_tx: SendStream,
        response: ResponseMessage,
    ) -> Result<(), error::connection::SendResponse> {
        tracing::trace!(
            ?response,
            send_id = %response_tx.id(),
            "Sending response"
        );
        let mut message_buf = magic_bytes.to_vec();
        bincode::serialize_into::<&mut Vec<_>, _>(&mut message_buf, &response)
            .map_err(error::connection::Send::SerializeMessage)?;
        response_tx.write_all(&message_buf).await.map_err(|err| {
            {
                error::connection::Send::Write {
                    stream_id: response_tx.id(),
                    source: err,
                }
            }
            .into()
        })
    }
}

pub(in crate::net) type ActivePeers =
    HashMap<CanonicalSocketAddr, ConnectionHandle>;

pub struct ConnectionContext {
    pub active_peers: WeakRoLock<ActivePeers>,
    pub archive: Archive,
    pub batch_verification_ctxt: BatchVerificationContext,
    pub env: sneed::Env<heed::WithoutTls>,
    pub magic_bytes: message::MagicBytes,
    pub network: Network,
    pub resolved_address: ResolvedPeerAddress,
    pub state: State,
}

/// Monotonic connection lifecycle and peer-exchange capability stage.
#[derive(
    Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, strum::FromRepr,
)]
#[repr(u8)]
pub(in crate::net) enum ConnectionStage {
    Connecting = 0,
    Connected = 1,
    ReceivedMessage = 2,
    InitialHeartbeatAccepted = 3,
    PeerExchangeEnabled = 4,
    PeerListening = 5,
}

impl ConnectionStage {
    pub(in crate::net) fn initial_heartbeat_accepted(self) -> bool {
        match self {
            Self::Connecting | Self::Connected | Self::ReceivedMessage => false,
            Self::InitialHeartbeatAccepted
            | Self::PeerExchangeEnabled
            | Self::PeerListening => true,
        }
    }

    pub(in crate::net) fn peer_is_listening(self) -> bool {
        match self {
            Self::Connecting
            | Self::Connected
            | Self::ReceivedMessage
            | Self::InitialHeartbeatAccepted
            | Self::PeerExchangeEnabled => false,
            Self::PeerListening => true,
        }
    }

    pub(in crate::net) fn received_msg_successfully(self) -> bool {
        match self {
            Self::Connecting | Self::Connected => false,
            Self::ReceivedMessage
            | Self::InitialHeartbeatAccepted
            | Self::PeerExchangeEnabled
            | Self::PeerListening => true,
        }
    }

    pub(in crate::net) fn supports_peer_exchange(self) -> bool {
        match self {
            Self::Connecting
            | Self::Connected
            | Self::ReceivedMessage
            | Self::InitialHeartbeatAccepted => false,
            Self::PeerExchangeEnabled | Self::PeerListening => true,
        }
    }
}

impl From<ConnectionStage> for PeerConnectionStatus {
    fn from(stage: ConnectionStage) -> Self {
        match stage {
            ConnectionStage::Connecting => Self::Connecting,
            ConnectionStage::Connected
            | ConnectionStage::ReceivedMessage
            | ConnectionStage::InitialHeartbeatAccepted
            | ConnectionStage::PeerExchangeEnabled
            | ConnectionStage::PeerListening => Self::Connected,
        }
    }
}

/// Atomic representation of [`ConnectionStage`].
#[repr(transparent)]
pub(in crate::net) struct AtomicConnectionStage(AtomicU8);

impl AtomicConnectionStage {
    #[inline(always)]
    fn new(stage: ConnectionStage) -> Self {
        Self(AtomicU8::new(stage as u8))
    }

    #[inline(always)]
    pub(in crate::net) fn load(&self) -> ConnectionStage {
        ConnectionStage::from_repr(self.0.load(atomic::Ordering::Acquire))
            .expect(
                "AtomicConnectionStage always stores a valid ConnectionStage",
            )
    }

    /// Upgrade to at least `stage` without downgrading.
    /// Returns the previous stage.
    #[inline(always)]
    pub(in crate::net) fn upgrade(
        &self,
        stage: ConnectionStage,
    ) -> ConnectionStage {
        ConnectionStage::from_repr(
            self.0.fetch_max(stage as u8, atomic::Ordering::AcqRel),
        )
        .expect("AtomicConnectionStage always stores a valid ConnectionStage")
    }
}

/// Process-local unique identifier for a peer connection instance.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub(in crate::net) struct ConnectionId(u64);

impl ConnectionId {
    fn next() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self(NEXT_ID.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

impl std::fmt::Display for ConnectionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Identifies a specific connection instance to a canonical peer address.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConnectionKey {
    pub(in crate::net) addr: CanonicalSocketAddr,
    pub(in crate::net) id: ConnectionId,
}

impl ConnectionKey {
    pub(in crate::net) fn new(addr: CanonicalSocketAddr) -> Self {
        Self {
            addr,
            id: ConnectionId::next(),
        }
    }

    pub fn socket_addr(&self) -> SocketAddr {
        self.addr.socket_addr()
    }
}

impl std::fmt::Display for ConnectionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.addr, self.id)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::net) enum DialSource {
    Discovered,
    Known(CanonicalPeerAddress),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::net) enum ConnectionDirection {
    Inbound,
    Outbound { source: DialSource },
}

/// Connection killed on drop
pub struct ConnectionHandle {
    pub(in crate::net) direction: ConnectionDirection,
    pub(in crate::net) id: ConnectionId,
    /// Push messages from connection task / net task / node
    pub internal_message_tx: mpsc::UnboundedSender<InternalMessage>,
    pub(in crate::net) known_aliases: HashSet<CanonicalPeerAddress>,
    /// Atomic representation of [`ConnectionStage`]
    pub(in crate::net) stage: Arc<AtomicConnectionStage>,
    task: JoinHandle<()>,
}

impl ConnectionHandle {
    pub fn connection_status(&self) -> PeerConnectionStatus {
        self.stage.load().into()
    }

    pub(in crate::net) fn initial_heartbeat_accepted(&self) -> bool {
        self.stage.load().initial_heartbeat_accepted()
    }

    /// Indicates that at least one message has been received successfully
    pub fn received_msg_successfully(&self) -> bool {
        self.stage.load().received_msg_successfully()
    }

    pub(in crate::net) fn supports_peer_exchange(&self) -> bool {
        self.stage.load().supports_peer_exchange()
    }

    /// `true` if this node dialed the peer, `false` if the peer connected
    /// to this node
    pub fn is_outbound(&self) -> bool {
        match self.direction {
            ConnectionDirection::Inbound => false,
            ConnectionDirection::Outbound { .. } => true,
        }
    }

    pub(in crate::net) fn is_discovered_outbound(&self) -> bool {
        match self.direction {
            ConnectionDirection::Inbound
            | ConnectionDirection::Outbound {
                source: DialSource::Known(_),
            } => false,
            ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => true,
        }
    }

    pub(in crate::net) fn is_known_outbound(&self) -> bool {
        match self.direction {
            ConnectionDirection::Inbound
            | ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => false,
            ConnectionDirection::Outbound {
                source: DialSource::Known(_),
            } => true,
        }
    }

    pub(in crate::net) fn is_dialing_discovered_peer(&self) -> bool {
        match self.direction {
            ConnectionDirection::Inbound
            | ConnectionDirection::Outbound {
                source: DialSource::Known(_),
            } => false,
            ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => match self.connection_status() {
                PeerConnectionStatus::Connecting => true,
                PeerConnectionStatus::Connected => false,
            },
        }
    }
}

impl Drop for ConnectionHandle {
    fn drop(&mut self) {
        self.task.abort()
    }
}

/// Handle an existing connection
pub(in crate::net) fn handle(
    id: ConnectionId,
    ctxt: ConnectionContext,
    connection: Connection,
    rng: ChaCha20Rng,
) -> (ConnectionHandle, mpsc::UnboundedReceiver<Info>) {
    let addr = connection.addr();

    let (info_tx, info_rx) = mpsc::unbounded();
    let (mailbox_tx, mailbox_rx) = mailbox::new();
    let internal_message_tx = mailbox_tx.internal_message_tx.clone();
    let stage =
        Arc::new(AtomicConnectionStage::new(ConnectionStage::Connected));
    let resolved_addr = ctxt.resolved_address.clone();
    let connection_task = {
        let info_tx = info_tx.clone();
        let stage = stage.clone();
        move || async move {
            let connection_task = ConnectionTask {
                connection,
                ctxt,
                info_tx,
                mailbox_rx,
                mailbox_tx,
                rng,
                stage,
            };
            connection_task.run().await
        }
    };
    let task = spawn(async move {
        if let Err(err) = connection_task().await {
            tracing::error!(
                %addr,
                "connection task error, sending on info_tx: {:#}",
                ErrorChain::new(&err),
            );

            if let Err(send_error) = info_tx.unbounded_send(Info::Error {
                err,
                resolved_peer_addr: resolved_addr,
            }) && let Info::Error { err, .. } = send_error.into_inner()
            {
                tracing::warn!(
                    "Failed to send error to receiver: {:#}",
                    ErrorChain::new(&err),
                )
            }
        }
    });
    let connection_handle = ConnectionHandle {
        direction: ConnectionDirection::Inbound,
        id,
        internal_message_tx,
        known_aliases: HashSet::new(),
        stage,
        task,
    };
    (connection_handle, info_rx)
}

pub(in crate::net) fn connect(
    id: ConnectionId,
    connecting: quinn::Connecting,
    ctxt: ConnectionContext,
    source: DialSource,
    mut known_aliases: HashSet<CanonicalPeerAddress>,
    rng: ChaCha20Rng,
) -> (ConnectionHandle, mpsc::UnboundedReceiver<Info>) {
    let stage =
        Arc::new(AtomicConnectionStage::new(ConnectionStage::Connecting));
    let (info_tx, info_rx) = mpsc::unbounded();
    let (mailbox_tx, mailbox_rx) = mailbox::new();
    let internal_message_tx = mailbox_tx.internal_message_tx.clone();
    let resolved_address = ctxt.resolved_address.clone();
    let connection_task = {
        let stage = stage.clone();
        let info_tx = info_tx.clone();
        move || async move {
            let connection =
                Connection::from_connecting(connecting, ctxt.magic_bytes)
                    .await?;
            let _prev: ConnectionStage =
                stage.upgrade(ConnectionStage::Connected);
            info_tx
                .unbounded_send(Info::Connected)
                .map_err(|_| ConnectionError::SendInfo)?;

            let connection_task = ConnectionTask {
                connection,
                ctxt,
                info_tx,
                mailbox_rx,
                mailbox_tx,
                rng,
                stage,
            };
            connection_task.run().await
        }
    };
    let task = spawn(async move {
        if let Err(err) = connection_task().await
            && let Err(send_error) = info_tx.unbounded_send(Info::Error {
                err,
                resolved_peer_addr: resolved_address,
            })
            && let Info::Error { err, .. } = send_error.into_inner()
        {
            tracing::warn!(
                "Failed to send error to receiver: {:#}",
                ErrorChain::new(&err),
            )
        }
    });
    match &source {
        DialSource::Discovered => {}
        DialSource::Known(peer_addr) => {
            let _: bool = known_aliases.insert(peer_addr.clone());
        }
    }
    let connection_handle = ConnectionHandle {
        direction: ConnectionDirection::Outbound { source },
        id,
        internal_message_tx,
        known_aliases,
        stage,
        task,
    };
    (connection_handle, info_rx)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, num::NonZeroUsize, time::Duration};

    use super::Connection;
    use crate::{
        net::peer::message::{GetBlockRequest, GetHeadersRequest},
        types::BlockHash,
    };

    /// A large (up to 10MB) block response must be granted substantially more
    /// time than the heartbeat timeout, so that a slow but steadily-progressing
    /// response over a congested link is not spuriously aborted (which would
    /// stall IBD).
    #[test]
    fn large_response_read_timeout_leaves_headroom() {
        let get_block = GetBlockRequest {
            block_hash: BlockHash([0u8; 32]),
            descendant_tip: None,
            ancestor: None,
            peer_state_id: None,
        };
        let timeout =
            Connection::response_read_timeout(get_block.read_response_limit());
        assert!(
            timeout > Connection::HEARTBEAT_TIMEOUT_INTERVAL,
            "10MB block response timeout {timeout:?} must exceed the heartbeat \
             timeout {:?}",
            Connection::HEARTBEAT_TIMEOUT_INTERVAL,
        );
    }

    /// The height attached to a `GetHeaders` request originates from a peer
    /// heartbeat, so an absurd height must not be able to inflate the read
    /// budget (and with it, the response read timeout) without bound.
    #[test]
    fn get_headers_read_response_limit_is_bounded() {
        let get_headers = GetHeadersRequest {
            start: HashSet::new(),
            end: BlockHash([0u8; 32]),
            height: Some(u32::MAX),
            peer_state_id: None,
        };
        let limit = get_headers.read_response_limit();
        assert!(
            limit.get() <= 64 * 1024 * 1024,
            "GetHeaders read limit {limit} must stay bounded",
        );
        let timeout = Connection::response_read_timeout(limit);
        assert!(
            timeout <= Duration::from_secs(60 * 60),
            "GetHeaders response read timeout {timeout:?} must stay bounded",
        );
    }

    /// A tiny response is still bounded, but never below the base allowance
    /// covering round-trip latency.
    #[test]
    fn small_response_read_timeout_at_least_base() {
        let limit = NonZeroUsize::new(256).unwrap();
        let timeout = Connection::response_read_timeout(limit);
        assert_eq!(timeout, Connection::MIN_READ_RESPONSE_TIMEOUT);
    }
}
