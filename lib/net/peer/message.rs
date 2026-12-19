//! P2P message types

use std::{collections::HashSet, net::SocketAddr, num::NonZeroUsize};

use borsh::BorshSerialize;
use serde::{Deserialize, Serialize};
use thunder_types::Block;

use crate::{
    net::peer::{PeerState, PeerStateId},
    types::{AuthorizedTransaction, BlockHash, Header, Network, Tip, Txid},
};

pub const MAGIC_BYTES_LEN: usize = 4;

pub type MagicBytes = [u8; MAGIC_BYTES_LEN];

// First 4 bytes are the US-TTY (LSB Left) Baudot–Murray code for "THNDR".
// The least significant bits of the 4th byte encode the network
// identifier.
pub const fn magic_bytes(network: Network) -> MagicBytes {
    const PREFIX: [u8; 4] =
        [0b1000_0101, 0b0001_1000, 0b1001_0101, 0b0000_0000];
    const fn network_identifier(network: Network) -> u8 {
        match network {
            Network::Regtest => 0b0000_0000,
            Network::Signet => 0b0000_0001,
            Network::Forknet => 0b0000_0010,
            // Network::Alphanet => 0b0000_0011,
            // Network::Betanet => 0b0000_0100,
            Network::Mainnet => 0b0000_0101,
        }
    }
    let mut res = PREFIX;
    *res.last_mut().unwrap() |= network_identifier(network);
    res
}

#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize)]
pub struct Heartbeat(pub PeerState);

#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize)]
pub struct GetBlockRequest {
    pub block_hash: BlockHash,
    /// Mainchain descendant tip that we are requesting the block to reach.
    /// Only relevant for the requester, so serialization is skipped
    #[borsh(skip)]
    #[serde(skip)]
    pub descendant_tip: Option<Tip>,
    /// Ancestor block. If no bodies are missing between `descendant_tip`
    /// and `ancestor`, then `descendant_tip` is ready to apply.
    /// Only relevant for the requester, so serialization is skipped
    #[borsh(skip)]
    #[serde(skip)]
    pub ancestor: Option<BlockHash>,
    /// Only relevant for the requester, so serialization is skipped
    #[borsh(skip)]
    #[serde(skip)]
    pub peer_state_id: Option<PeerStateId>,
}

impl GetBlockRequest {
    /// Limit bytes to read in a response to a request
    pub const fn read_response_limit(&self) -> NonZeroUsize {
        // 10MB limit for blocks
        NonZeroUsize::new(10 * 1024 * 1024).unwrap()
    }
}

/// Request headers up to [`end`]
#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize)]
pub struct GetHeadersRequest {
    /// Request headers AFTER (not including) the first ancestor found in
    /// the specified list, if such an ancestor exists.
    pub start: HashSet<BlockHash>,
    pub end: BlockHash,
    /// Height is only relevant for the requester,
    /// so serialization is skipped
    #[borsh(skip)]
    #[serde(skip)]
    pub height: Option<u32>,
    /// Only relevant for the requester, so serialization is skipped
    #[borsh(skip)]
    #[serde(skip)]
    pub peer_state_id: Option<PeerStateId>,
}

impl GetHeadersRequest {
    /// Hard cap on the bytes to read in a response, regardless of the
    /// requested height. Bounds memory use (and the response read timeout)
    /// even if an unreasonably large height is used to size the read budget.
    const MAX_READ_RESPONSE_LIMIT: NonZeroUsize =
        NonZeroUsize::new(64 * 1024 * 1024).unwrap();

    /// Limit bytes to read in a response to a request
    pub const fn read_response_limit(&self) -> NonZeroUsize {
        // 2KB limit per header
        const READ_HEADER_LIMIT: NonZeroUsize =
            NonZeroUsize::new(2048).unwrap();
        let expected_headers = (self.height.expect(
            "GetHeaders height should always be Some in an outbound request",
        ) as usize)
            .saturating_add(1);
        let limit = NonZeroUsize::new(expected_headers)
            .unwrap()
            .saturating_mul(READ_HEADER_LIMIT);
        if limit.get() > Self::MAX_READ_RESPONSE_LIMIT.get() {
            Self::MAX_READ_RESPONSE_LIMIT
        } else {
            limit
        }
    }
}

/// Request a sample of peer addresses.
#[derive(BorshSerialize, Clone, Copy, Debug, Deserialize, Serialize)]
pub struct GetPeersRequest;

impl GetPeersRequest {
    pub const MAX_PEERS: usize = 16;

    pub const fn read_response_limit(&self) -> NonZeroUsize {
        const BINCODE_VARIANT_TAG_BYTES: usize = 4;
        const BINCODE_SEQ_LEN_BYTES: usize = 8;
        const SOCKET_ADDR_VARIANT_TAG_BYTES: usize = 4;
        const IPV6_ADDR_BYTES: usize = 16;
        const PORT_BYTES: usize = 2;
        const MAX_SOCKET_ADDR_BYTES: usize =
            SOCKET_ADDR_VARIANT_TAG_BYTES + IPV6_ADDR_BYTES + PORT_BYTES;
        NonZeroUsize::new(
            BINCODE_VARIANT_TAG_BYTES
                + BINCODE_SEQ_LEN_BYTES
                + Self::MAX_PEERS * MAX_SOCKET_ADDR_BYTES,
        )
        .unwrap()
    }
}

/// Inform a peer that this node is listening on the address it dialed from.
/// No response is expected.
#[derive(BorshSerialize, Clone, Copy, Debug, Deserialize, Serialize)]
pub struct AnnounceListeningRequest;

#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize)]
pub struct PushTransactionRequest {
    pub transaction: AuthorizedTransaction,
}

impl PushTransactionRequest {
    /// Limit bytes to read in a response to a request
    pub const fn read_response_limit(&self) -> NonZeroUsize {
        // 256B limit per tx ack (response size is ~192)
        NonZeroUsize::new(256).unwrap()
    }
}

#[derive(BorshSerialize, Clone, Debug)]
pub enum Request {
    GetBlock(GetBlockRequest),
    GetHeaders(GetHeadersRequest),
    PushTransaction(PushTransactionRequest),
    AnnounceListening(AnnounceListeningRequest),
    AnnouncePeer(SocketAddr),
    GetPeers(GetPeersRequest),
}

impl Request {
    /// Limit bytes to read, or `None` for one-way messages.
    pub const fn read_response_limit(&self) -> Option<NonZeroUsize> {
        match self {
            Self::AnnounceListening(_) | Self::AnnouncePeer(_) => None,
            Self::GetBlock(req) => Some(req.read_response_limit()),
            Self::GetHeaders(req) => Some(req.read_response_limit()),
            Self::GetPeers(req) => Some(req.read_response_limit()),
            Self::PushTransaction(req) => Some(req.read_response_limit()),
        }
    }
}

impl From<AnnounceListeningRequest> for Request {
    fn from(request: AnnounceListeningRequest) -> Self {
        Self::AnnounceListening(request)
    }
}

impl From<GetBlockRequest> for Request {
    fn from(request: GetBlockRequest) -> Self {
        Self::GetBlock(request)
    }
}

impl From<GetHeadersRequest> for Request {
    fn from(request: GetHeadersRequest) -> Self {
        Self::GetHeaders(request)
    }
}

impl From<GetPeersRequest> for Request {
    fn from(request: GetPeersRequest) -> Self {
        Self::GetPeers(request)
    }
}

impl From<PushTransactionRequest> for Request {
    fn from(request: PushTransactionRequest) -> Self {
        Self::PushTransaction(request)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RequestMessageRef<'a> {
    Heartbeat(&'a Heartbeat),
    Request(&'a Request),
}

impl RequestMessageRef<'_> {
    /// Limit bytes to read in a response to a request.
    /// Returns `None` if no response is expected
    pub fn read_response_limit(&self) -> Option<NonZeroUsize> {
        match self {
            Self::Heartbeat(_) => None,
            Self::Request(request) => request.read_response_limit(),
        }
    }
}

impl<'a> From<&'a Heartbeat> for RequestMessageRef<'a> {
    fn from(heartbeat: &'a Heartbeat) -> Self {
        Self::Heartbeat(heartbeat)
    }
}

impl<'a> From<&'a Request> for RequestMessageRef<'a> {
    fn from(request: &'a Request) -> Self {
        Self::Request(request)
    }
}

impl<'a> Serialize for RequestMessageRef<'a> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // Append new wire variants to preserve the bincode discriminants.
        #[derive(Serialize)]
        enum Repr<'b> {
            Heartbeat(&'b Heartbeat),
            GetBlock(&'b GetBlockRequest),
            GetHeaders(&'b GetHeadersRequest),
            PushTransaction(&'b PushTransactionRequest),
            AnnounceListening(&'b AnnounceListeningRequest),
            AnnouncePeer(&'b SocketAddr),
            GetPeers(&'b GetPeersRequest),
        }

        let repr = match self {
            RequestMessageRef::Heartbeat(heartbeat) => {
                Repr::Heartbeat(heartbeat)
            }
            RequestMessageRef::Request(request) => match request {
                Request::AnnounceListening(request) => {
                    Repr::AnnounceListening(request)
                }
                Request::AnnouncePeer(addr) => Repr::AnnouncePeer(addr),
                Request::GetBlock(request) => Repr::GetBlock(request),
                Request::GetHeaders(request) => Repr::GetHeaders(request),
                Request::GetPeers(request) => Repr::GetPeers(request),
                Request::PushTransaction(request) => {
                    Repr::PushTransaction(request)
                }
            },
        };
        repr.serialize(serializer)
    }
}

#[allow(clippy::duplicated_attributes)]
#[derive(transitive::Transitive, Debug)]
#[transitive(
    from(AnnounceListeningRequest, Request),
    from(GetBlockRequest, Request),
    from(GetHeadersRequest, Request),
    from(GetPeersRequest, Request),
    from(PushTransactionRequest, Request)
)]
pub enum RequestMessage {
    Heartbeat(Heartbeat),
    Request(Request),
}

impl RequestMessage {
    pub fn as_ref<'a>(&'a self) -> RequestMessageRef<'a> {
        match self {
            Self::Heartbeat(heartbeat) => {
                RequestMessageRef::Heartbeat(heartbeat)
            }
            Self::Request(request) => RequestMessageRef::Request(request),
        }
    }
}

impl<'a> From<&'a RequestMessage> for RequestMessageRef<'a> {
    fn from(owned: &'a RequestMessage) -> Self {
        owned.as_ref()
    }
}

impl From<Heartbeat> for RequestMessage {
    fn from(heartbeat: Heartbeat) -> Self {
        Self::Heartbeat(heartbeat)
    }
}

impl From<Request> for RequestMessage {
    fn from(request: Request) -> Self {
        Self::Request(request)
    }
}

impl<'de> Deserialize<'de> for RequestMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Append new wire variants to preserve the bincode discriminants.
        #[derive(Deserialize)]
        enum Repr {
            Heartbeat(Heartbeat),
            GetBlock(GetBlockRequest),
            GetHeaders(GetHeadersRequest),
            PushTransaction(PushTransactionRequest),
            AnnounceListening(AnnounceListeningRequest),
            AnnouncePeer(SocketAddr),
            GetPeers(GetPeersRequest),
        }
        let res = match Repr::deserialize(deserializer)? {
            Repr::AnnounceListening(request) => request.into(),
            Repr::AnnouncePeer(addr) => Request::AnnouncePeer(addr).into(),
            Repr::Heartbeat(heartbeat) => heartbeat.into(),
            Repr::GetBlock(request) => request.into(),
            Repr::GetHeaders(request) => request.into(),
            Repr::GetPeers(request) => request.into(),
            Repr::PushTransaction(request) => request.into(),
        };
        Ok(res)
    }
}

// More IPv4 sockets than IPv6 sockets fit in the same byte budget.
fn deserialize_peers<'de, D>(
    deserializer: D,
) -> Result<Vec<SocketAddr>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct PeersVisitor;

    impl<'de> serde::de::Visitor<'de> for PeersVisitor {
        type Value = Vec<SocketAddr>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "at most {} peer addresses", GetPeersRequest::MAX_PEERS)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let capacity =
                seq.size_hint().unwrap_or(0).min(GetPeersRequest::MAX_PEERS);
            let mut peers = Vec::with_capacity(capacity);
            while let Some(addr) = seq.next_element()? {
                if peers.len() == GetPeersRequest::MAX_PEERS {
                    return Err(serde::de::Error::invalid_length(
                        peers.len() + 1,
                        &self,
                    ));
                }
                peers.push(addr);
            }
            Ok(peers)
        }
    }

    deserializer.deserialize_seq(PeersVisitor)
}

// Append new wire variants to preserve the bincode discriminants.
#[derive(educe::Educe, Serialize, Deserialize)]
#[educe(Debug)]
pub enum ResponseMessage {
    Block(Box<Block>),
    /// Headers, from start to end
    Headers(#[educe(Debug(method(ResponseMessage::fmt_headers)))] Vec<Header>),
    NoBlock {
        block_hash: BlockHash,
    },
    NoHeader {
        block_hash: BlockHash,
    },
    TransactionAccepted(Txid),
    TransactionRejected(Txid),
    Peers(#[serde(deserialize_with = "deserialize_peers")] Vec<SocketAddr>),
}

impl ResponseMessage {
    /// Format headers for `Debug` impl
    fn fmt_headers(
        headers: &Vec<Header>,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        if let [first, .., last] = headers.as_slice() {
            write!(f, "[{first:?}, .., {last:?}]")
        } else {
            std::fmt::Debug::fmt(headers, f)
        }
    }
}
