use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
};

use error_fatality::{Fatality, Split};
use sneed::{db::error as db, env::error as env, rwtxn::error as rwtxn};
use thiserror::Error;
use transitive::Transitive;

use crate::{net::peer::ConnectionError, types::Version};

#[derive(Debug, Error)]
#[error("already connected to peer at {0}")]
pub struct AlreadyConnected(pub SocketAddr);

pub mod parse_peer_address {
    use thiserror::Error;

    #[derive(Debug, Error)]
    pub enum Inner {}

    #[derive(Debug, Error)]
    #[error("failed to parse peer address")]
    #[repr(transparent)]
    pub struct Error(#[from] Inner);
}
pub use parse_peer_address::Error as ParsePeerAddress;

/// Another connection can be accepted after a non-fatal error
#[allow(clippy::duplicated_attributes)]
#[derive(Debug, Error, Fatality, Split, Transitive)]
#[split(attrs(derive(Debug, Error)))]
#[transitive(
    from(db::Error, sneed::Error),
    from(db::Put, db::Error),
    from(env::WriteTxn, env::Error),
    from(env::Error, sneed::Error),
    from(rwtxn::Error, sneed::Error)
)]
pub enum AcceptConnection {
    #[error(transparent)]
    #[fatal(false)]
    AlreadyConnected(#[from] AlreadyConnected),
    #[error("connection error (remote address: {remote_address})")]
    #[fatal(false)]
    Connection {
        #[source]
        error: quinn::ConnectionError,
        remote_address: SocketAddr,
    },
    #[error(transparent)]
    #[fatal(true)]
    Db(#[from] sneed::Error),
    #[error("handshake timed out (remote address: {remote_address})")]
    #[fatal(false)]
    HandshakeTimeout { remote_address: SocketAddr },
    #[error("server endpoint closed")]
    #[fatal(true)]
    ServerEndpointClosed,
}

pub(in crate::net) mod configure_client {
    use thiserror::Error;

    #[derive(Debug, Error)]
    pub(in crate::net) enum Inner {
        #[error(transparent)]
        NoInitialCipherSuite(
            #[from] quinn::crypto::rustls::NoInitialCipherSuite,
        ),
        #[error("rustls error")]
        Rustls(#[source] rustls::Error),
    }

    #[derive(Debug, Error)]
    #[error("failed to configure p2p client")]
    #[repr(transparent)]
    pub struct Error(#[source] Inner);

    impl<E> From<E> for Error
    where
        Inner: From<E>,
    {
        fn from(err: E) -> Self {
            Self(err.into())
        }
    }
}
pub use configure_client::Error as ConfigureClient;

#[derive(Debug, Error, Fatality, Split)]
#[split(attrs(derive(Debug, Error)))]
pub enum DialPeer {
    #[error(transparent)]
    #[fatal(false)]
    AlreadyConnected(#[from] AlreadyConnected),
    #[error("quinn connection IDs exhausted")]
    #[fatal(false)]
    CidsExhausted,
    #[error(transparent)]
    #[fatal(true)]
    ConfigureClient(#[from] ConfigureClient),
    #[error("quinn connect error")]
    #[fatal(true)]
    Endpoint(#[source] quinn::ConnectError),
    #[error("invalid remote address ({0})")]
    #[fatal(false)]
    InvalidRemoteAddress(SocketAddr),
    #[error("invalid server name ({0})")]
    #[fatal(false)]
    InvalidServerName(String),
    #[error("automatic reconnection to this address is blocked")]
    #[fatal(false)]
    ReconnectBlocked,
    /// Unspecified peer IP addresses cannot be connected to.
    /// `0.0.0.0` is one example of an "unspecified" IP.
    #[error("unspecified peer ip address (cannot connect to '{0}')")]
    #[fatal(false)]
    UnspecifiedPeerIp(IpAddr),
}

impl From<quinn::ConnectError> for DialPeer {
    fn from(err: quinn::ConnectError) -> Self {
        match err {
            quinn::ConnectError::CidsExhausted => Self::CidsExhausted,
            quinn::ConnectError::EndpointStopping
            | quinn::ConnectError::NoDefaultClientConfig
            | quinn::ConnectError::UnsupportedVersion => Self::Endpoint(err),
            quinn::ConnectError::InvalidRemoteAddress(addr) => {
                Self::InvalidRemoteAddress(addr)
            }
            quinn::ConnectError::InvalidServerName(name) => {
                Self::InvalidServerName(name)
            }
        }
    }
}

#[derive(Debug, Error, Fatality, Split)]
#[split(attrs(derive(Debug, Error)))]
pub enum ConnectPeer {
    #[error("a connection attempt to {0} is already in progress")]
    #[fatal(false)]
    AlreadyConnecting(String),
    #[error(transparent)]
    #[fatal(false)]
    Connection(#[from] Box<ConnectionError>),
    #[error("connection closed before the dial attempt completed")]
    #[fatal(false)]
    ConnectionClosed,
    #[error("failed to commit db write txn")]
    #[fatal(true)]
    DbCommit(#[source] Box<rwtxn::Commit>),
    #[error("database error")]
    #[fatal(true)]
    DbPut(#[source] Box<db::Put>),
    #[error("failed to create db write txn")]
    #[fatal(true)]
    DbWriteTxn(#[source] Box<env::WriteTxn>),
    #[error(transparent)]
    #[fatal(forward)]
    Dial(#[from] DialPeer),
    #[error("network driver stopped")]
    #[fatal(true)]
    DriverStopped,
    #[error("known outbound peer capacity reached")]
    #[fatal(false)]
    KnownOutboundSlotsFull,
    #[error("peer forgotten before the connection attempt started")]
    #[fatal(false)]
    PeerForgotten,
}

impl From<db::Put> for ConnectPeer {
    fn from(err: db::Put) -> Self {
        Self::DbPut(Box::new(err))
    }
}

impl From<env::WriteTxn> for ConnectPeer {
    fn from(err: env::WriteTxn) -> Self {
        Self::DbWriteTxn(Box::new(err))
    }
}

impl From<rwtxn::Commit> for ConnectPeer {
    fn from(err: rwtxn::Commit) -> Self {
        Self::DbCommit(Box::new(err))
    }
}

#[derive(Debug, Error)]
pub enum ResolvePeerAddress {
    #[error(transparent)]
    Net(Box<hickory_resolver::net::NetError>),
    #[error("unable to resolve host for domain ({domain})")]
    NoIpAddrs { domain: String },
    #[error("peer address is unsupported by the bound endpoint ({0})")]
    UnsupportedPeerAddress(SocketAddr),
}

#[allow(clippy::duplicated_attributes)]
#[derive(Debug, Error, Fatality, Split, Transitive)]
#[split(attrs(derive(Debug, Error)))]
#[transitive(from(db::Delete, db::Error))]
#[transitive(from(db::IterInit, db::Error))]
#[transitive(from(db::IterItem, db::Error))]
#[transitive(from(db::Put, db::Error))]
#[transitive(from(db::TryGet, db::Error))]
#[transitive(from(env::CreateDb, env::Error))]
#[transitive(from(env::OpenDb, env::Error))]
#[transitive(from(env::ReadTxn, env::Error))]
#[transitive(from(env::WriteTxn, env::Error))]
#[transitive(from(rwtxn::Commit, rwtxn::Error))]
pub enum Error {
    #[error(transparent)]
    #[fatal(true)]
    AcceptConnection(#[from] <AcceptConnection as Split>::Fatal),
    #[error("accept error")]
    #[fatal(true)]
    AcceptError,
    #[error(transparent)]
    #[fatal(false)]
    AlreadyConnected(#[from] AlreadyConnected),
    #[error("bincode error")]
    #[fatal(true)]
    Bincode(#[from] bincode::Error),
    #[error("failed to build DNS resolver")]
    #[fatal(true)]
    BuildDnsResolver(#[source] hickory_resolver::net::NetError),
    #[error(transparent)]
    #[fatal(true)]
    ConfigureClient(#[from] ConfigureClient),
    #[error("failed to connect to peer ({peer_addr})")]
    #[fatal(forward)]
    ConnectPeer {
        peer_addr: crate::types::net::PeerAddress,
        source: ConnectPeer,
    },
    #[error(transparent)]
    #[fatal(true)]
    Db(#[from] db::Error),
    #[error("Database env error")]
    #[fatal(true)]
    DbEnv(#[from] env::Error),
    #[error("Database write error")]
    #[fatal(true)]
    DbWrite(#[from] rwtxn::Error),
    #[error("failed to dial peer ({peer_addr})")]
    #[fatal(forward)]
    DialPeer {
        peer_addr: crate::types::net::PeerAddress,
        source: DialPeer,
    },
    #[error("dial task error")]
    #[fatal(true)]
    DialTask(#[source] tokio::task::JoinError),
    #[error(
        "Incompatible DB version ({}). Please clear the DB (`{}`) and re-sync",
        .version,
        .db_path.display()
    )]
    #[fatal(true)]
    IncompatibleVersion { version: Version, db_path: PathBuf },
    #[error("peer connection not found for {0}")]
    #[fatal(false)]
    MissingPeerConnection(SocketAddr),
    #[error("peer connection")]
    #[fatal(false)]
    PeerConnection(#[source] Box<ConnectionError>),
    #[error("peer info stream closed")]
    #[fatal(true)]
    PeerInfoRxClosed,
    #[error("quinn error")]
    #[fatal(true)]
    Quinn(#[source] std::io::Error),
    #[error("quinn rustls error")]
    #[fatal(true)]
    QuinnRustls(#[from] quinn::crypto::rustls::Error),
    #[error("rcgen")]
    #[fatal(true)]
    RcGen(#[from] rcgen::Error),
    #[error("read to end error")]
    #[fatal(false)]
    ReadToEnd(#[from] quinn::ReadToEndError),
    #[error("send datagram error")]
    #[fatal(false)]
    SendDatagram(#[from] quinn::SendDatagramError),
    #[error("write error")]
    #[fatal(false)]
    Write(#[from] quinn::WriteError),
}

impl From<ConnectionError> for Error {
    fn from(err: ConnectionError) -> Self {
        Self::PeerConnection(Box::new(err))
    }
}
