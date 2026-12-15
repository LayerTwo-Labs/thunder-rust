use std::{
    collections::{HashMap, HashSet, hash_map},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
    time::{Duration, SystemTime},
};

use fallible_iterator::FallibleIterator;
use futures::{StreamExt, channel::mpsc};
use heed::types::{SerdeBincode, Unit};
use hickory_resolver::TokioResolver;
use parking_lot::{Mutex, RwLock};
use quinn::{ClientConfig, Endpoint, ServerConfig};
use rand::{SeedableRng as _, rngs::ChaCha20Rng};
use sneed::{
    DatabaseUnique, Env, EnvError, RwTxn, RwTxnError, UnitKey,
    db::error::Error as DbError,
};
use thunder_types::authorization::BatchVerificationContext;
use tokio_stream::StreamNotifyClose;
use tracing::instrument;

use crate::{
    archive::Archive,
    state::State,
    types::{
        AuthorizedTransaction, Network, VERSION, Version,
        net::{
            DEFAULT_PORT, Peer, PeerAddress, PeerConnectionStatus,
            ResolvedPeerAddress,
        },
    },
    util::{ErrorChain, WeakRoLock},
};

pub mod error;
mod peer;
mod peer_exchange;

pub use error::Error;
use peer::{
    ActivePeers, Connection, ConnectionContext as PeerConnectionCtxt,
    ConnectionDirection, ConnectionHandle as PeerConnectionHandle, DialSource,
};
pub use peer::{
    ConnectionError as PeerConnectionError, Info as PeerConnectionInfo,
    InternalMessage as PeerConnectionMessage, MIN_PEER_VERSION, PeerStateId,
    Request as PeerRequest, ResponseMessage as PeerResponse,
    message as peer_message,
};
use peer_exchange::{
    MAX_CONCURRENT_PEER_EXCHANGE_DIALS, UntriedPeers, canonical_addr,
    delete_verified_peer,
};

/// Dummy certificate verifier that treats any certificate other than our own
/// server certificate as valid.
/// NOTE, such verification is vulnerable to MITM attacks, but convenient for testing.
#[derive(Debug)]
struct SkipServerVerification {
    own_server_cert: Vec<u8>,
}

impl SkipServerVerification {
    fn new(own_server_cert: Vec<u8>) -> Arc<Self> {
        Arc::new(Self { own_server_cert })
    }
}

impl rustls::client::danger::ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer,
        _intermediates: &[rustls::pki_types::CertificateDer],
        _server_name: &rustls::pki_types::ServerName,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        if end_entity.as_ref() == self.own_server_cert.as_slice() {
            tracing::debug!("refusing self-connection");
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error>
    {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &rustls::crypto::ring::default_provider()
                .signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error>
    {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &rustls::crypto::ring::default_provider()
                .signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn configure_client(
    own_server_cert: Vec<u8>,
) -> Result<ClientConfig, error::ConfigureClient> {
    let crypto_provider = Arc::new(rustls::crypto::ring::default_provider());
    let crypto = rustls::ClientConfig::builder_with_provider(crypto_provider)
        .with_safe_default_protocol_versions()
        .map_err(error::configure_client::Inner::Rustls)?
        .dangerous()
        .with_custom_certificate_verifier(SkipServerVerification::new(
            own_server_cert,
        ))
        .with_no_client_auth();
    let client_config =
        quinn::crypto::rustls::QuicClientConfig::try_from(crypto)?;
    Ok(ClientConfig::new(Arc::new(client_config)))
}

/// Returns default server configuration along with its certificate.
fn configure_server(
    mut server_names: HashSet<String>,
) -> Result<(ServerConfig, Vec<u8>), Error> {
    server_names.insert("localhost".to_owned());
    let server_names = Vec::from_iter(server_names);
    let cert_key = rcgen::generate_simple_self_signed(server_names)?;
    let keypair_der = cert_key.key_pair.serialize_der();
    let priv_key = rustls::pki_types::PrivateKeyDer::Pkcs8(keypair_der.into());
    let cert_der = cert_key.cert.der().to_vec();
    let cert_chain = vec![cert_key.cert.into()];

    let mut server_config =
        ServerConfig::with_single_cert(cert_chain, priv_key)?;
    let transport_config = Arc::get_mut(&mut server_config.transport).unwrap();
    transport_config.max_concurrent_uni_streams(1_u8.into());

    Ok((server_config, cert_der))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::net) enum IpFamilies {
    DualStack,
    Ipv4Only,
    Ipv6Only,
}

impl IpFamilies {
    pub(in crate::net) fn supports(self, addr: SocketAddr) -> bool {
        match self {
            Self::DualStack => true,
            Self::Ipv4Only => addr.is_ipv4(),
            Self::Ipv6Only => addr.is_ipv6(),
        }
    }
}

fn bind_server_endpoint(
    bind_addr: SocketAddr,
    server_names: HashSet<String>,
) -> Result<(Endpoint, Vec<u8>, IpFamilies), Error> {
    let (server_config, server_cert) = configure_server(server_names)?;
    tracing::info!("creating server endpoint: binding to {bind_addr}");
    let socket = std::net::UdpSocket::bind(bind_addr).map_err(Error::Quinn)?;
    let local_addr = socket.local_addr().map_err(Error::Quinn)?;
    let ip_families = match local_addr {
        SocketAddr::V4(_) => IpFamilies::Ipv4Only,
        SocketAddr::V6(v6) => {
            if v6.ip().is_unspecified()
                && !socket2::SockRef::from(&socket)
                    .only_v6()
                    .map_err(Error::Quinn)?
            {
                IpFamilies::DualStack
            } else {
                IpFamilies::Ipv6Only
            }
        }
    };
    let runtime = quinn::default_runtime().ok_or_else(|| {
        Error::Quinn(std::io::Error::other("no async runtime found"))
    })?;
    let mut endpoint = Endpoint::new(
        quinn::EndpointConfig::default(),
        Some(server_config),
        socket,
        runtime,
    )
    .map_err(Error::Quinn)?;
    let client_cfg = configure_client(server_cert.clone())?;
    endpoint.set_default_client_config(client_cfg);
    Ok((endpoint, server_cert, ip_families))
}

/// Constructs a QUIC endpoint configured to listen for incoming connections on a certain address
/// and port.
///
/// ## Returns
///
/// - a stream of incoming QUIC connections
/// - server certificate serialized into DER format
pub fn make_server_endpoint(
    bind_addr: SocketAddr,
    server_names: HashSet<String>,
) -> Result<(Endpoint, Vec<u8>), Error> {
    let (endpoint, server_cert, _) =
        bind_server_endpoint(bind_addr, server_names)?;
    Ok((endpoint, server_cert))
}

/// Incoming handshakes in progress at once. Further connection attempts wait
/// in quinn's queue until one finishes.
pub(crate) const MAX_CONCURRENT_HANDSHAKES: usize = 32;

/// A handshake takes a few round trips. One that has not completed by now is
/// abandoned, rather than held for quinn's 30s idle timeout.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

// None indicates that the stream has ended
pub type PeerInfoRx =
    mpsc::UnboundedReceiver<(SocketAddr, Option<PeerConnectionInfo>)>;

mod mainnet_seed_peer_addr {
    use crate::types::net::{DEFAULT_PORT, PeerAddress};

    pub const DRIVECHA_IN: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Domain("seed.ecash.drivecha.in"),
        port: DEFAULT_PORT,
    };
    pub const ECASH_EU_COM: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Domain("seed.ecash.eu.com"),
        port: DEFAULT_PORT,
    };
    // seed.beta.ecash.ninja
    pub const ECASH_NINJA: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Domain("seed.ecash.ninja"),
        port: DEFAULT_PORT,
    };
}
const MAINNET_SEED_PEER_ADDRS: &[PeerAddress<&'static str>] = {
    use mainnet_seed_peer_addr::{DRIVECHA_IN, ECASH_EU_COM, ECASH_NINJA};
    &[DRIVECHA_IN, ECASH_EU_COM, ECASH_NINJA]
};

const SIGNET_SEED_PEER_ADDRS: &[PeerAddress<&'static str>] = {
    const SIGNET_MINING_SERVER: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Ipv4(Ipv4Addr::new(172, 105, 148, 135)),
        port: DEFAULT_PORT,
    };
    const BIP300_XYZ: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Domain("thunder.bip300.xyz"),
        port: DEFAULT_PORT,
    };
    &[SIGNET_MINING_SERVER, BIP300_XYZ]
};

const FORKNET_SEED_PEER_ADDRS: &[PeerAddress<&'static str>] = {
    const BIP300_XYZ: PeerAddress<&'static str> = PeerAddress {
        host: url::Host::Domain("explorer.bip300.xyz"),
        port: DEFAULT_PORT,
    };
    &[
        BIP300_XYZ,
        PeerAddress {
            host: url::Host::Ipv4(Ipv4Addr::new(157, 180, 8, 224)),
            port: DEFAULT_PORT,
        },
    ]
};

const fn seed_peer_addrs(
    network: Network,
) -> &'static [PeerAddress<&'static str>] {
    match network {
        Network::Mainnet => MAINNET_SEED_PEER_ADDRS,
        Network::Forknet => FORKNET_SEED_PEER_ADDRS,
        Network::Regtest => &[],
        Network::Signet => SIGNET_SEED_PEER_ADDRS,
    }
}

pub async fn resolve_peer_address<S>(
    dns_resolver: &TokioResolver,
    peer_addr: PeerAddress<S>,
) -> Result<ResolvedPeerAddress<S>, error::ResolvePeerAddress>
where
    S: std::fmt::Display,
    for<'a> &'a S: hickory_resolver::proto::rr::IntoName,
{
    match peer_addr.host {
        url::Host::Ipv4(ipv4) => Ok(ResolvedPeerAddress::Static(
            SocketAddr::new(IpAddr::V4(ipv4), peer_addr.port),
        )),
        url::Host::Ipv6(ipv6) => Ok(ResolvedPeerAddress::Static(
            SocketAddr::new(IpAddr::V6(ipv6), peer_addr.port),
        )),
        url::Host::Domain(domain) => {
            let mut addrs: Vec<_> = dns_resolver
                .lookup_ip(&domain)
                .await
                .map_err(|err| error::ResolvePeerAddress::Net(Box::new(err)))?
                .into_iter()
                .filter(|addr| !addr.is_unspecified())
                .collect();
            if let Some(last_addr) = addrs.pop() {
                addrs.reverse();
                let addrs = nonempty::NonEmpty {
                    head: last_addr,
                    tail: addrs,
                };
                Ok(ResolvedPeerAddress::Domain {
                    port: peer_addr.port,
                    addrs,
                    domain,
                })
            } else {
                let domain = domain.to_string();
                tracing::warn!(%domain, "unable to resolve host");
                Err(error::ResolvePeerAddress::NoIpAddrs { domain })
            }
        }
    }
}

/// Handle to tasks that dial known peers. Tasks are aborted on drop.
#[repr(transparent)]
pub struct DialKnownPeersHandle(
    tokio_util::task::JoinMap<PeerAddress, Result<(), error::DialKnownPeer>>,
);

impl DialKnownPeersHandle {
    pub fn num_pending_dials(&self) -> usize {
        self.0.len()
    }

    pub async fn join_next(
        &mut self,
    ) -> Option<(
        PeerAddress,
        Result<Result<(), error::DialKnownPeer>, tokio::task::JoinError>,
    )> {
        self.0.join_next().await
    }
}

// Keep track of peer state
// Exchange metadata
// Bulk download
// Propagation
//
// Initial block download
//
// 1. Download headers
// 2. Download blocks
// 3. Update the state
#[derive(Clone)]
pub struct Net {
    pub server: Endpoint,
    archive: Archive,
    pub(crate) batch_verification_ctxt: BatchVerificationContext,
    pub dns_resolver: Arc<TokioResolver>,
    ip_families: IpFamilies,
    listen_addr: SocketAddr,
    magic_bytes: peer_message::MagicBytes,
    network: Network,
    rng: Arc<Mutex<ChaCha20Rng>>,
    state: State,
    active_peers: Arc<RwLock<ActivePeers>>,
    // None indicates that the stream has ended
    peer_info_tx:
        mpsc::UnboundedSender<(SocketAddr, Option<PeerConnectionInfo>)>,
    known_peers: DatabaseUnique<SerdeBincode<PeerAddress>, Unit>,
    untried_peers: Arc<Mutex<UntriedPeers>>,
    verified_peers:
        DatabaseUnique<SerdeBincode<SocketAddr>, SerdeBincode<SystemTime>>,
    _version: DatabaseUnique<UnitKey, SerdeBincode<Version>>,
}

impl Net {
    pub const NUM_DBS: u32 = 3;

    fn add_active_peer(
        &self,
        addr: SocketAddr,
        peer_connection_handle: PeerConnectionHandle,
    ) -> Result<(), error::AlreadyConnected> {
        let addr = canonical_addr(addr);
        tracing::trace!(%addr, "starting");
        let mut active_peers_write = self.active_peers.write();
        match active_peers_write.entry(addr) {
            hash_map::Entry::Occupied(_) => {
                tracing::error!(%addr, "already connected");
                Err(error::AlreadyConnected(addr))
            }
            hash_map::Entry::Vacant(active_peer_entry) => {
                active_peer_entry.insert(peer_connection_handle);
                Ok(())
            }
        }
    }

    pub fn remove_active_peer(&self, addr: SocketAddr) {
        let addr = canonical_addr(addr);
        tracing::trace!(%addr, "starting");
        let mut active_peers_write = self.active_peers.write();
        if let Some(peer_connection) = active_peers_write.remove(&addr) {
            drop(peer_connection);
            tracing::info!(%addr, "disconnected");
        }
    }

    /// Apply the provided function to the peer connection handle,
    /// if it exists.
    pub fn try_with_active_peer_connection<F, T>(
        &self,
        addr: SocketAddr,
        f: F,
    ) -> Option<T>
    where
        F: FnMut(&PeerConnectionHandle) -> T,
    {
        let addr = canonical_addr(addr);
        let active_peers_read = self.active_peers.read();
        active_peers_read.get(&addr).map(f)
    }

    // TODO: This should have more context.
    // Last received message, connection state, etc.
    pub fn get_active_peers(&self) -> Vec<Peer> {
        self.active_peers
            .read()
            .iter()
            .map(|(addr, conn_handle)| Peer {
                address: *addr,
                status: conn_handle.connection_status(),
            })
            .collect()
    }

    fn connecting_peer_exchange_dials(active_peers: &ActivePeers) -> usize {
        active_peers
            .values()
            .filter(|handle| handle.is_connecting_peer_exchange())
            .count()
    }

    /// Dial a peer. Returns `Ok(true)` if a dial was started, or `Ok(false)` if
    /// skipped because no outbound peer-exchange slots were available.
    #[instrument(
        skip_all,
        fields(addr = %resolved_addr.as_peer_address(), ?source),
        err(level = tracing::Level::DEBUG, Debug),
    )]
    fn dial_peer(
        &self,
        env: Env<heed::WithoutTls>,
        resolved_addr: ResolvedPeerAddress,
        source: DialSource,
        reserved_outbound_slots: usize,
    ) -> Result<bool, error::DialPeer> {
        {
            let active_peers_read = self.active_peers.read();
            match source {
                DialSource::Known => {}
                DialSource::PeerExchange => {
                    if Self::available_outbound_slots(
                        &active_peers_read,
                        reserved_outbound_slots,
                    ) == 0
                        || Self::connecting_peer_exchange_dials(
                            &active_peers_read,
                        ) >= MAX_CONCURRENT_PEER_EXCHANGE_DIALS
                    {
                        return Ok(false);
                    }
                }
            }
            for ip_addr in resolved_addr.ip_addrs() {
                let addr = canonical_addr(SocketAddr::new(
                    ip_addr,
                    resolved_addr.port(),
                ));
                if active_peers_read.contains_key(&addr) {
                    match source {
                        DialSource::Known => {
                            tracing::error!("already connected to peer");
                        }
                        DialSource::PeerExchange => {
                            tracing::debug!("already connected to peer");
                        }
                    }
                    return Err(error::AlreadyConnected(addr).into());
                }
            }
        }
        let addr = canonical_addr(SocketAddr::new(
            resolved_addr.first_ip_addr(),
            resolved_addr.port(),
        ));
        let peer_addr = resolved_addr.as_peer_address().to_owned();

        // This check happens within Quinn with a
        // generic "invalid remote address". We run the
        // same check, and provide a friendlier error
        // message.
        if addr.ip().is_unspecified() {
            return Err(error::DialPeer::UnspecfiedPeerIP(addr.ip()));
        }
        let connecting = {
            let server_name = match resolved_addr.host() {
                url::Host::Domain(domain) => domain.as_str(),
                url::Host::Ipv4(_) | url::Host::Ipv6(_) => "localhost",
            };
            self.server.connect(addr, server_name)?
        };
        let connection_ctxt = PeerConnectionCtxt {
            active_peers: WeakRoLock::new(&self.active_peers),
            archive: self.archive.clone(),
            batch_verification_ctxt: self.batch_verification_ctxt,
            env,
            magic_bytes: self.magic_bytes,
            network: self.network,
            resolved_address: resolved_addr,
            state: self.state.clone(),
        };
        let conn_rng = ChaCha20Rng::from_rng(&mut *self.rng.lock());

        let (connection_handle, info_rx) =
            peer::connect(connecting, connection_ctxt, source, conn_rng);
        tracing::trace!("adding to active peers");
        self.add_active_peer(addr, connection_handle)?;
        tracing::trace!("spawning info rx");
        tokio::spawn({
            let info_rx = StreamNotifyClose::new(info_rx)
                .map(move |info| Ok((addr, info)));
            let peer_info_tx = self.peer_info_tx.clone();
            async move {
                if let Err(_send_err) = info_rx.forward(peer_info_tx).await {
                    tracing::error!(
                        addr = %peer_addr,
                        "Failed to send peer connection info",
                    );
                }
            }
        });

        Ok(true)
    }

    pub fn connect_peer(
        &self,
        mut rwtxn: RwTxn,
        env: Env<heed::WithoutTls>,
        resolved_addr: ResolvedPeerAddress,
    ) -> Result<(), error::ConnectPeer> {
        self.known_peers.put(
            &mut rwtxn,
            &resolved_addr.as_peer_address().to_owned(),
            &(),
        )?;
        rwtxn.commit()?;
        let _dialed: bool =
            self.dial_peer(env, resolved_addr, DialSource::Known, 0)?;
        Ok(())
    }

    /// Remove a peer from the known and discovered peer lists.
    /// Connections to the peer are not terminated.
    pub fn forget_peer(
        &self,
        rwtxn: &mut RwTxn,
        peer_address: &PeerAddress,
    ) -> Result<bool, Error> {
        let known = self
            .known_peers
            .delete(rwtxn, peer_address)
            .map_err(DbError::from)?;
        let discovered_addr = match peer_address.host {
            url::Host::Domain(_) => None,
            url::Host::Ipv4(ip) => {
                Some(SocketAddr::new(IpAddr::V4(ip), peer_address.port))
            }
            url::Host::Ipv6(ip) => {
                Some(SocketAddr::new(IpAddr::V6(ip), peer_address.port))
            }
        };
        let Some(discovered_addr) = discovered_addr else {
            return Ok(known);
        };
        let untried = self.untried_peers.lock().remove(discovered_addr);
        let verified =
            delete_verified_peer(&self.verified_peers, rwtxn, discovered_addr)?;
        Ok(known || untried || verified)
    }

    async fn dial_known_peer(
        &self,
        env: Env<heed::WithoutTls>,
        peer_addr: PeerAddress,
    ) -> Result<(), error::DialKnownPeer> {
        tracing::trace!("connecting to already known peer at {peer_addr}");
        let resolved_peer_addr =
            resolve_peer_address(&self.dns_resolver, peer_addr)
                .await
                .map_err(error::DialKnownPeer::DnsResolve)?;
        let _dialed: bool =
            self.dial_peer(env, resolved_peer_addr, DialSource::Known, 0)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new<R>(
        runtime: &tokio::runtime::Handle,
        env: &Env<heed::WithoutTls>,
        archive: Archive,
        batch_verification_ctxt: BatchVerificationContext,
        magic_bytes_override: Option<peer_message::MagicBytes>,
        network: Network,
        rng: &mut R,
        state: State,
        bind_addr: SocketAddr,
        add_peers: HashSet<PeerAddress>,
        server_names: HashSet<String>,
    ) -> Result<(Self, PeerInfoRx, DialKnownPeersHandle), Error>
    where
        R: rand::CryptoRng,
    {
        let (server, _, ip_families) =
            bind_server_endpoint(bind_addr, server_names)?;
        let listen_addr =
            canonical_addr(server.local_addr().map_err(Error::Quinn)?);
        let active_peers = Arc::new(RwLock::new(HashMap::new()));
        let mut rwtxn = env.write_txn()?;
        let known_peers =
            match DatabaseUnique::open(env, &rwtxn, "known_peers")? {
                Some(known_peers) => known_peers,
                None => {
                    let known_peers =
                        DatabaseUnique::create(env, &mut rwtxn, "known_peers")?;
                    for seed_peer_addr in seed_peer_addrs(network) {
                        let seed_peer_addr =
                            PeerAddress::to_owned(seed_peer_addr);
                        known_peers.put(
                            &mut rwtxn,
                            &(seed_peer_addr.to_owned()),
                            &(),
                        )?;
                    }
                    known_peers
                }
            };
        for peer in add_peers {
            known_peers.put(&mut rwtxn, &peer, &())?;
        }
        let version = DatabaseUnique::create(env, &mut rwtxn, "net_version")?;
        if let Some(db_version) = version.try_get(&rwtxn, &())?
            && (db_version
                < (Version {
                    major: 0,
                    minor: 17,
                    patch: 6,
                })
                || db_version > *VERSION)
        {
            // types for `known_peers` db changed in v0.17.6
            return Err(Error::IncompatibleVersion {
                version: db_version,
                db_path: env.path().to_path_buf(),
            });
        }
        version.put(&mut rwtxn, &(), &*VERSION)?;
        let verified_peers =
            DatabaseUnique::create(env, &mut rwtxn, "verified_peers")?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        let magic_bytes = magic_bytes_override
            .unwrap_or_else(|| peer_message::magic_bytes(network));
        let dns_resolver = {
            let builder = hickory_resolver::Resolver::builder_tokio()
                .map_err(Error::BuildDnsResolver)?;
            let resolver = builder.build().map_err(Error::BuildDnsResolver)?;
            Arc::new(resolver)
        };
        let (peer_info_tx, peer_info_rx) = mpsc::unbounded();
        let net = Net {
            server,
            archive,
            batch_verification_ctxt,
            dns_resolver,
            ip_families,
            listen_addr,
            magic_bytes,
            network,
            rng: Arc::new(Mutex::new(ChaCha20Rng::from_rng(rng))),
            state,
            active_peers,
            peer_info_tx,
            known_peers,
            untried_peers: Arc::new(Mutex::new(UntriedPeers::default())),
            verified_peers,
            _version: version,
        };
        let dial_known_peers_handle = {
            let mut join_map = tokio_util::task::JoinMap::new();
            let rotxn = env.read_txn().map_err(EnvError::from)?;
            let mut known_peers_iter =
                net.known_peers.iter_keys(&rotxn).map_err(DbError::from)?;
            while let Some(peer_addr) =
                known_peers_iter.next().map_err(DbError::from)?
            {
                let env = Env::clone(env);
                let net = net.clone();
                join_map.spawn_on(
                    peer_addr.clone(),
                    async move {
                        net.dial_known_peer(env, peer_addr)
                            .await
                            .inspect_err(|err| {
                                tracing::error!(message = %ErrorChain::new(err))
                            })
                    },
                    runtime,
                );
            }
            DialKnownPeersHandle(join_map)
        };
        Ok((net, peer_info_rx, dial_known_peers_handle))
    }

    /// Wait for the next incoming connection attempt. Its handshake is left
    /// to [`Self::accept_incoming`], so that one slow or abandoned handshake
    /// does not hold up the attempts behind it.
    pub async fn next_incoming(
        &self,
    ) -> Result<quinn::Incoming, error::AcceptConnection> {
        tracing::debug!(
            "listening for connections on `{}`",
            self.server
                .local_addr()
                .map(|socket| socket.to_string())
                .unwrap_or("unknown address".into())
        );
        self.server.accept().await.ok_or_else(|| {
            tracing::debug!("server endpoint closed");
            error::AcceptConnection::ServerEndpointClosed
        })
    }

    /// Complete the handshake of an incoming connection. Returns Some(addr)
    /// if the connection was accepted and a new peer was added.
    pub async fn accept_incoming(
        &self,
        env: Env<heed::WithoutTls>,
        incoming: quinn::Incoming,
    ) -> Result<Option<SocketAddr>, error::AcceptConnection> {
        let remote_address = incoming.remote_address();
        tracing::trace!("accepting connection from {remote_address}",);
        let raw_conn = tokio::time::timeout(HANDSHAKE_TIMEOUT, incoming)
            .await
            .map_err(|_| error::AcceptConnection::HandshakeTimeout {
                remote_address,
            })?
            .map_err(|error| error::AcceptConnection::Connection {
                error,
                remote_address,
            })?;
        let connection = Connection::new(raw_conn, self.magic_bytes);
        let addr = connection.addr();

        tracing::trace!(%addr, "accepted incoming connection");
        if self.active_peers.read().contains_key(&addr) {
            tracing::info!(
                %addr, "incoming connection: already peered, refusing duplicate",
            );
            connection
                .inner
                .close(quinn::VarInt::from_u32(1), b"already connected");
        }
        if connection.inner.close_reason().is_some() {
            return Ok(None);
        }
        tracing::info!(%addr, "connected to new peer");
        let connection_ctxt = PeerConnectionCtxt {
            active_peers: WeakRoLock::new(&self.active_peers),
            archive: self.archive.clone(),
            batch_verification_ctxt: self.batch_verification_ctxt,
            env,
            magic_bytes: self.magic_bytes,
            network: self.network,
            resolved_address: addr.into(),
            state: self.state.clone(),
        };
        let conn_rng = ChaCha20Rng::from_rng(&mut *self.rng.lock());
        let (connection_handle, info_rx) =
            peer::handle(connection_ctxt, connection, conn_rng);
        // TODO: is this the right state?
        // Registered before its info is forwarded: if another handshake from
        // the same address won the race, this connection's end must not be
        // reported, or the net task would remove the winner.
        self.add_active_peer(addr, connection_handle)?;
        tokio::spawn({
            let info_rx = StreamNotifyClose::new(info_rx)
                .map(move |info| Ok((addr, info)));
            let peer_info_tx = self.peer_info_tx.clone();
            async move {
                if let Err(_send_err) = info_rx.forward(peer_info_tx).await {
                    tracing::error!(%addr, "Failed to send peer connection info");
                }
            }
        });
        Ok(Some(addr))
    }

    /// Attempt to push an internal message to the specified peer
    /// Returns `true` if successful
    pub fn push_internal_message(
        &self,
        message: PeerConnectionMessage,
        addr: SocketAddr,
    ) -> bool {
        let addr = canonical_addr(addr);
        let active_peers_read = self.active_peers.read();
        let Some(peer_connection_handle) = active_peers_read.get(&addr) else {
            let err = Error::MissingPeerConnection(addr);
            tracing::warn!("{:#}", ErrorChain::new(&err));
            return false;
        };

        if let Err(send_err) = peer_connection_handle
            .internal_message_tx
            .unbounded_send(message)
        {
            let message = send_err.into_inner();
            tracing::warn!(
                "Failed to push internal message to peer connection {addr}: {message:?}"
            );
            return false;
        }
        true
    }

    /// Push a tx to all active peers, except those in the provided set
    pub fn push_tx(
        &self,
        exclude: HashSet<SocketAddr>,
        tx: &AuthorizedTransaction,
    ) {
        let exclude: HashSet<SocketAddr> =
            exclude.into_iter().map(canonical_addr).collect();
        self.active_peers
            .read()
            .iter()
            .filter(|(addr, _)| !exclude.contains(addr))
            .for_each(|(addr, peer_connection_handle)| {
                match peer_connection_handle.connection_status() {
                    PeerConnectionStatus::Connecting => {
                        tracing::trace!(%addr, "skipping peer at {addr} because it is not fully connected");
                        return;
                    }
                    PeerConnectionStatus::Connected => {}
                }
                let request: PeerRequest = peer::message::PushTransactionRequest {
                    transaction: tx.clone(),
                }.into();
                if let Err(_send_err) = peer_connection_handle
                    .internal_message_tx
                    .unbounded_send(request.into())
                {
                    let txid = tx.transaction.txid();
                    tracing::warn!("Failed to push tx {txid} to peer at {addr}")
                }
            })
    }
}
