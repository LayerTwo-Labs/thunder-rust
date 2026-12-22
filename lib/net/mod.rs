use std::{
    collections::{HashMap, HashSet, hash_map},
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use fallible_iterator::FallibleIterator;
use futures::{
    StreamExt,
    channel::{mpsc, oneshot},
};
use heed::types::{SerdeBincode, Unit};
use hickory_resolver::TokioResolver;
use parking_lot::{Mutex, RwLock};
use quinn::Endpoint;
use rand::{SeedableRng as _, rngs::ChaCha20Rng};
use sneed::{
    DatabaseUnique, Env, RwTxn, RwTxnError, UnitKey,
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

mod addr;
mod dialer;
mod driver;
mod endpoint;
pub mod error;
mod peer;
mod peer_exchange;

pub(in crate::net) use addr::{
    CanonicalPeerAddress, CanonicalSocketAddr, IpFamilies,
    resolve_peer_address_for_families,
};
pub(crate) use driver::Driver;
use driver::DriverCommand;
pub(crate) use driver::Event;
use endpoint::{BoundServerEndpoint, bind_server_endpoint, configure_client};
pub use error::Error;
use peer::{
    ActivePeers, Connection, ConnectionContext as PeerConnectionCtxt,
    ConnectionDirection, ConnectionHandle as PeerConnectionHandle, DialSource,
};
pub use peer::{
    ConnectionError as PeerConnectionError, ConnectionKey,
    InternalMessage as PeerConnectionMessage, MIN_PEER_VERSION, PeerStateId,
    Request as PeerRequest, ResponseMessage as PeerResponse,
    message as peer_message,
};
use peer_exchange::{
    DiscoveryPool, MAX_CONCURRENT_DISCOVERED_DIALS, VerifiedReachablePeers,
};

/// Incoming handshakes in progress at once. Further connection attempts wait
/// in quinn's queue until one finishes.
pub(in crate::net) const MAX_CONCURRENT_HANDSHAKES: usize = 32;

pub(in crate::net) const MAX_KNOWN_OUTBOUND_PEERS: usize = 8;

/// A handshake takes a few round trips. One that has not completed by now is
/// abandoned, rather than held for quinn's 30s idle timeout.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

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

fn migrate_known_peers_to_canonical(
    env: &Env<heed::WithoutTls>,
    rwtxn: &mut RwTxn,
) -> Result<(), Error> {
    let Some(old_known_peers) = DatabaseUnique::<
        SerdeBincode<PeerAddress>,
        Unit,
    >::open(env, rwtxn, "known_peers")?
    else {
        return Ok(());
    };
    let non_canonical: Vec<PeerAddress> = old_known_peers
        .iter_keys(rwtxn)?
        .filter(|addr: &PeerAddress| {
            let canonical = CanonicalPeerAddress::new(addr.clone());
            Ok(canonical.as_peer_address() != addr)
        })
        .collect()?;
    for addr in &non_canonical {
        let _: bool = old_known_peers.delete(rwtxn, addr)?;
        let canonical = CanonicalPeerAddress::new(addr.clone());
        old_known_peers.put(rwtxn, canonical.as_peer_address(), &())?;
    }
    if !non_canonical.is_empty() {
        tracing::info!(
            migrated = non_canonical.len(),
            "migrated known_peers DB to canonical peer addresses"
        );
    }
    Ok(())
}

fn open_or_create_known_peers(
    env: &Env<heed::WithoutTls>,
    rwtxn: &mut RwTxn,
    network: Network,
    add_peers: HashSet<PeerAddress>,
    migrate_to_canonical: bool,
) -> Result<DatabaseUnique<SerdeBincode<CanonicalPeerAddress>, Unit>, Error> {
    if migrate_to_canonical {
        let () = migrate_known_peers_to_canonical(env, rwtxn)?;
    }
    let known_peers = match DatabaseUnique::open(env, rwtxn, "known_peers")? {
        Some(known_peers) => known_peers,
        None => {
            let known_peers =
                DatabaseUnique::create(env, rwtxn, "known_peers")?;
            for seed_peer_addr in seed_peer_addrs(network) {
                let seed_peer_addr = CanonicalPeerAddress::new(
                    PeerAddress::to_owned(seed_peer_addr),
                );
                known_peers.put(rwtxn, &seed_peer_addr, &())?;
            }
            known_peers
        }
    };
    for peer in add_peers {
        let peer = CanonicalPeerAddress::new(peer);
        known_peers.put(rwtxn, &peer, &())?;
    }
    Ok(known_peers)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::net) enum DialOutcome {
    ConcurrentDialLimitReached,
    DuplicateNetGroup,
    OutboundSlotsFull,
    ReconnectBlocked,
    Started,
}

#[derive(Debug)]
pub(in crate::net) struct RemovedInvalidPeer {
    pub(in crate::net) known_aliases: HashSet<CanonicalPeerAddress>,
    pub(in crate::net) was_outbound: bool,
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
    _version: DatabaseUnique<UnitKey, SerdeBincode<Version>>,
    active_peers: Arc<RwLock<ActivePeers>>,
    archive: Archive,
    batch_verification_ctxt: BatchVerificationContext,
    confirmed_self_addrs: endpoint::ConfirmedSelfAddresses,
    discovery_pool: Arc<Mutex<DiscoveryPool>>,
    pub dns_resolver: Arc<TokioResolver>,
    driver_cmd_tx: mpsc::UnboundedSender<DriverCommand>,
    ip_families: IpFamilies,
    known_peers: DatabaseUnique<SerdeBincode<CanonicalPeerAddress>, Unit>,
    listen_addr: CanonicalSocketAddr,
    magic_bytes: peer_message::MagicBytes,
    network: Network,
    // None indicates that the stream has ended
    peer_info_tx: mpsc::UnboundedSender<(ConnectionKey, Option<peer::Info>)>,
    reconnect_blocked_addrs: Arc<RwLock<HashSet<CanonicalSocketAddr>>>,
    reconnect_blocked_peers: Arc<RwLock<HashSet<CanonicalPeerAddress>>>,
    rng: Arc<Mutex<ChaCha20Rng>>,
    pub server: Endpoint,
    server_cert_der: Arc<[u8]>,
    state: State,
    verified_reachable_peers: VerifiedReachablePeers,
}

impl Net {
    pub const NUM_DBS: u32 = 3;

    fn add_active_peer_to_map(
        active_peers: &mut ActivePeers,
        addr: CanonicalSocketAddr,
        peer_connection_handle: PeerConnectionHandle,
    ) -> Result<(), error::AlreadyConnected> {
        tracing::trace!(%addr, "adding active peer");
        match active_peers.entry(addr) {
            hash_map::Entry::Occupied(_) => {
                tracing::error!(
                    %addr,
                    "failed to add active peer: already connected"
                );
                Err(error::AlreadyConnected(addr.socket_addr()))
            }
            hash_map::Entry::Vacant(active_peer_entry) => {
                active_peer_entry.insert(peer_connection_handle);
                Ok(())
            }
        }
    }

    fn add_active_peer(
        &self,
        addr: CanonicalSocketAddr,
        peer_connection_handle: PeerConnectionHandle,
    ) -> Result<(), error::AlreadyConnected> {
        Self::add_active_peer_to_map(
            &mut self.active_peers.write(),
            addr,
            peer_connection_handle,
        )
    }

    pub(in crate::net) fn has_active_connection(
        &self,
        key: ConnectionKey,
    ) -> bool {
        let active_peers_read = self.active_peers.read();
        active_peers_read
            .get(&key.addr)
            .is_some_and(|handle| handle.id == key.id)
    }

    pub(in crate::net) fn remove_active_connection(
        &self,
        key: ConnectionKey,
    ) -> Option<PeerConnectionHandle> {
        let mut active_peers_write = self.active_peers.write();
        match active_peers_write.entry(key.addr) {
            hash_map::Entry::Occupied(entry) if entry.get().id == key.id => {
                let handle = entry.remove();
                tracing::info!(%key, "disconnected peer");
                Some(handle)
            }
            hash_map::Entry::Occupied(_) | hash_map::Entry::Vacant(_) => None,
        }
    }

    /// Disconnect an active peer connection without modifying `known_peers` or
    /// `verified_reachable_peers`. Returns `true` if a connection was
    /// terminated.
    pub fn disconnect_peer(&self, addr: SocketAddr) -> bool {
        let addr = CanonicalSocketAddr::new(addr);
        let (key, direction, known_aliases) = {
            let mut active_peers = self.active_peers.write();
            let Some(handle) = active_peers.get(&addr) else {
                return false;
            };
            let key = ConnectionKey {
                addr,
                id: handle.id,
            };
            let direction = handle.direction.clone();
            let known_aliases = handle.known_aliases.clone();
            let _: bool = self.reconnect_blocked_addrs.write().insert(addr);
            self.reconnect_blocked_peers
                .write()
                .extend(known_aliases.iter().cloned());
            let handle = active_peers
                .remove(&addr)
                .expect("active peer exists before disconnection");
            drop(active_peers);
            drop(handle);
            (key, direction, known_aliases)
        };
        tracing::info!(%key, "disconnected peer");
        let was_outbound = match direction {
            ConnectionDirection::Inbound => false,
            ConnectionDirection::Outbound { source } => {
                match source {
                    DialSource::Discovered => {
                        let () = self
                            .discovery_pool
                            .lock()
                            .record_cooldown(addr, Instant::now());
                    }
                    DialSource::Known(_) => {}
                }
                true
            }
        };
        let _send_err: Result<(), _> = self.driver_cmd_tx.unbounded_send(
            DriverCommand::ManualDisconnect {
                key,
                known_aliases,
                was_outbound,
            },
        );
        true
    }

    pub(in crate::net) fn promote_active_peer_to_known(
        &self,
        addr: CanonicalSocketAddr,
        peer_addr: CanonicalPeerAddress,
        pending_known_dials: usize,
    ) {
        let mut active_peers = self.active_peers.write();
        let known_outbound_count =
            Self::known_outbound_connections(&active_peers);
        let reserved_known_count = known_outbound_count + pending_known_dials;
        if let Some(handle) = active_peers.get_mut(&addr) {
            match &mut handle.direction {
                ConnectionDirection::Inbound => {}
                ConnectionDirection::Outbound { source } => match source {
                    DialSource::Discovered => {
                        if reserved_known_count >= MAX_KNOWN_OUTBOUND_PEERS {
                            tracing::warn!(
                                %peer_addr,
                                "deferring known connection promotion until capacity is available"
                            );
                            return;
                        }
                        *source = DialSource::Known(peer_addr.clone());
                    }
                    DialSource::Known(_) => {}
                },
            }
            let _: bool = handle.known_aliases.insert(peer_addr);
        }
    }

    pub(in crate::net) fn remove_known_alias(
        &self,
        peer_addr: &CanonicalPeerAddress,
    ) {
        for handle in self.active_peers.write().values_mut() {
            let _: bool = handle.known_aliases.remove(peer_addr);
        }
    }

    pub(in crate::net) fn remove_invalid_peer(
        &self,
        env: &Env<heed::WithoutTls>,
        key: ConnectionKey,
    ) -> Result<Option<RemovedInvalidPeer>, error::FatalError> {
        let Some(handle) = self.remove_active_connection(key) else {
            return Ok(None);
        };
        let was_outbound = handle.is_outbound();
        let mut known_aliases = handle.known_aliases.clone();
        match &handle.direction {
            ConnectionDirection::Inbound
            | ConnectionDirection::Outbound {
                source: DialSource::Discovered,
            } => {}
            ConnectionDirection::Outbound {
                source: DialSource::Known(source_peer_addr),
            } => {
                let _: bool = known_aliases.insert(source_peer_addr.clone());
            }
        }
        drop(handle);
        tracing::info!(%key, "disconnected invalid peer");
        let () = self.forget_discovered_peer(env, key.addr)?;
        Ok(Some(RemovedInvalidPeer {
            known_aliases,
            was_outbound,
        }))
    }

    /// Disconnect a peer that sent invalid data, evicting it from discovered
    /// peer stores and refilling its outbound slot if applicable.
    pub(crate) fn disconnect_invalid_peer(
        &self,
        env: &Env<heed::WithoutTls>,
        key: ConnectionKey,
    ) -> Result<(), error::FatalError> {
        let Some(removed_invalid_peer) = self.remove_invalid_peer(env, key)?
        else {
            return Ok(());
        };
        let _send_err: Result<(), _> = self
            .driver_cmd_tx
            .unbounded_send(DriverCommand::InvalidPeer(removed_invalid_peer));
        Ok(())
    }

    // TODO: This should have more context.
    // Last received message, connection state, etc.
    pub fn get_active_peers(&self) -> Vec<Peer> {
        self.active_peers
            .read()
            .iter()
            .map(|(addr, conn_handle)| Peer {
                address: addr.socket_addr(),
                status: conn_handle.connection_status(),
            })
            .collect()
    }

    pub(in crate::net) fn in_flight_discovered_dials(
        active_peers: &ActivePeers,
    ) -> usize {
        active_peers
            .values()
            .filter(|handle| handle.is_dialing_discovered_peer())
            .count()
    }

    pub(in crate::net) fn active_connection_for_resolved(
        &self,
        resolved_addr: &ResolvedPeerAddress,
    ) -> Option<CanonicalSocketAddr> {
        let active_peers_read = self.active_peers.read();
        resolved_addr.ip_addrs().find_map(|ip_addr| {
            let addr = CanonicalSocketAddr::new(SocketAddr::new(
                ip_addr,
                resolved_addr.port(),
            ));
            active_peers_read.contains_key(&addr).then_some(addr)
        })
    }

    #[instrument(
        skip_all,
        fields(addr = %resolved_addr.as_peer_address(), ?source),
        err(level = tracing::Level::DEBUG, Debug),
    )]
    fn start_outbound_connection(
        &self,
        env: Env<heed::WithoutTls>,
        resolved_addr: ResolvedPeerAddress,
        source: DialSource,
        known_aliases: HashSet<CanonicalPeerAddress>,
    ) -> Result<ConnectionKey, error::DialPeer> {
        let already_connected =
            self.active_connection_for_resolved(&resolved_addr);
        if let Some(addr) = already_connected {
            match source {
                DialSource::Discovered => {
                    tracing::debug!("already connected to peer");
                }
                DialSource::Known(_) => {
                    tracing::error!("already connected to peer");
                }
            }
            return Err(error::AlreadyConnected(addr.socket_addr()).into());
        }
        let addr = CanonicalSocketAddr::new(SocketAddr::new(
            resolved_addr.first_ip_addr(),
            resolved_addr.port(),
        ));
        let peer_addr = resolved_addr.as_peer_address().to_owned();

        // This check happens within Quinn with a
        // generic "invalid remote address". We run the
        // same check, and provide a friendlier error
        // message.
        if addr.ip().is_unspecified() {
            return Err(error::DialPeer::UnspecifiedPeerIp(addr.ip()));
        }
        let connecting = {
            let server_name = match resolved_addr.host() {
                url::Host::Domain(domain) => domain.as_str(),
                url::Host::Ipv4(_) | url::Host::Ipv6(_) => "localhost",
            };
            let client_config = configure_client(
                self.server_cert_der.clone(),
                Some((addr, self.confirmed_self_addrs.clone())),
            )?;
            self.server.connect_with(
                client_config,
                addr.socket_addr(),
                server_name,
            )?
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
        let mut active_peers = self.active_peers.write();
        match &source {
            DialSource::Discovered
                if self.reconnect_blocked_addrs.read().contains(&addr) =>
            {
                return Err(error::DialPeer::ReconnectBlocked);
            }
            DialSource::Discovered | DialSource::Known(_) => {}
        }
        let conn_rng = ChaCha20Rng::from_rng(&mut *self.rng.lock());
        let key = ConnectionKey::new(addr);

        let (connection_handle, info_rx) = peer::connect(
            key.id,
            connecting,
            connection_ctxt,
            source,
            known_aliases,
            conn_rng,
        );
        tracing::trace!("adding to active peers");
        let () = Self::add_active_peer_to_map(
            &mut active_peers,
            key.addr,
            connection_handle,
        )?;
        drop(active_peers);
        tracing::trace!("spawning info rx");
        tokio::spawn({
            let info_rx = StreamNotifyClose::new(info_rx)
                .map(move |info| Ok((key, info)));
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

        Ok(key)
    }

    pub(in crate::net) fn dial_known_peer(
        &self,
        env: Env<heed::WithoutTls>,
        peer_addr: CanonicalPeerAddress,
        resolved_addr: ResolvedPeerAddress,
        known_aliases: HashSet<CanonicalPeerAddress>,
    ) -> Result<ConnectionKey, error::DialPeer> {
        self.start_outbound_connection(
            env,
            resolved_addr,
            DialSource::Known(peer_addr),
            known_aliases,
        )
    }

    pub(in crate::net) fn try_dial_discovered_peer(
        &self,
        env: Env<heed::WithoutTls>,
        addr: CanonicalSocketAddr,
        now: Instant,
    ) -> Result<DialOutcome, error::DialPeer> {
        if self.reconnect_blocked_addrs.read().contains(&addr) {
            return Ok(DialOutcome::ReconnectBlocked);
        }
        {
            let active_peers_read = self.active_peers.read();
            if Self::available_discovered_outbound_slots(&active_peers_read)
                == 0
            {
                return Ok(DialOutcome::OutboundSlotsFull);
            }
            if Self::in_flight_discovered_dials(&active_peers_read)
                >= MAX_CONCURRENT_DISCOVERED_DIALS
            {
                return Ok(DialOutcome::ConcurrentDialLimitReached);
            }
            if Self::has_outbound_netgroup(&active_peers_read, addr) {
                return Ok(DialOutcome::DuplicateNetGroup);
            }
        }
        match self.start_outbound_connection(
            env,
            addr.into(),
            DialSource::Discovered,
            HashSet::new(),
        ) {
            Ok(key) => {
                let () =
                    self.discovery_pool.lock().record_attempt(key.addr, now);
                Ok(DialOutcome::Started)
            }
            Err(err) => {
                match &err {
                    error::DialPeer::AlreadyConnected(
                        error::AlreadyConnected(existing),
                    ) => {
                        let _: bool =
                            self.discovery_pool.lock().remove_untried(
                                CanonicalSocketAddr::new(*existing),
                            );
                    }
                    error::DialPeer::InvalidRemoteAddress(_)
                    | error::DialPeer::InvalidServerName(_)
                    | error::DialPeer::UnspecifiedPeerIp(_) => {
                        let () = self
                            .discovery_pool
                            .lock()
                            .evict_and_cooldown(addr, now);
                    }
                    error::DialPeer::CidsExhausted
                    | error::DialPeer::ConfigureClient(_)
                    | error::DialPeer::Endpoint(_)
                    | error::DialPeer::ReconnectBlocked => {}
                }
                Err(err)
            }
        }
    }

    pub async fn resolve_peer_address<S>(
        &self,
        peer_addr: PeerAddress<S>,
    ) -> Result<ResolvedPeerAddress<S>, error::ResolvePeerAddress>
    where
        S: std::fmt::Display,
        for<'a> &'a S: hickory_resolver::proto::rr::IntoName,
    {
        resolve_peer_address_for_families(
            &self.dns_resolver,
            self.ip_families,
            peer_addr,
        )
        .await
    }

    pub async fn connect_peer(
        &self,
        env: Env<heed::WithoutTls>,
        resolved_addr: ResolvedPeerAddress,
    ) -> Result<(), error::ConnectPeer> {
        let peer_addr = CanonicalPeerAddress::from_resolved(&resolved_addr);
        {
            let mut rwtxn = env.write_txn()?;
            self.known_peers.put(&mut rwtxn, &peer_addr, &())?;
            rwtxn.commit()?;
        }
        let (result_tx, result_rx) = oneshot::channel();
        let () = self
            .driver_cmd_tx
            .unbounded_send(DriverCommand::ConnectRequested {
                peer_addr,
                resolved_addr,
                result_tx,
            })
            .map_err(|_| error::ConnectPeer::DriverStopped)?;
        result_rx
            .await
            .map_err(|_| error::ConnectPeer::DriverStopped)?
    }

    /// Delete peer from known_peers DB.
    /// Connections to the peer are not terminated.
    pub fn forget_peer(
        &self,
        env: &Env<heed::WithoutTls>,
        peer_address: &PeerAddress,
    ) -> Result<bool, Error> {
        let peer_address = CanonicalPeerAddress::new(peer_address.clone());
        let known = {
            let mut rwtxn = env.write_txn()?;
            let known = self
                .known_peers
                .delete(&mut rwtxn, &peer_address)
                .map_err(DbError::from)?;
            rwtxn.commit()?;
            known
        };
        let _send_err: Result<(), _> = self
            .driver_cmd_tx
            .unbounded_send(DriverCommand::Forgotten(peer_address));
        Ok(known)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<R>(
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
    ) -> Result<(Self, Driver), Error>
    where
        R: rand::CryptoRng,
    {
        let BoundServerEndpoint {
            endpoint: server,
            ip_families,
            server_cert_der,
        } = bind_server_endpoint(bind_addr, server_names)?;
        let listen_addr = CanonicalSocketAddr::new(
            server.local_addr().map_err(Error::Quinn)?,
        );
        let active_peers = Arc::new(RwLock::new(HashMap::new()));
        const MIN_COMPATIBLE_DB_VERSION: Version = Version {
            major: 0,
            minor: 17,
            patch: 6,
        };
        const CANONICAL_KNOWN_PEERS_DB_VERSION: Version = Version {
            major: 0,
            minor: 19,
            patch: 5,
        };
        let mut rwtxn = env.write_txn()?;
        let version = DatabaseUnique::create(env, &mut rwtxn, "net_version")?;
        let db_version = version.try_get(&rwtxn, &())?;
        if let Some(db_version) = db_version
            && (db_version < MIN_COMPATIBLE_DB_VERSION || db_version > *VERSION)
        {
            // types for `known_peers` db changed in v0.17.6
            return Err(Error::IncompatibleVersion {
                version: db_version,
                db_path: env.path().to_path_buf(),
            });
        }
        let migrate_to_canonical =
            db_version.is_none_or(|v| v < CANONICAL_KNOWN_PEERS_DB_VERSION);
        let known_peers = open_or_create_known_peers(
            env,
            &mut rwtxn,
            network,
            add_peers,
            migrate_to_canonical,
        )?;
        let verified_reachable_peers =
            VerifiedReachablePeers::create(env, &mut rwtxn)?;
        version.put(&mut rwtxn, &(), &*VERSION)?;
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
        let (driver_cmd_tx, driver_cmd_rx) = mpsc::unbounded();
        let driver_rng = ChaCha20Rng::from_rng(rng);
        let net = Net {
            _version: version,
            active_peers,
            archive,
            batch_verification_ctxt,
            confirmed_self_addrs: Default::default(),
            discovery_pool: Arc::new(Mutex::new(DiscoveryPool::default())),
            dns_resolver,
            driver_cmd_tx,
            ip_families,
            known_peers,
            listen_addr,
            magic_bytes,
            network,
            peer_info_tx,
            reconnect_blocked_addrs: Default::default(),
            reconnect_blocked_peers: Default::default(),
            rng: Arc::new(Mutex::new(ChaCha20Rng::from_rng(rng))),
            server,
            server_cert_der,
            state,
            verified_reachable_peers,
        };
        let driver = Driver::new(
            net.clone(),
            env.clone(),
            peer_info_rx,
            driver_cmd_rx,
            driver_rng,
        );
        Ok((net, driver))
    }

    /// Wait for the next incoming connection attempt. Its handshake is left
    /// to [`Self::accept_incoming`], so that one slow or abandoned handshake
    /// does not hold up the attempts behind it.
    pub(in crate::net) async fn next_incoming(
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
    pub(in crate::net) async fn accept_incoming(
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
        let key = ConnectionKey::new(addr);
        let (connection_handle, info_rx) =
            peer::handle(key.id, connection_ctxt, connection, conn_rng);
        // Register before forwarding info. Events include a ConnectionKey so
        // closing a losing connection cannot remove the active winner.
        let () = self.add_active_peer(key.addr, connection_handle)?;
        tokio::spawn({
            let info_rx = StreamNotifyClose::new(info_rx)
                .map(move |info| Ok((key, info)));
            let peer_info_tx = self.peer_info_tx.clone();
            async move {
                if let Err(_send_err) = info_rx.forward(peer_info_tx).await {
                    tracing::error!(%key, "Failed to send peer connection info");
                }
            }
        });
        Ok(Some(key.addr.socket_addr()))
    }

    /// Attempt to push an internal message to the specified peer connection.
    /// Returns `true` if successful.
    pub(crate) fn push_internal_message(
        &self,
        message: PeerConnectionMessage,
        key: ConnectionKey,
    ) -> bool {
        let active_peers_read = self.active_peers.read();
        let Some(peer_connection_handle) = active_peers_read
            .get(&key.addr)
            .filter(|handle| handle.id == key.id)
        else {
            let err = Error::MissingPeerConnection(key.addr());
            tracing::warn!("{:#}", ErrorChain::new(&err));
            return false;
        };

        if let Err(send_err) = peer_connection_handle
            .internal_message_tx
            .unbounded_send(message)
        {
            let message = send_err.into_inner();
            tracing::warn!(
                "Failed to push internal message to peer connection {key}: {message:?}"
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
        let exclude: HashSet<CanonicalSocketAddr> =
            exclude.into_iter().map(CanonicalSocketAddr::new).collect();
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
