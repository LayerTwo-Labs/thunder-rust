use std::{
    borrow::BorrowMut,
    collections::{HashMap, HashSet},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
};

use connectrpc_health::{
    HealthClient,
    wire::{HealthCheckRequest, ServingStatus},
};
use fallible_iterator::FallibleIterator as _;
use futures::StreamExt;
use parking_lot::RwLock;
use rustreexo::accumulator::proof::Proof;
use thunder::{
    miner::{self, Miner},
    node::{self, FatalErrorTx, Node},
    state,
    types::{
        self, Address, AuthorizedTransaction, Coinbase, FilledTransaction,
        NonZeroBitcoinBlockHash, OutPoint, Output, Transaction,
        proto::mainchain::{
            self,
            generated::{
                BLOCK_PRODUCER_SERVICE_SERVICE_NAME, GetChainTipRequest,
                MINING_SERVICE_SERVICE_NAME, VALIDATOR_SERVICE_SERVICE_NAME,
                ValidatorServiceClient, WALLET_SERVICE_SERVICE_NAME,
            },
        },
    },
    wallet::{self, Wallet},
};
use tokio::{spawn, sync::RwLock as TokioRwLock, task::JoinHandle};
use tokio_util::task::LocalPoolHandle;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    ComputeMerkleRoot(#[from] thunder::types::ComputeMerkleRootError),
    #[error("CUSF mainchain proto error")]
    CusfMainchain(#[from] thunder::types::proto::Error),
    #[error("io error")]
    Io(#[from] std::io::Error),
    #[error("Invalid mainchain gRPC TLS config")]
    MainchainTls(#[source] Box<dyn std::error::Error + Send + Sync + 'static>),
    #[error("miner error")]
    Miner(#[from] miner::Error),
    #[error("node error")]
    Node(#[source] Box<node::Error>),
    #[error("No CUSF mainchain wallet client")]
    NoCusfMainchainWalletClient,
    #[error("Failed to request mainchain ancestor info for {block_hash}")]
    RequestMainchainAncestorInfos { block_hash: NonZeroBitcoinBlockHash },
    #[error(transparent)]
    Utreexo(#[from] thunder::types::UtreexoError),
    #[error("Unable to verify existence of CUSF mainchain service(s) at {url}")]
    VerifyMainchainServices {
        url: Box<url::Url>,
        source: Box<connectrpc::ConnectError>,
    },
    #[error("wallet error")]
    Wallet(#[from] wallet::Error),
}

impl From<node::Error> for Error {
    fn from(err: node::Error) -> Self {
        Self::Node(Box::new(err))
    }
}

fn update_wallet(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
) -> Result<(), Error> {
    tracing::trace!("starting wallet update");
    let addresses = wallet.get_addresses()?;
    let utxos = node.get_utxos_by_addresses(&addresses)?;
    let mut coinbase_heights = HashMap::new();
    let mut deposit_main_heights = HashMap::new();
    {
        let rotxn = node.env().read_txn().map_err(node::Error::from)?;
        for outpoint in utxos.keys() {
            match outpoint {
                OutPoint::Coinbase { txid, vout: _ } => {
                    let height = node
                        .state()
                        .coinbase_height
                        .get(&rotxn, txid)
                        .map_err(|err| {
                            node::Error::from(state::Error::from(err))
                        })?;
                    coinbase_heights.insert(*txid, height);
                }
                OutPoint::Deposit(bitcoin::OutPoint { txid, vout: _ }) => {
                    let height = node
                        .state()
                        .deposit_mainchain_height
                        .get(&rotxn, txid)
                        .map_err(|err| {
                            node::Error::from(state::Error::from(err))
                        })?;
                    deposit_main_heights.insert(*txid, height);
                }
                OutPoint::Regular { .. }
                | OutPoint::UnsuccessfulWithdrawal { .. } => (),
            }
        }
    }
    let outpoints: Vec<_> = wallet.get_utxos()?.into_keys().collect();
    let spent: Vec<_> = node
        .get_spent_utxos(&outpoints)?
        .into_iter()
        .map(|(outpoint, spent_output)| (outpoint, spent_output.inpoint))
        .collect();
    wallet.put_utxos(&coinbase_heights, &deposit_main_heights, &utxos)?;
    wallet.spend_utxos(&spent)?;
    // A disconnected block or a failed bundle removes a state UTXO without
    // an STXO, so `spend_utxos` does not move it.
    let removed_outpoints: Vec<_> = wallet
        .get_utxos()?
        .into_keys()
        .filter(|outpoint| !utxos.contains_key(outpoint))
        .collect();
    wallet.delete_utxos(&removed_outpoints)?;

    tracing::debug!("finished wallet update");
    Ok(())
}

/// Update utxos & wallet
fn update(
    node: &Node<MainchainTransport>,
    utxos: &mut HashMap<OutPoint, Output>,
    wallet: &Wallet,
) -> Result<(), Error> {
    tracing::trace!("Updating wallet");
    let () = update_wallet(node, wallet)?;
    *utxos = wallet.get_utxos()?;
    tracing::trace!("Updated wallet");
    Ok(())
}

struct ProtoSupport {
    block_producer: bool,
    miner: bool,
    wallet: bool,
}

/// A block that is ready to be blind merged mined
pub struct BlockTemplate {
    /// Bribe to offer for this block
    pub bribe: bitcoin::Amount,
    pub header: types::Header,
    pub body: types::Body,
    /// Fees collected by the transactions in the block
    pub fees: bitcoin::Amount,
}

#[derive(Debug)]
pub struct Config {
    pub add_peers: HashSet<thunder::types::net::PeerAddress>,
    pub datadir: PathBuf,
    pub mainchain_grpc_url: url::Url,
    /// Extra CA certificate (PEM) to trust for an `https` mainchain URL
    pub mainchain_grpc_ca_cert: Option<PathBuf>,
    pub mnemonic_seed_phrase_path: Option<PathBuf>,
    pub net_addr: SocketAddr,
    pub network: thunder::types::Network,
    pub network_magic_override: Option<thunder::net::peer_message::MagicBytes>,
    pub server_names: HashSet<String>,
    pub wallet_dir: PathBuf,
}

fn mainchain_transport_error(
    err: Box<dyn std::error::Error + Send + Sync + '_>,
) -> connectrpc::ConnectError {
    connectrpc::ConnectError::unavailable(format!(
        "mainchain transport error: {:#}",
        thunder::util::ErrorChain::new(err.as_ref())
    ))
}

/// Connection to the mainchain node
pub type MainchainTransport = connectrpc::client::ServiceTransport<
    tower::util::MapErr<
        tower::limit::ConcurrencyLimit<
            connectrpc::client::SharedHttp2Connection,
        >,
        for<'a> fn(
            Box<dyn std::error::Error + Send + Sync + 'a>,
        ) -> connectrpc::ConnectError,
    >,
>;

fn mainchain_connection(
    config: &Config,
    uri: &http::Uri,
) -> Result<connectrpc::client::Http2Connection, Error> {
    if config.mainchain_grpc_url.scheme() != "https" {
        return Ok(connectrpc::client::Http2Connection::lazy_plaintext(
            uri.clone(),
        ));
    }
    use rustls::pki_types::pem::PemObject as _;

    let mut roots = rustls::RootCertStore::from_iter(
        webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
    );
    if let Some(path) = &config.mainchain_grpc_ca_cert {
        let pem = std::fs::read(path)?;
        let ca = rustls::pki_types::CertificateDer::from_pem_slice(&pem)
            .map_err(|err| Error::MainchainTls(Box::new(err)))?;
        roots
            .add(ca)
            .map_err(|err| Error::MainchainTls(Box::new(err)))?;
    }
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|err| Error::MainchainTls(Box::new(err)))?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(connectrpc::client::Http2Connection::lazy_tls(
        uri.clone(),
        Arc::new(tls),
    ))
}

fn mainchain_client_config(
    config: &Config,
) -> Result<(MainchainTransport, connectrpc::client::ClientConfig), Error> {
    use tower::ServiceExt as _;

    let uri: http::Uri = config
        .mainchain_grpc_url
        .as_str()
        .parse()
        .expect("mainchain URL is a valid HTTP URI");
    let connection = mainchain_connection(config, &uri)?;
    let transport = connectrpc::client::ServiceTransport::new(
        tower::ServiceBuilder::new()
            .concurrency_limit(256)
            .service(connection.shared(256))
            .map_err(
                mainchain_transport_error
                    as for<'a> fn(
                        Box<dyn std::error::Error + Send + Sync + 'a>,
                    )
                        -> connectrpc::ConnectError,
            ),
    );
    let client_config = connectrpc::client::ClientConfig::new(uri)
        .with_protocol(connectrpc::Protocol::Grpc);
    Ok((transport, client_config))
}

struct MainchainClients {
    block_producer: Option<mainchain::BlockProducerClient<MainchainTransport>>,
    mining: Option<mainchain::MiningClient<MainchainTransport>>,
    validator: mainchain::ValidatorClient<MainchainTransport>,
    wallet: Option<mainchain::WalletClient<MainchainTransport>>,
}

#[derive(Clone)]
pub struct App {
    pub node: Arc<Node<MainchainTransport>>,
    pub wallet: Wallet,
    pub miner: Option<Arc<TokioRwLock<Miner<MainchainTransport>>>>,
    pub utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
    task: Arc<JoinHandle<()>>,
    pub transaction: Arc<RwLock<Transaction>>,
    pub runtime: Arc<tokio::runtime::Runtime>,
    pub local_pool: LocalPoolHandle,
}

impl App {
    async fn task(
        node: Arc<Node<MainchainTransport>>,
        utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        wallet: Wallet,
    ) -> Result<(), Error> {
        let mut state_changes = node.watch_state();
        while let Some(()) = state_changes.next().await {
            let () = update(&node, &mut utxos.write(), &wallet)?;
        }
        Ok(())
    }

    fn spawn_task(
        node: Arc<Node<MainchainTransport>>,
        utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        wallet: Wallet,
        fatal_error_tx: FatalErrorTx,
    ) -> JoinHandle<()> {
        spawn(node::supervise(
            "Wallet",
            Self::task(node, utxos, wallet),
            fatal_error_tx,
        ))
    }

    async fn check_status_serving(
        client: &HealthClient<MainchainTransport>,
        service_name: &str,
    ) -> Result<bool, connectrpc::ConnectError> {
        match client
            .check(HealthCheckRequest {
                service: service_name.to_string(),
                ..Default::default()
            })
            .await
        {
            Ok(res) => {
                let expected_status = ServingStatus::SERVING;
                let status = res.view().status;

                let as_expected = status == expected_status;
                if !as_expected {
                    tracing::warn!(
                        ?expected_status,
                        ?status,
                        service_name,
                        "Unexpected mainchain health status"
                    );
                }
                Ok(as_expected)
            }
            Err(status) if status.code == connectrpc::ErrorCode::NotFound => {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    /// Returns `Ok(_)` iff validator service is available, and error if validator
    /// service is unavailable.
    async fn check_proto_support(
        transport: MainchainTransport,
        config: connectrpc::client::ClientConfig,
    ) -> Result<ProtoSupport, connectrpc::ConnectError> {
        let client = HealthClient::new(transport.clone(), config.clone());

        let block_producer_service_name = BLOCK_PRODUCER_SERVICE_SERVICE_NAME;
        let mining_service_name = MINING_SERVICE_SERVICE_NAME;
        let validator_service_name = VALIDATOR_SERVICE_SERVICE_NAME;
        let wallet_service_name = WALLET_SERVICE_SERVICE_NAME;

        // The validator service MUST exist. We therefore error out here directly.
        match Self::check_status_serving(&client, validator_service_name).await
        {
            Ok(true) => (),
            Ok(false) => {
                return Err(connectrpc::ConnectError::aborted(format!(
                    "{validator_service_name} is not supported in mainchain client",
                )));
            }
            // Some proxies expose only the CUSF services. Call the validator
            // directly instead; the optional services count as missing.
            Err(health_err) => {
                tracing::warn!(
                    "Mainchain health service unavailable ({health_err}), calling {validator_service_name} directly"
                );
                let _tip = ValidatorServiceClient::new(transport, config)
                    .get_chain_tip(GetChainTipRequest {})
                    .await?;
                tracing::info!(
                    "Verified existence of {}",
                    validator_service_name
                );
                return Ok(ProtoSupport {
                    block_producer: false,
                    miner: false,
                    wallet: false,
                });
            }
        }

        tracing::info!("Verified existence of {}", validator_service_name);

        // The block producer, mining and wallet services are optional.
        let has_block_producer_service =
            Self::check_status_serving(&client, block_producer_service_name)
                .await?;
        let has_mining_service =
            Self::check_status_serving(&client, mining_service_name).await?;
        let has_wallet_service =
            Self::check_status_serving(&client, wallet_service_name).await?;

        tracing::info!(
            %has_block_producer_service,
            %has_mining_service,
            %has_wallet_service,
            "Checked existence of {}, {}, {}",
            block_producer_service_name,
            mining_service_name,
            wallet_service_name,
        );
        let res = ProtoSupport {
            block_producer: has_block_producer_service,
            miner: has_mining_service,
            wallet: has_wallet_service,
        };
        Ok(res)
    }

    fn new_mainchain_clients(
        runtime: &tokio::runtime::Runtime,
        url: &url::Url,
        transport: MainchainTransport,
        client_config: connectrpc::client::ClientConfig,
    ) -> Result<MainchainClients, Error> {
        let ProtoSupport {
            block_producer,
            miner,
            wallet,
        } = runtime
            .block_on(Self::check_proto_support(
                transport.clone(),
                client_config.clone(),
            ))
            .map_err(|err| Error::VerifyMainchainServices {
                url: Box::new(url.to_owned()),
                source: Box::new(err),
            })?;
        let mining_client = if miner {
            Some(mainchain::MiningClient::new(
                transport.clone(),
                client_config.clone(),
            ))
        } else {
            None
        };
        let wallet_client = if wallet {
            Some(mainchain::WalletClient::new(
                transport.clone(),
                client_config.clone(),
            ))
        } else {
            None
        };
        let block_producer_client = if block_producer {
            Some(mainchain::BlockProducerClient::new(
                transport.clone(),
                client_config.clone(),
            ))
        } else {
            None
        };
        let validator_client =
            mainchain::ValidatorClient::new(transport, client_config);
        Ok(MainchainClients {
            block_producer: block_producer_client,
            mining: mining_client,
            validator: validator_client,
            wallet: wallet_client,
        })
    }

    pub fn new(
        config: Config,
        fatal_error_tx: FatalErrorTx,
    ) -> Result<Self, Error> {
        let mut rng = rand::rng();
        // Node launches some tokio tasks for p2p networking, that is why we need a tokio runtime
        // here.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;

        let wallet = Wallet::new(&config.wallet_dir.join("wallet.mdb"))?;
        if let Some(seed_phrase_path) = &config.mnemonic_seed_phrase_path {
            let mnemonic = std::fs::read_to_string(seed_phrase_path)?;
            let () = wallet.set_seed_from_mnemonic(mnemonic.as_str())?;
        }

        tracing::info!(
            "Connecting to mainchain at {}",
            config.mainchain_grpc_url
        );
        let rt_guard = runtime.enter();
        let (transport, client_config) = mainchain_client_config(&config)?;
        let mainchain_clients = Self::new_mainchain_clients(
            &runtime,
            &config.mainchain_grpc_url,
            transport,
            client_config,
        )?;
        let miner = mainchain_clients
            .wallet
            .clone()
            .map(|wallet| {
                Miner::new(
                    mainchain_clients.validator.clone(),
                    mainchain_clients.mining.clone(),
                    wallet,
                )
            })
            .transpose()?;
        let local_pool = LocalPoolHandle::new(1);

        tracing::debug!("Instantiating node struct");
        let node = Node::new(
            thunder::node::Config {
                add_peers: config.add_peers,
                bind_addr: config.net_addr,
                datadir: config.datadir,
                magic_bytes_override: config.network_magic_override,
                network: config.network,
                server_names: config.server_names,
            },
            mainchain_clients.validator,
            mainchain_clients.block_producer,
            &mut rng,
            &runtime,
            fatal_error_tx.clone(),
        )?;
        let utxos = {
            let mut utxos = wallet.get_utxos()?;
            let transactions = node.get_all_transactions()?;
            for transaction in &transactions {
                for (outpoint, _) in &transaction.transaction.inputs {
                    utxos.remove(outpoint);
                }
            }
            Arc::new(RwLock::new(utxos))
        };
        let node = Arc::new(node);
        let miner = miner.map(|miner| Arc::new(TokioRwLock::new(miner)));
        let task = Self::spawn_task(
            node.clone(),
            utxos.clone(),
            wallet.clone(),
            fatal_error_tx,
        );
        drop(rt_guard);
        Ok(Self {
            node,
            wallet,
            miner,
            utxos,
            task: Arc::new(task),
            transaction: Arc::new(RwLock::new(Transaction {
                inputs: vec![].into(),
                proof: Proof::default(),
                outputs: vec![].into(),
            })),
            runtime: Arc::new(runtime),
            local_pool,
        })
    }

    /// Update utxos & wallet
    fn update(&self) -> Result<(), Error> {
        update(self.node.as_ref(), &mut self.utxos.write(), &self.wallet)
    }

    /// Regenerate proofs and submit transaction
    pub fn submit_transaction<Tx>(&self, tx: Tx) -> Result<(), Error>
    where
        Tx: BorrowMut<thunder::types::AuthorizedTransaction>,
    {
        self.node.submit_transaction(tx)?;
        let () = self.update()?;
        Ok(())
    }

    pub fn sign_and_send(&self, tx: Transaction) -> Result<(), Error> {
        let authorized_transaction = self.wallet.authorize(rand::rng(), tx)?;
        self.submit_transaction(authorized_transaction)
    }

    pub async fn get_new_main_address(
        &self,
    ) -> Result<bitcoin::Address<bitcoin::address::NetworkChecked>, Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let mut miner_write = miner.write().await;
        let cusf_mainchain = &mut miner_write.cusf_mainchain;
        let mainchain_info = cusf_mainchain.get_chain_info().await?;
        let cusf_mainchain_wallet = &mut miner_write.cusf_mainchain_wallet;
        let res = cusf_mainchain_wallet
            .create_new_address()
            .await?
            .require_network(mainchain_info.network)
            .unwrap();
        drop(miner_write);
        Ok(res)
    }

    pub fn get_new_main_address_blocking(
        &self,
    ) -> Result<bitcoin::Address<bitcoin::address::NetworkChecked>, Error> {
        self.runtime.block_on(self.get_new_main_address())
    }

    const EMPTY_BLOCK_BMM_BRIBE: bitcoin::Amount =
        bitcoin::Amount::from_sat(1000);

    /// Assemble a block to blind merge mine, without requesting BMM for it
    async fn build_block_template(
        &self,
        fee: Option<bitcoin::Amount>,
    ) -> Result<BlockTemplate, Error> {
        let prev_main_hash = self
            .node
            .with_cusf_mainchain(|cusf_mainchain| cusf_mainchain.clone())
            .get_chain_tip()
            .await?
            .block_hash;
        let tip_hash = self.node.try_get_best_hash()?;
        // If `prev_side_hash` is not the best tip to mine on, then mine an
        // empty block.
        // This is a temporary fix, ideally we always choose the best tip to
        // mine on
        let prev_side_hash = if let Some(tip_hash) = tip_hash {
            let tip_header = self.node.get_header(tip_hash)?;
            let archive = self.node.archive();
            let prev_main_hash_header_in_archive = {
                let rotxn =
                    self.node.env().read_txn().map_err(node::Error::from)?;
                archive
                    .try_get_main_header_info(&rotxn, prev_main_hash.as_ref())
                    .map_err(node::Error::from)?
                    .is_some()
            };
            if !prev_main_hash_header_in_archive {
                // Request mainchain header info
                if !self
                    .node
                    .request_mainchain_ancestor_infos(prev_main_hash)
                    .await?
                {
                    return Err(Error::RequestMainchainAncestorInfos {
                        block_hash: prev_main_hash,
                    });
                }
            }
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let last_common_main_ancestor = archive
                .last_common_main_ancestor(
                    &rotxn,
                    prev_main_hash.get(),
                    tip_header.prev_main_hash,
                )
                .map_err(node::Error::from)?;
            if last_common_main_ancestor == tip_header.prev_main_hash {
                Some(tip_hash)
            } else {
                // Find a tip to mine on
                archive
                    .ancestor_headers(&rotxn, tip_hash)
                    .find_map(|(block_hash, header)| {
                        if header.prev_main_hash == last_common_main_ancestor {
                            Ok(None)
                        } else if archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            last_common_main_ancestor,
                        )? {
                            Ok(Some(block_hash))
                        } else {
                            Ok(None)
                        }
                    })
                    .map_err(node::Error::from)?
            }
        } else {
            None
        };
        let (bribe, header, body, fees) = if prev_side_hash == tip_hash {
            const NUM_TRANSACTIONS: usize = 1000;
            let (txs, tx_fees) =
                self.node.get_transactions(NUM_TRANSACTIONS)?;
            let coinbase = {
                let outputs = match tx_fees {
                    bitcoin::Amount::ZERO => Vec::new(),
                    // A template is built on every poll and mostly thrown
                    // away, so it must not derive an address each time.
                    _ => vec![types::Output {
                        address: self.wallet.get_or_generate_last_address()?,
                        content: types::OutputContent::Value(tx_fees),
                    }],
                };
                Coinbase {
                    memo: Vec::new(),
                    outputs: outputs.into(),
                }
            };
            let mut authorizations = {
                let capacity =
                    txs.iter().map(|tx| tx.authorizations.len()).sum();
                Vec::with_capacity(capacity)
            };
            let mut filled_txs = Vec::with_capacity(txs.len());
            for tx in txs {
                let AuthorizedTransaction {
                    transaction,
                    authorizations: tx_authorizations,
                } = tx;
                authorizations.extend(tx_authorizations);
                filled_txs.push(transaction);
            }
            let merkle_root = types::Body::compute_merkle_root(
                &coinbase,
                &filled_txs,
                &authorizations,
            )?;
            let roots = self.compute_roots(
                prev_main_hash.get(),
                prev_side_hash,
                &coinbase,
                &mut filled_txs,
                merkle_root,
            )?;
            let transactions =
                filled_txs.into_iter().map(|tx| tx.transaction).collect();
            let body = types::Body {
                coinbase,
                transactions,
                authorizations,
            };
            let header = types::Header {
                merkle_root,
                roots,
                prev_side_hash,
                prev_main_hash: prev_main_hash.get(),
            };
            let bribe = fee.unwrap_or_else(|| {
                if tx_fees > bitcoin::Amount::ZERO {
                    tx_fees
                } else {
                    Self::EMPTY_BLOCK_BMM_BRIBE
                }
            });
            (bribe, header, body, tx_fees)
        } else {
            let coinbase = Default::default();
            let mut txs: Vec<FilledTransaction> = Vec::new();
            let merkle_root =
                types::Body::compute_merkle_root(&coinbase, &txs, &[])?;
            let roots = self.compute_roots(
                prev_main_hash.get(),
                prev_side_hash,
                &coinbase,
                &mut txs,
                merkle_root,
            )?;
            let body = types::Body::new(Vec::new(), coinbase);
            let header = types::Header {
                merkle_root,
                roots,
                prev_side_hash,
                prev_main_hash: prev_main_hash.get(),
            };
            let bribe = Self::EMPTY_BLOCK_BMM_BRIBE;
            (bribe, header, body, bitcoin::Amount::ZERO)
        };
        Ok(BlockTemplate {
            bribe,
            header,
            body,
            fees,
        })
    }

    /// Compute the header roots for a block template: the accumulator
    /// after 2WPD events, the block's transactions, and withdrawal
    /// bundle construction.
    fn compute_roots(
        &self,
        prev_main_hash: bitcoin::BlockHash,
        prev_side_hash: Option<types::BlockHash>,
        coinbase: &Coinbase,
        filled_txs: &mut [FilledTransaction],
        merkle_root: types::MerkleRoot,
    ) -> Result<Vec<types::UtreexoNodeHash>, Error> {
        let coinbase_txid = Coinbase::compute_txid(
            &merkle_root,
            &prev_main_hash,
            prev_side_hash.as_ref(),
        );
        let two_way_peg_data =
            self.node.get_pending_two_way_peg_data(prev_main_hash)?;
        let (next_height, drop_due, tip_accumulator) = {
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let next_height = if let Some(prev_side_hash) = prev_side_hash {
                self.node
                    .archive()
                    .get_height(&rotxn, prev_side_hash)
                    .map_err(node::Error::from)?
                    + 1
            } else {
                0
            };
            let drop_due = self
                .node
                .state()
                .stale_pending_bundle_drop_due(&rotxn, next_height)
                .map_err(node::Error::from)?;
            let tip_accumulator = if let Some(prev_side_hash) = prev_side_hash {
                self.node
                    .archive()
                    .get_accumulator(&rotxn, prev_side_hash)
                    .map_err(node::Error::from)?
            } else {
                types::Accumulator::default()
            };
            (next_height, drop_due, tip_accumulator)
        };
        if two_way_peg_data.block_info.is_empty() && !drop_due {
            // Fast path: no 2WPD events and no stale-bundle drop, so
            // the post-events accumulator is the tip accumulator, and
            // tx proofs remain valid.
            let mut accumulator = tip_accumulator;
            let () = types::Body::modify_memforest(
                coinbase_txid,
                coinbase.outputs.as_slice(),
                filled_txs,
                &mut accumulator.0,
            )?;
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let construction_diff = self
                .node
                .state()
                .simulate_withdrawal_bundle_construction(
                    &rotxn,
                    next_height,
                    filled_txs,
                    coinbase,
                    coinbase_txid,
                )
                .map_err(node::Error::from)?;
            let () = accumulator.apply_diff(construction_diff)?;
            return Ok(accumulator.get_roots());
        }
        // Slow path: dry-run the full application in a scratch write
        // txn that is then aborted.
        let mut rwtxn = self
            .node
            .env()
            .write_txn()
            .map_err(|err| node::Error::DbEnv(err.into()))?;
        self.node
            .state()
            .connect_two_way_peg_data(&mut rwtxn, &two_way_peg_data)
            .map_err(node::Error::from)?;
        let mut accumulator = self
            .node
            .state()
            .get_accumulator(&rwtxn)
            .map_err(node::Error::from)?;
        // tx proofs were made against the pre-events accumulator;
        // regenerate them
        for tx in filled_txs.iter_mut() {
            self.node
                .state()
                .regenerate_proof(&rwtxn, &mut tx.transaction)
                .map_err(node::Error::from)?;
        }
        let () = types::Body::modify_memforest(
            coinbase_txid,
            coinbase.outputs.as_slice(),
            filled_txs,
            &mut accumulator.0,
        )?;
        let construction_diff = self
            .node
            .state()
            .simulate_withdrawal_bundle_construction(
                &rwtxn,
                next_height,
                filled_txs,
                coinbase,
                coinbase_txid,
            )
            .map_err(node::Error::from)?;
        let () = accumulator.apply_diff(construction_diff)?;
        rwtxn.abort();
        Ok(accumulator.get_roots())
    }

    /// Assemble a block to blind merge mine. The caller requests BMM for
    /// `header.hash()` itself, and submits the block via `connect_block` once
    /// its BMM request is included in a mainchain block.
    pub async fn get_block_template(&self) -> Result<BlockTemplate, Error> {
        self.build_block_template(None).await
    }

    /// Connect a block for which a BMM request was included in the specified
    /// mainchain block. Returns `true` if it was accepted as the new tip.
    pub async fn connect_block(
        &self,
        block: types::Block,
        main_block_hash: bitcoin::BlockHash,
    ) -> Result<bool, Error> {
        let types::Block { header, body } = block;
        let accepted = self
            .node
            .submit_block(main_block_hash, &header, &body)
            .await?;
        if accepted {
            let () = self.update()?;
        }
        Ok(accepted)
    }

    /// Attempt to mine a sidechain block
    pub async fn mine(
        &self,
        fee: Option<bitcoin::Amount>,
    ) -> Result<(), Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let BlockTemplate {
            bribe,
            header,
            body,
            ..
        } = self.build_block_template(fee).await?;
        let mut miner_write = miner.write().await;
        let bmm_txid = miner_write
            .attempt_bmm(bribe.to_sat(), 0, header, body)
            .await?;

        tracing::debug!(%bmm_txid, "mine: confirming BMM...");
        if let Some((main_hash, header, body)) =
            miner_write.confirm_bmm().await.inspect_err(|err| {
                tracing::error!("{:#}", thunder::util::ErrorChain::new(err))
            })?
        {
            tracing::debug!(
                %main_hash, side_hash = %header.hash(), "mine: confirmed BMM, submitting block",
            );
            match self
                .node
                .submit_block(main_hash, &header, &body)
                .await
                .inspect_err(|err| {
                    tracing::error!("{:#}", thunder::util::ErrorChain::new(err))
                })? {
                true => {
                    tracing::debug!(
                         %main_hash, "mine: BMM accepted as new tip",
                    );
                }
                false => {
                    tracing::warn!(
                        %main_hash, "mine: BMM not accepted as new tip",
                    );
                }
            }
        }

        drop(miner_write);
        let () = self.update()?;

        self.node
            .regenerate_proof(&mut self.transaction.write())
            .inspect_err(|err| {
                tracing::error!("mine: unable to regenerate proof: {err:#}");
            })?;
        Ok(())
    }

    pub async fn deposit(
        &self,
        address: Address,
        amount: bitcoin::Amount,
        fee: bitcoin::Amount,
    ) -> Result<bitcoin::Txid, Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let mut miner_write = miner.write().await;
        let txid = miner_write
            .cusf_mainchain_wallet
            .create_deposit_tx(address, amount.to_sat(), fee.to_sat())
            .await?;
        drop(miner_write);
        Ok(txid)
    }

    pub fn deposit_blocking(
        &self,
        address: Address,
        amount: bitcoin::Amount,
        fee: bitcoin::Amount,
    ) -> Result<bitcoin::Txid, Error> {
        self.runtime.block_on(self.deposit(address, amount, fee))
    }
}

impl Drop for App {
    // If only one reference exists (ie. within self), abort the wallet update
    // task. A dropped clone must not stop the task the other clones use.
    fn drop(&mut self) {
        // use `Arc::get_mut` since `Arc::into_inner` requires ownership of the
        // Arc, and cloning would increase the reference count
        if let Some(task) = Arc::get_mut(&mut self.task) {
            task.abort()
        }
    }
}
