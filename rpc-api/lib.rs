//! RPC API

/// Exported for convenience
pub use typewit;

mod schema;

pub mod open_api {
    use jsonrpsee::{core::RpcResult, proc_macros::rpc};
    use l2l_openapi::open_api;

    use crate::schema;

    #[open_api]
    #[rpc(client, server)]
    pub trait Rpc {
        /// Get OpenAPI schema
        #[open_api_method(output_schema(PartialSchema = "schema::OpenApi"))]
        #[method(name = "openapi_schema")]
        async fn openapi_schema(&self) -> RpcResult<utoipa::openapi::OpenApi>;
    }
}

pub mod node {
    use std::{collections::HashSet, net::SocketAddr};

    use jsonrpsee::{core::RpcResult, proc_macros::rpc};
    use l2l_openapi::open_api;
    use serde::{Deserialize, Serialize};
    use thunder_types::{
        Address, Authorization, Authorized, Block, BlockHash, Body, Header,
        InPoint, M6id, MerkleRoot, NonZeroBitcoinBlockHash, OutPoint, Output,
        OutputContent, PointedOutput, SpentOutput, Transaction, Txid,
        WithdrawalBundle, WithdrawalBundleStatus,
        net::{Peer, PeerAddress, PeerConnectionStatus},
        state::WithdrawalBundleInfo,
    };
    use typewit::const_marker::Bool;
    use utoipa::ToSchema;

    use crate::{open_api, schema};

    #[open_api]
    #[rpc(client, server, server_bounds(Self: open_api::RpcServer))]
    pub trait PrivateRpc {
        /// Connect to a peer
        #[method(name = "connect_peer")]
        async fn connect_peer(&self, addr: PeerAddress) -> RpcResult<()>;

        /// Disconnect an active peer connection without modifying `known_peers`
        /// or `verified_reachable_peers`. Returns `true` if a connection was
        /// terminated.
        #[method(name = "disconnect_peer")]
        async fn disconnect_peer(
            &self,
            #[open_api_method_arg(schema(
                PartialSchema = "schema::SocketAddr"
            ))]
            addr: SocketAddr,
        ) -> RpcResult<bool>;

        /// Delete peer from known_peers DB.
        /// Connections to the peer are not terminated.
        #[method(name = "forget_peer")]
        async fn forget_peer(&self, addr: PeerAddress) -> RpcResult<()>;

        /// Invalidate a block, potentially re-orging to a valid ancestor of
        /// the current tip.
        #[method(name = "invalidate_block")]
        async fn invalidate_block(
            &self,
            block_hash: BlockHash,
        ) -> RpcResult<()>;

        /// Remove a tx from the mempool
        #[method(name = "remove_from_mempool")]
        async fn remove_from_mempool(&self, txid: Txid) -> RpcResult<()>;

        /// Stop the node
        #[method(name = "stop")]
        async fn stop(&self);
    }

    #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
    pub struct TransactionVerbose {
        #[serde(flatten)]
        pub tx: Transaction,
        #[serde(with = "const_hex")]
        pub canonical_bytes: Vec<u8>,
    }

    pub mod get_block {
        use jsonrpsee::{core::RpcResult, proc_macros::rpc};
        use serde::{Deserialize, Serialize, de::DeserializeOwned};
        use thunder_types::{Authorization, Coinbase, Header};
        use utoipa::ToSchema;

        use crate::node::TransactionVerbose;

        #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
        pub struct BodyVerbose {
            pub coinbase: Coinbase,
            pub transactions: Vec<TransactionVerbose>,
            pub authorizations: Vec<Authorization>,
        }

        #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
        pub struct BlockVerbose {
            pub header: Header,
            pub body: BodyVerbose,
        }

        pub mod verbosity {
            use serde::{Serialize, de::DeserializeOwned};
            use thunder_types::Block;
            use typewit::const_marker::Bool;

            use crate::node::get_block::BlockVerbose;

            mod private {
                pub trait Sealed {}
            }

            pub trait Verbosity: Serialize + private::Sealed {
                type Response: DeserializeOwned + Serialize;
            }

            impl<const B: bool> private::Sealed for Bool<B> {}

            impl Verbosity for Bool<true> {
                type Response = BlockVerbose;
            }

            impl Verbosity for Bool<false> {
                type Response = Block;
            }

            impl private::Sealed for Option<Bool<false>> {}

            impl Verbosity for Option<Bool<false>> {
                type Response = <Bool<false> as Verbosity>::Response;
            }
        }
        pub use verbosity::Verbosity;

        #[rpc(client, server, server_bounds(
            V: DeserializeOwned + Verbosity,
            <V as Verbosity>::Response: Clone + 'static,
        ))]
        pub trait Rpc<V>
        where
            V: Verbosity,
        {
            /// Get the block with specified block hash, if it exists
            #[method(name = "get_block")]
            async fn get_block(
                &self,
                block_hash: thunder_types::BlockHash,
                verbose: V,
            ) -> RpcResult<Option<V::Response>>;
        }

        pub mod untyped {
            use jsonrpsee::{
                core::{RpcResult, async_trait},
                proc_macros::rpc,
            };
            use l2l_openapi::open_api;
            use serde::Serialize;
            use thunder_types::{
                Address, Authorization, Block, BlockHash, Body, Coinbase,
                CoinbaseTxid, Header, M6id, MerkleRoot, Output, OutputContent,
                Transaction, Txid, transaction::Outputs,
            };
            use typewit::const_marker::Bool;
            use utoipa::ToSchema;

            use crate::{
                node::{
                    TransactionVerbose,
                    get_block::{
                        BlockVerbose, BodyVerbose, RpcServer as GetBlock,
                    },
                },
                schema,
            };

            mod private {
                pub trait Sealed {}
            }

            impl<S> private::Sealed for S where
                S: GetBlock<Bool<false>> + GetBlock<Bool<true>>
            {
            }

            #[derive(Clone, Serialize, ToSchema)]
            #[serde(untagged)]
            pub enum Response {
                NonVerbose(Block),
                Verbose(BlockVerbose),
            }

            /// This trait exists only as a bound, and should not be implemented
            /// manually
            #[open_api(ref_schemas[
                Address, Authorization, Block, BlockHash, BlockVerbose, Body,
                BodyVerbose, Coinbase, CoinbaseTxid, Header, M6id, MerkleRoot,
                Output, OutputContent, Outputs, Transaction,
                TransactionVerbose, Txid, schema::BitcoinAddr,
                schema::BitcoinBlockHash, schema::BitcoinOutPoint,
                schema::UtreexoNodeHash, schema::UtreexoProof,
            ])]
            #[rpc(server, server_bounds(Self: private::Sealed))]
            pub trait Rpc {
                /// Get the block with specified block hash, if it exists
                #[method(name = "get_block")]
                async fn get_block(
                    &self,
                    block_hash: thunder_types::BlockHash,
                    verbose: Option<bool>,
                ) -> RpcResult<Option<Response>>;
            }

            #[async_trait]
            impl<S> RpcServer for S
            where
                S: GetBlock<Bool<false>> + GetBlock<Bool<true>>,
            {
                async fn get_block(
                    &self,
                    block_hash: thunder_types::BlockHash,
                    verbose: Option<bool>,
                ) -> RpcResult<Option<Response>> {
                    match verbose {
                        Some(true) => {
                            <Self as GetBlock<Bool<true>>>::get_block(
                                self,
                                block_hash,
                                Bool::<true>,
                            )
                            .await
                            .map(|res| res.map(Response::Verbose))
                        }
                        Some(false) | None => {
                            <Self as GetBlock<Bool<false>>>::get_block(
                                self,
                                block_hash,
                                Bool::<false>,
                            )
                            .await
                            .map(|res| res.map(Response::NonVerbose))
                        }
                    }
                }
            }
        }
        pub use untyped::RpcDoc;
    }

    #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
    pub struct GetTransactionResponse {
        pub tx: Transaction,
        /// Block hash, if in the active chain
        pub block_hash: Option<BlockHash>,
    }

    #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
    pub struct GetWithdrawalBundleResponse {
        pub info: WithdrawalBundleInfo,
        pub status: WithdrawalBundleStatus,
    }

    #[open_api(
        merge_apis[get_block::RpcDoc],
        ref_schemas[
            Address, Authorization, BlockHash, Body, Header, InPoint, M6id,
            MerkleRoot, OutPoint, Output, OutputContent, PeerConnectionStatus,
            SpentOutput, Transaction, Txid, WithdrawalBundle,
            WithdrawalBundleInfo, WithdrawalBundleStatus, schema::BitcoinAddr,
            schema::BitcoinBlockHash, schema::BitcoinOutPoint,
            schema::BitcoinTransaction, schema::SocketAddr,
            schema::UtreexoNodeHash, schema::UtreexoProof,
        ],
    )]
    #[rpc(
        client,
        client_bounds(
            Self:
                get_block::RpcClient<Bool<false>>
                + get_block::RpcClient<Bool<true>>
        ),
        server,
        server_bounds(
            Self: open_api::RpcServer + get_block::untyped::RpcServer,
        ),
    )]
    pub trait Rpc {
        /// Connect a block template for which a BMM request was included in the
        /// specified mainchain block. Returns `true` if it was accepted as the new
        /// tip.
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "connect_block")]
        async fn connect_block(
            &self,
            block: Block,
            #[open_api_method_arg(schema(
                PartialSchema = "schema::BitcoinBlockHash"
            ))]
            main_block_hash: bitcoin::BlockHash,
        ) -> RpcResult<bool>;

        /// Get the block hash at the specified height in the active chain,
        /// if it exists
        #[open_api_method(output_schema(
            PartialSchema = "schema::Optional<thunder_types::BlockHash>"
        ))]
        #[method(name = "get_block_hash")]
        async fn get_block_hash(
            &self,
            height: u32,
        ) -> RpcResult<Option<thunder_types::BlockHash>>;

        /// Get mainchain blocks that commit to a specified block hash
        #[open_api_method(output_schema(
            PartialSchema = "schema::BitcoinBlockHash"
        ))]
        #[method(name = "get_bmm_inclusions")]
        async fn get_bmm_inclusions(
            &self,
            block_hash: thunder_types::BlockHash,
        ) -> RpcResult<Vec<bitcoin::BlockHash>>;

        /// Get the best mainchain block hash known by Thunder
        #[open_api_method(output_schema(
            PartialSchema = "schema::Optional<schema::BitcoinBlockHash>"
        ))]
        #[method(name = "get_best_mainchain_block_hash")]
        async fn get_best_mainchain_block_hash(
            &self,
        ) -> RpcResult<Option<bitcoin::BlockHash>>;

        /// Get the best sidechain block hash known by Thunder
        #[open_api_method(output_schema(
            PartialSchema = "schema::Optional<thunder_types::BlockHash>"
        ))]
        #[method(name = "get_best_sidechain_block_hash")]
        async fn get_best_sidechain_block_hash(
            &self,
        ) -> RpcResult<Option<thunder_types::BlockHash>>;

        /// Get stxos for addresses
        #[method(name = "get_stxos")]
        async fn get_stxos(
            &self,
            addresses: HashSet<Address>,
        ) -> RpcResult<Vec<PointedOutput<SpentOutput>>>;

        /// Get the synced mainchain tip block hash, if mainchain sync has
        /// completed
        #[open_api_method(output_schema(
            PartialSchema = "schema::Optional<schema::BitcoinBlockHash>"
        ))]
        #[method(name = "get_synced_mainchain_tip")]
        async fn get_synced_mainchain_tip(
            &self,
        ) -> RpcResult<Option<NonZeroBitcoinBlockHash>>;

        /// Get transaction by txid
        #[method(name = "get_transaction")]
        async fn get_transaction(
            &self,
            txid: Txid,
        ) -> RpcResult<Option<GetTransactionResponse>>;

        /// Get utxos for addresses
        #[method(name = "get_utxos")]
        async fn get_utxos(
            &self,
            addresses: HashSet<Address>,
        ) -> RpcResult<Vec<PointedOutput>>;

        /// Get withdrawal bundle by M6id
        #[method(name = "get_withdrawal_bundle")]
        async fn get_withdrawal_bundle(
            &self,
            m6id: M6id,
        ) -> RpcResult<Option<GetWithdrawalBundleResponse>>;

        /// Get the current block count
        #[method(name = "getblockcount")]
        async fn getblockcount(&self) -> RpcResult<u32>;

        /// Get the height of the latest failed withdrawal bundle
        #[method(name = "latest_failed_withdrawal_bundle_height")]
        async fn latest_failed_withdrawal_bundle_height(
            &self,
        ) -> RpcResult<Option<u32>>;

        /// List peers
        #[method(name = "list_peers")]
        async fn list_peers(&self) -> RpcResult<Vec<Peer>>;

        /// List all UTXOs
        #[method(name = "list_utxos")]
        async fn list_utxos(&self) -> RpcResult<Vec<PointedOutput>>;

        /// Get pending withdrawal bundle
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "pending_withdrawal_bundle")]
        async fn pending_withdrawal_bundle(
            &self,
        ) -> RpcResult<Option<WithdrawalBundle>>;

        /// Get total sidechain wealth
        #[method(name = "sidechain_wealth")]
        async fn sidechain_wealth_sats(&self) -> RpcResult<u64>;

        /// Verify and broadcast a transaction
        #[method(name = "submit_transaction")]
        async fn submit_transaction(
            &self,
            transaction: Authorized<Transaction>,
        ) -> RpcResult<Txid>;
    }
}

pub mod wallet {
    use jsonrpsee::{core::RpcResult, proc_macros::rpc};
    use l2l_openapi::open_api;
    use serde::{Deserialize, Serialize};
    use thunder_types::{
        Address, Authorization, Authorized, Block, BlockHash, Body, Coinbase,
        CoinbaseTxid, Header, M6id, MerkleRoot, OutPoint, Output,
        OutputContent, PointedOutput, Transaction, Txid,
        transaction::Outputs,
        wallet::{Balance, TransferDests},
    };
    use utoipa::ToSchema;

    use crate::{open_api, schema};

    #[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
    pub struct GetBlockTemplateResponse {
        /// Block hash to commit to in a BMM request
        pub critical_hash: BlockHash,
        /// Block to pass to `connect_block` once its BMM request is included in a
        /// mainchain block
        pub block: Block,
        /// Fees collected by the transactions in the block, in sats
        pub fees_sats: u64,
    }

    #[open_api(ref_schemas[
        Address, Authorization, Block, BlockHash, Body, Coinbase, CoinbaseTxid,
        Header, M6id, MerkleRoot, OutPoint, Output, OutputContent, Outputs,
        Transaction, Txid, schema::BitcoinAddr, schema::BitcoinBlockHash,
        schema::BitcoinOutPoint, schema::UtreexoNodeHash, schema::UtreexoProof,
    ])]
    #[rpc(client, server, server_bounds(Self: open_api::RpcServer))]
    pub trait Rpc {
        /// Get balance in sats
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "balance")]
        async fn balance(&self) -> RpcResult<Balance>;

        /// Deposit to address
        #[open_api_method(output_schema(
            PartialSchema = "schema::BitcoinTxid"
        ))]
        #[method(name = "create_deposit")]
        async fn create_deposit(
            &self,
            address: Address,
            value_sats: u64,
            fee_sats: u64,
        ) -> RpcResult<bitcoin::Txid>;

        /// Create a tx that transfers funds to the specified address
        #[method(name = "create_transfer")]
        async fn create_transfer(
            &self,
            dest: Address,
            value_sats: u64,
            fee_sats: u64,
        ) -> RpcResult<Txid>;

        /// Create a tx that transfers funds to each address in `dests`,
        /// which maps an address to a value in sats.
        #[method(name = "create_transfer_many")]
        async fn create_transfer_many(
            &self,
            dests: TransferDests,
            fee_sats: u64,
        ) -> RpcResult<Txid>;

        /// Creates a tx that initiates a withdrawal to the specified mainchain
        /// address
        #[method(name = "create_withdrawal")]
        async fn create_withdrawal(
            &self,
            #[open_api_method_arg(schema(
                PartialSchema = "schema::BitcoinAddr"
            ))]
            mainchain_address: bitcoin::Address<
                bitcoin::address::NetworkUnchecked,
            >,
            amount_sats: u64,
            fee_sats: u64,
            mainchain_fee_sats: u64,
        ) -> RpcResult<Txid>;

        /// Format a deposit address
        #[method(name = "format_deposit_address")]
        async fn format_deposit_address(
            &self,
            address: Address,
        ) -> RpcResult<String>;

        /// Generate a mnemonic seed phrase
        #[method(name = "generate_mnemonic")]
        async fn generate_mnemonic(&self) -> RpcResult<String>;

        /// Assemble a block to blind merge mine, without requesting BMM for it.
        /// The caller requests BMM for `critical_hash` itself, then passes the
        /// block back to `connect_block`.
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "get_block_template")]
        async fn get_block_template(
            &self,
        ) -> RpcResult<GetBlockTemplateResponse>;

        /// Get a new address
        #[method(name = "get_new_address")]
        async fn get_new_address(&self) -> RpcResult<Address>;

        /// Get wallet addresses, sorted by base58 encoding
        #[method(name = "get_wallet_addresses")]
        async fn get_wallet_addresses(&self) -> RpcResult<Vec<Address>>;

        /// Get wallet UTXOs
        #[method(name = "get_wallet_utxos")]
        async fn get_wallet_utxos(&self) -> RpcResult<Vec<PointedOutput>>;

        /// Attempt to mine a sidechain block
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "mine")]
        async fn mine(&self, fee: Option<u64>) -> RpcResult<()>;

        /// Set the wallet seed from a mnemonic seed phrase
        #[open_api_method(output_schema(ToSchema))]
        #[method(name = "set_seed_from_mnemonic")]
        async fn set_seed_from_mnemonic(
            &self,
            mnemonic: String,
        ) -> RpcResult<()>;

        /// Sign a transaction, and optionally broadcast it.
        #[method(name = "sign_transaction")]
        async fn sign_transaction(
            &self,
            transaction: Transaction,
            broadcast: Option<bool>,
        ) -> RpcResult<Authorized<Transaction>>;
    }
}

#[cfg(test)]
mod test;
