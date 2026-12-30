use std::{collections::HashSet, net::Ipv4Addr};

use bitcoin::hashes::Hash as _;
use error_fatality::Fatality as _;
use jsonrpsee::client_transport::ws::Uri;

use crate::{
    archive::side_tips::BmmCommitment,
    node::{
        Config, Node,
        error::net_task::Error,
        net_task::{NetTask, NetTaskContext},
    },
    state,
    types::{
        Body, Coinbase, Header, MerkleRoot, Network, NonZeroBitcoinBlockHash,
        proto::mainchain::{
            BlockHeaderInfo, BlockInfo, Event as MainchainBlockEvent,
            ValidatorClient,
        },
    },
};

#[test]
fn an_invalid_best_side_tip_does_not_stop_the_net_task() -> anyhow::Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(async {
        let temp_dir = temp_dir::TempDir::new()?;
        let uri = Uri::from_static("http://127.0.0.1:1");
        let transport =
            connectrpc::client::Http2Connection::lazy_plaintext(uri.clone())
                .shared(256);
        let client_config = connectrpc::client::ClientConfig::new(uri)
            .with_protocol(connectrpc::Protocol::Grpc);
        let (fatal_error_tx, _fatal_error_rx) =
            futures::channel::mpsc::unbounded();
        let node = Node::new(
            Config {
                datadir: temp_dir.path().to_owned(),
                bind_addr: (Ipv4Addr::LOCALHOST, 0).into(),
                magic_bytes_override: None,
                network: Network::Regtest,
                add_peers: HashSet::new(),
                server_names: HashSet::new(),
            },
            ValidatorClient::new(transport, client_config),
            None,
            &mut rand::rng(),
            &runtime,
            fatal_error_tx,
        )?;
        node.task_handles.net.task.abort();
        while !node.task_handles.net.task.is_finished() {
            tokio::task::yield_now().await;
        }
        let main_parent = BlockHeaderInfo {
            block_hash: NonZeroBitcoinBlockHash::new(
                bitcoin::BlockHash::from_byte_array([2; 32]),
            )
            .unwrap(),
            prev_block_hash: bitcoin::BlockHash::all_zeros(),
            height: 0,
            work: bitcoin::Target::MAX.to_work(),
        };
        let main_header = BlockHeaderInfo {
            block_hash: NonZeroBitcoinBlockHash::new(
                bitcoin::BlockHash::from_byte_array([1; 32]),
            )
            .unwrap(),
            prev_block_hash: main_parent.block_hash.get(),
            height: main_parent.height + 1,
            work: bitcoin::Target::MAX.to_work(),
        };
        let header = Header {
            merkle_root: MerkleRoot::from([7; 32]),
            prev_side_hash: None,
            prev_main_hash: main_parent.block_hash.get(),
            roots: Vec::new(),
        };
        let block_hash = header.hash();
        let body = Body {
            coinbase: Coinbase::default(),
            transactions: Vec::new(),
            authorizations: Vec::new(),
        };
        let mut rwtxn = node.env.write_txn()?;
        // Mainchain headers and block infos, including the BMM
        // commitment, MUST be stored before the sidechain header,
        // as required by `Archive::put_header`
        node.archive
            .put_main_header_info(&mut rwtxn, &main_parent)?;
        node.archive.put_main_block_info(
            &mut rwtxn,
            main_parent.block_hash,
            &BlockInfo::default(),
        )?;
        node.archive
            .put_main_header_info(&mut rwtxn, &main_header)?;
        node.archive.put_main_block_info(
            &mut rwtxn,
            main_header.block_hash,
            &BlockInfo {
                bmm_commitment: Some(block_hash),
                events: Vec::new(),
            },
        )?;
        node.archive.put_header(&mut rwtxn, &header)?;
        node.archive.side_tips().connect_mainchain_tip(
            &mut rwtxn,
            main_parent,
            None,
        )?;
        node.archive.side_tips().connect_mainchain_tip(
            &mut rwtxn,
            main_header,
            Some(BmmCommitment {
                sidechain_block_hash: block_hash,
                sidechain_header_data: (&header).into(),
            }),
        )?;
        node.archive.put_body(&mut rwtxn, block_hash, &body)?;
        rwtxn.commit()?;
        let ctxt = NetTaskContext {
            env: node.env.clone(),
            archive: node.archive.clone(),
            mempool: node.mempool.clone(),
            net: node.net.clone(),
            state: node.state.clone(),
        };
        for _ in 0..2 {
            NetTask::handle_mainchain_block_event(
                &ctxt,
                MainchainBlockEvent::DisconnectBlock {
                    block_hash: main_header.block_hash.get(),
                },
            )?;
        }
        let rotxn = node.env.read_txn()?;
        assert!(node.archive.try_get_body(&rotxn, block_hash)?.is_none());
        assert!(node.state.try_get_tip(&rotxn)?.is_none());
        Ok(())
    })
}

// a peer's invalid block (value out > value in) must not be fatal
#[test]
fn invalid_peer_block_is_not_fatal() {
    let err = Error::State(state::Error::NotEnoughValueIn);
    assert!(!err.is_fatal());
}

// local infrastructure errors stay fatal
#[test]
fn infrastructure_error_is_fatal() {
    assert!(Error::PeerInfoRxClosed.is_fatal());
}
