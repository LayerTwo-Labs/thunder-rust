//! The discoverer learns about `initial_peer` in the introducer's initial
//! `GetPeers` reply and about `late_peer` in a subsequent announcement, then
//! restarts without the introducer to verify that it reconnects to both from
//! `verified_peers` and discovers `inbound_peer` (which only dialed outbound
//! and announced listening).

use std::{net::SocketAddr, time::Duration};

use anyhow::Context as _;
use bip300301_enforcer_integration_tests::{
    setup::Sidechain as _,
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use thunder::types::net::PeerConnectionStatus;
use thunder_app_rpc_api::node::{PrivateRpcClient as _, RpcClient as _};
use tokio::time::{sleep, timeout};
use tracing::Instrument as _;

use crate::{
    ibd::{self, ThunderNodes},
    setup::{Init, PostSetup},
    util::BinPaths,
};

const POLL_INTERVAL: Duration = Duration::from_millis(200);
const TIMEOUT: Duration = Duration::from_secs(60);

fn is_connected_status(status: PeerConnectionStatus) -> bool {
    match status {
        PeerConnectionStatus::Connected => true,
        PeerConnectionStatus::Connecting => false,
    }
}

async fn is_connected_to(
    node: &PostSetup,
    peer: &PostSetup,
) -> anyhow::Result<bool> {
    let addr = SocketAddr::from(peer.net_addr());
    Ok(node
        .rpc_client
        .list_peers()
        .await?
        .iter()
        .any(|p| p.address == addr && is_connected_status(p.status)))
}

async fn wait_for_connection(
    node: &PostSetup,
    peer: &PostSetup,
) -> anyhow::Result<()> {
    let peer_addr = SocketAddr::from(peer.net_addr());
    timeout(TIMEOUT, async {
        loop {
            if is_connected_to(node, peer).await?
                && is_connected_to(peer, node).await?
            {
                return anyhow::Ok(());
            }
            sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .with_context(|| {
        format!("node ({}) did not connect to {peer_addr}", node.net_addr())
    })??;
    Ok(())
}

async fn wait_for_disconnection(
    node: &PostSetup,
    peer_addr: SocketAddr,
) -> anyhow::Result<()> {
    timeout(TIMEOUT, async {
        loop {
            let peers = node.rpc_client.list_peers().await?;
            if !peers.iter().any(|p| p.address == peer_addr) {
                return anyhow::Ok(());
            }
            sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .with_context(|| {
        format!(
            "node ({}) still lists disconnected peer {peer_addr}",
            node.net_addr()
        )
    })??;
    Ok(())
}

async fn wait_for_discovery(
    discoverer: &PostSetup,
    introducer: &PostSetup,
    target: &PostSetup,
) -> anyhow::Result<()> {
    let introducer_addr = SocketAddr::from(introducer.net_addr());
    let target_addr = SocketAddr::from(target.net_addr());
    timeout(TIMEOUT, async {
        loop {
            let peers = discoverer.rpc_client.list_peers().await?;
            anyhow::ensure!(
                peers.iter().any(|p| p.address == introducer_addr),
                "discoverer lost its connection to introducer before discovery"
            );
            if peers
                .iter()
                .any(|p| p.address == target_addr && is_connected_status(p.status))
                && is_connected_to(target, discoverer).await?
            {
                return anyhow::Ok(());
            }
            sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .with_context(|| {
        format!(
            "discoverer ({}) did not discover {target_addr} via introducer ({introducer_addr})",
            discoverer.net_addr()
        )
    })??;
    anyhow::ensure!(
        is_connected_to(discoverer, introducer).await?
            && is_connected_to(introducer, target).await?
    );
    Ok(())
}

async fn peer_exchange_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let (
        mut enforcer,
        ThunderNodes {
            sender: initial_peer,
            syncer: introducer,
        },
    ) = ibd::setup(bin_paths.clone(), res_tx.clone()).await?;
    let discoverer = PostSetup::setup(
        Init {
            data_dir_suffix: Some("discoverer".to_owned()),
            ..Init::new(bin_paths.thunder()?.clone())
        },
        &enforcer,
        res_tx.clone(),
    )
    .await?;

    // QUIC reports Connected before the introducer has validated the initial
    // peer's first heartbeat. Syncing a block requires that heartbeat to have
    // been accepted.
    let () = initial_peer.bmm_single(&mut enforcer).await?;
    let tip = initial_peer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .context("initial peer has no tip after mining")?;
    let () = introducer
        .rpc_client
        .connect_peer(initial_peer.net_addr().into())
        .await?;
    timeout(TIMEOUT, async {
        while introducer
            .rpc_client
            .get_best_sidechain_block_hash()
            .await?
            != Some(tip)
        {
            sleep(POLL_INTERVAL).await;
        }
        anyhow::Ok(())
    })
    .await
    .context("introducer did not sync initial peer's block")??;

    anyhow::ensure!(discoverer.rpc_client.list_peers().await?.is_empty());
    let () = discoverer
        .rpc_client
        .connect_peer(introducer.net_addr().into())
        .await?;
    let () =
        wait_for_discovery(&discoverer, &introducer, &initial_peer).await?;

    // late_peer did not exist when introducer answered discoverer's only
    // GetPeers request.
    let late_peer = PostSetup::setup(
        Init {
            data_dir_suffix: Some("late-peer".to_owned()),
            ..Init::new(bin_paths.thunder()?.clone())
        },
        &enforcer,
        res_tx.clone(),
    )
    .await?;
    anyhow::ensure!(late_peer.rpc_client.list_peers().await?.is_empty());
    let () = introducer
        .rpc_client
        .connect_peer(late_peer.net_addr().into())
        .await?;
    let () = wait_for_discovery(&discoverer, &introducer, &late_peer).await?;
    let () = wait_for_connection(&initial_peer, &late_peer).await?;

    // Forget and stop the introducer, then stop the discoverer.
    let introducer_addr = SocketAddr::from(introducer.net_addr());
    let () = discoverer
        .rpc_client
        .forget_peer(introducer.net_addr().into())
        .await?;
    drop(introducer);
    let () = wait_for_disconnection(&discoverer, introducer_addr).await?;

    let discoverer_addr = SocketAddr::from(discoverer.net_addr());
    let stopped_discoverer = discoverer.stop().await;
    let () = wait_for_disconnection(&initial_peer, discoverer_addr).await?;
    let () = wait_for_disconnection(&late_peer, discoverer_addr).await?;

    // inbound_peer only dials initial_peer outbound (nobody calls connect_peer
    // with inbound_peer's address) and announces that it is listening.
    let inbound_peer = PostSetup::setup(
        Init {
            data_dir_suffix: Some("inbound-peer".to_owned()),
            ..Init::new(bin_paths.thunder()?.clone())
        },
        &enforcer,
        res_tx.clone(),
    )
    .await?;
    anyhow::ensure!(inbound_peer.rpc_client.list_peers().await?.is_empty());
    let () = inbound_peer
        .rpc_client
        .connect_peer(initial_peer.net_addr().into())
        .await?;
    timeout(TIMEOUT, async {
        while inbound_peer
            .rpc_client
            .get_best_sidechain_block_hash()
            .await?
            != Some(tip)
        {
            sleep(POLL_INTERVAL).await;
        }
        anyhow::Ok(())
    })
    .await
    .context("inbound peer did not sync initial peer's block")??;
    let () = wait_for_connection(&inbound_peer, &late_peer).await?;

    // Restart the discoverer: it should reconnect to initial_peer and late_peer
    // from verified_peers, and learn inbound_peer via GetPeers.
    let discoverer = stopped_discoverer.start(res_tx).await?;
    let () = wait_for_connection(&discoverer, &initial_peer).await?;
    let () = wait_for_connection(&discoverer, &late_peer).await?;
    let () = wait_for_connection(&discoverer, &inbound_peer).await?;
    anyhow::ensure!(
        !discoverer
            .rpc_client
            .list_peers()
            .await?
            .iter()
            .any(|p| p.address == introducer_addr)
    );

    drop((discoverer, inbound_peer, initial_peer, late_peer));
    drop(enforcer.tasks);
    sleep(Duration::from_secs(1)).await;
    enforcer.directories.base_dir.cleanup()?;
    Ok(())
}

async fn peer_exchange(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = peer_exchange_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn peer_exchange_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "peer_exchange",
        peer_exchange(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
