//! Test a wallet send after the block with the wallet's last send is
//! invalidated

use bip300301_enforcer_integration_tests::{
    integration_test::{
        activate_sidechain, deposit, fund_enforcer, propose_sidechain,
    },
    setup::{
        Mode, Network, PreSetup as EnforcerPreSetup,
        SetupOpts as EnforcerSetupOpts, Sidechain as _,
    },
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use thunder::types::transaction::outpoint::{DEPOSIT_MATURITY, OutPoint};
use thunder_app_rpc_api::{
    node::{PrivateRpcClient as _, RpcClient as _},
    wallet::RpcClient as _,
};
use tokio::time::sleep;
use tracing::Instrument as _;

use crate::{
    setup::{Init, PostSetup},
    util::BinPaths,
};

const DEPOSIT_AMOUNT: bitcoin::Amount = bitcoin::Amount::from_sat(21_000_000);
const DEPOSIT_FEE: bitcoin::Amount = bitcoin::Amount::from_sat(1_000_000);
const TRANSFER_AMOUNT: bitcoin::Amount = bitcoin::Amount::from_sat(1_000_000);
const TRANSFER_FEE: bitcoin::Amount = bitcoin::Amount::from_sat(10_000);

fn is_regular(outpoint: &OutPoint) -> bool {
    match outpoint {
        OutPoint::Regular { .. } => true,
        OutPoint::Coinbase { .. }
        | OutPoint::Deposit(_)
        | OutPoint::UnsuccessfulWithdrawal { .. } => false,
    }
}

async fn invalidated_transfer_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let mut enforcer_post_setup = {
        let enforcer_pre_setup =
            EnforcerPreSetup::new(&bin_paths.others, Network::Regtest)?;
        let setup_opts: EnforcerSetupOpts = Default::default();
        enforcer_pre_setup
            .setup(Mode::Mempool, setup_opts, res_tx.clone())
            .await?
    };
    let mut sidechain = PostSetup::setup(
        Init::new(bin_paths.thunder()?.clone()),
        &enforcer_post_setup,
        res_tx,
    )
    .await?;
    let () = propose_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = activate_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = fund_enforcer::<PostSetup>(&mut enforcer_post_setup).await?;
    let deposit_address = sidechain.get_deposit_address().await?;
    let () = deposit(
        &mut enforcer_post_setup,
        &mut sidechain,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    tracing::info!("Deposited to sidechain successfully");
    let () = sidechain
        .bmm(&mut enforcer_post_setup, DEPOSIT_MATURITY)
        .await?;
    let transfer_dest = sidechain.rpc_client.get_new_address().await?;
    let invalidated_txid = sidechain
        .rpc_client
        .create_transfer(
            transfer_dest,
            TRANSFER_AMOUNT.to_sat(),
            TRANSFER_FEE.to_sat(),
        )
        .await?;
    let () = sidechain.bmm_single(&mut enforcer_post_setup).await?;
    let transfer_block_count = sidechain.rpc_client.getblockcount().await?;
    let transfer_block_hash = sidechain
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .ok_or_else(|| anyhow::anyhow!("sidechain has no tip"))?;
    anyhow::ensure!(
        sidechain
            .rpc_client
            .get_wallet_utxos()
            .await?
            .iter()
            .any(|utxo| is_regular(&utxo.outpoint)),
        "wallet holds no transfer outputs"
    );
    tracing::info!(%transfer_block_hash, "Invalidating transfer block");
    let () = sidechain
        .rpc_client
        .invalidate_block(transfer_block_hash)
        .await?;
    // The wallet updates from the state watch, after the RPC returns
    sleep(std::time::Duration::from_secs(1)).await;
    let block_count = sidechain.rpc_client.getblockcount().await?;
    anyhow::ensure!(
        block_count + 1 == transfer_block_count,
        "sidechain at {block_count} blocks after invalidating block {transfer_block_count}"
    );
    // The disconnected transfer returns to the mempool, where it spends the
    // deposit
    let () = sidechain
        .rpc_client
        .remove_from_mempool(invalidated_txid)
        .await?;
    let transfer_dest = sidechain.rpc_client.get_new_address().await?;
    let _txid = sidechain
        .rpc_client
        .create_transfer(
            transfer_dest,
            TRANSFER_AMOUNT.to_sat(),
            TRANSFER_FEE.to_sat(),
        )
        .await?;
    tracing::info!("Transfer after invalidation succeeded");
    let wallet_utxos = sidechain.rpc_client.get_wallet_utxos().await?;
    anyhow::ensure!(
        !wallet_utxos.iter().any(|utxo| is_regular(&utxo.outpoint)),
        "wallet still holds outputs of the invalidated transfer: {wallet_utxos:?}"
    );
    drop(sidechain);
    tracing::info!(
        "Removing {}",
        enforcer_post_setup.directories.base_dir.path().display()
    );
    drop(enforcer_post_setup.tasks);
    // Wait for tasks to die
    sleep(std::time::Duration::from_secs(1)).await;
    enforcer_post_setup.directories.base_dir.cleanup()?;
    Ok(())
}

async fn invalidated_transfer(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res =
                invalidated_transfer_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn invalidated_transfer_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "invalidated_transfer",
        invalidated_transfer(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
