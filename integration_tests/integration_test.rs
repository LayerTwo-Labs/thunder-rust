use bip300301_enforcer_integration_tests::{
    integration_test as bip300301_enforcer_integration_test,
    setup::{
        Mode, Network, PostSetup as EnforcerPostSetup,
        PreSetup as EnforcerPreSetup, SetupOpts as EnforcerSetupOpts,
        Sidechain as _,
    },
    util::{AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{FutureExt, channel::mpsc::UnboundedSender, future::BoxFuture};
use jsonrpsee::{core::client::ClientT as _, rpc_params};
use thunder::types::transaction::outpoint::DEPOSIT_MATURITY;
use thunder_app_rpc_api::node::RpcClient as _;

use crate::{
    block_template::block_template_trial,
    ibd::{
        ibd_trial, reorg_across_deposit_trial, reorg_across_peg_history_trial,
    },
    invalidated_transfer::invalidated_transfer_trial,
    mainchain_tls::mainchain_tls_trial,
    setup::{Init, PostSetup},
    unknown_withdrawal::unknown_withdrawal_trial,
    util::BinPaths,
};

#[allow(clippy::significant_drop_tightening, reason = "false positive")]
pub async fn deposit_withdraw_roundtrip_task(
    post_setup: &mut EnforcerPostSetup,
    res_tx: UnboundedSender<anyhow::Result<()>>,
    init: Init,
) -> anyhow::Result<PostSetup> {
    use bip300301_enforcer_integration_test::{
        activate_sidechain, deposit, fund_enforcer, propose_sidechain,
        wait_for_wallet_sync, withdraw_succeed,
    };
    use bitcoin::Amount;

    const DEPOSIT_AMOUNT: Amount = Amount::from_sat(21_000_000);
    const DEPOSIT_FEE: Amount = Amount::from_sat(1_000_000);
    const WITHDRAW_AMOUNT: Amount = Amount::from_sat(18_000_000);
    const WITHDRAW_FEE: Amount = Amount::from_sat(1_000_000);

    let mut sidechain = PostSetup::setup(init, post_setup, res_tx).await?;
    tracing::info!("Setup successfully");
    let () = propose_sidechain::<PostSetup>(post_setup).await?;
    tracing::info!("Proposed sidechain successfully");
    let () = activate_sidechain::<PostSetup>(post_setup).await?;
    tracing::info!("Activated sidechain successfully");
    let () = fund_enforcer::<PostSetup>(post_setup).await?;
    tracing::info!("Funded enforcer successfully");
    let deposit_address = sidechain.get_deposit_address().await?;
    let () = deposit(
        post_setup,
        &mut sidechain,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    tracing::info!("Deposited to sidechain successfully");
    // Wait for mempool to catch up before attempting second deposit
    tracing::debug!("Waiting for wallet sync...");
    let () = wait_for_wallet_sync(post_setup).await?;
    tracing::info!("Attempting second deposit");
    let () = deposit(
        post_setup,
        &mut sidechain,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    tracing::info!("Deposited to sidechain successfully");
    let sidechain_block_count = sidechain.rpc_client.getblockcount().await?;
    let target_sidechain_block_height =
        sidechain_block_count + DEPOSIT_MATURITY;
    tracing::info!(
        sidechain_block_count,
        target_sidechain_block_height,
        "BMMing sidechain blocks..."
    );
    sidechain
        .bmm(
            post_setup,
            target_sidechain_block_height - sidechain_block_count,
        )
        .await?;
    let () = withdraw_succeed(
        post_setup,
        &mut sidechain,
        WITHDRAW_AMOUNT,
        WITHDRAW_FEE,
        Amount::ZERO,
    )
    .await?;
    tracing::info!("Withdrawal succeeded");
    let mainchain_block_count: u32 = post_setup
        .bitcoind_client
        .request("getblockcount", rpc_params![])
        .await?;
    let sidechain_block_count = sidechain.rpc_client.getblockcount().await?;
    tracing::info!(%mainchain_block_count, sidechain_block_count);
    Ok(sidechain)
}

async fn deposit_withdraw_roundtrip(
    mut post_setup: EnforcerPostSetup,
    init: Init,
    res_tx: UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    use thunder_app_rpc_api::wallet::RpcClient as _;

    let sidechain_post_setup =
        deposit_withdraw_roundtrip_task(&mut post_setup, res_tx, init).await?;
    // A transfer mined in the next block stays findable via `get_transaction`
    // as later blocks build on it.
    let rpc = &sidechain_post_setup.rpc_client;
    let dest = rpc.get_new_address().await?;
    let txid = rpc.create_transfer(dest, 1_000_000, 1_000).await?;
    let mut included_in = None;
    // check that everything is ok after BMM'ing 3 blocks
    for _ in 0..3 {
        let block_count_pre = rpc.getblockcount().await?;
        sidechain_post_setup.bmm_single(&mut post_setup).await?;
        let block_count_post = rpc.getblockcount().await?;
        anyhow::ensure!(block_count_post == block_count_pre + 1);
        let block_hash = rpc
            .get_transaction(txid)
            .await?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "get_transaction lost {txid} at block count {block_count_post}"
                )
            })?
            .block_hash
            .ok_or_else(|| anyhow::anyhow!("{txid} was not mined"))?;
        let included_in = *included_in.get_or_insert(block_hash);
        anyhow::ensure!(
            block_hash == included_in,
            "{txid} moved from block {included_in} to {block_hash}"
        );
    }
    Ok(())
}

fn deposit_withdraw_roundtrip_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "deposit_withdraw_roundtrip",
        async move {
            let (res_tx, _) = futures::channel::mpsc::unbounded();
            let pre_setup =
                EnforcerPreSetup::new(&bin_paths.others, Network::Regtest)?;
            let post_setup = {
                let setup_opts: EnforcerSetupOpts = Default::default();
                pre_setup
                    .setup(Mode::Mempool, setup_opts, res_tx.clone())
                    .await?
            };
            deposit_withdraw_roundtrip(
                post_setup,
                Init::new(bin_paths.thunder()?.clone()),
                res_tx,
            )
            .await
        }
        .boxed(),
        file_registry,
        failure_collector,
    )
}

pub fn tests(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> Vec<AsyncTrial<BoxFuture<'static, anyhow::Result<()>>>> {
    vec![
        block_template_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        deposit_withdraw_roundtrip_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        invalidated_transfer_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        mainchain_tls_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        ibd_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        reorg_across_deposit_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        reorg_across_peg_history_trial(
            bin_paths.clone(),
            file_registry.clone(),
            failure_collector.clone(),
        ),
        unknown_withdrawal_trial(bin_paths, file_registry, failure_collector),
    ]
}
