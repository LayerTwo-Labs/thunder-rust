//! Test a transfer that a signer outside the node wallet builds and signs

use std::collections::HashSet;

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
use thunder::types::{
    Output, OutputContent, PointedOutput, Transaction,
    authorization::{self, VerifyingKey},
    bip32, hash,
    transaction::outpoint::DEPOSIT_MATURITY,
};
use thunder_app_rpc_api::{node::RpcClient as _, wallet::RpcClient as _};
use tokio::time::sleep;
use tracing::Instrument as _;

use crate::{
    setup::{Init, PostSetup},
    util::BinPaths,
};

const DEPOSIT_AMOUNT: bitcoin::Amount = bitcoin::Amount::from_sat(21_000_000);
const DEPOSIT_FEE: bitcoin::Amount = bitcoin::Amount::from_sat(1_000_000);
const EXTERNAL_SEED: [u8; 64] = [7; 64];
const EXTERNAL_KEY_INDEX: u32 = 1;
const TRANSFER_AMOUNT: bitcoin::Amount = bitcoin::Amount::from_sat(10_000_000);
const TRANSFER_FEE: bitcoin::Amount = bitcoin::Amount::from_sat(1_000);

async fn external_signer_task(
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
    let () = propose_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = activate_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = fund_enforcer::<PostSetup>(&mut enforcer_post_setup).await?;
    let mut sidechain = PostSetup::setup(
        Init::new(bin_paths.thunder()?.clone()),
        &enforcer_post_setup,
        res_tx,
    )
    .await?;
    let deposit_address = sidechain.get_deposit_address().await?;
    let () = deposit(
        &mut enforcer_post_setup,
        &mut sidechain,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    let () = sidechain
        .bmm(&mut enforcer_post_setup, DEPOSIT_MATURITY)
        .await?;
    tracing::info!("Deposited to sidechain successfully");

    let external_signing_key =
        bip32::derive_signing_key(&EXTERNAL_SEED, EXTERNAL_KEY_INDEX)?;
    let external_address =
        authorization::get_address(VerifyingKey::from(&external_signing_key));
    let _: thunder::types::Txid = sidechain
        .rpc_client
        .create_transfer(
            external_address,
            TRANSFER_AMOUNT.to_sat(),
            TRANSFER_FEE.to_sat(),
        )
        .await?;
    let () = sidechain.bmm_single(&mut enforcer_post_setup).await?;
    let external_utxos = sidechain
        .rpc_client
        .get_utxos(HashSet::from([external_address]))
        .await?;
    let [PointedOutput { outpoint, output }] = external_utxos.as_slice() else {
        anyhow::bail!(
            "expected 1 utxo for the external address, found {}",
            external_utxos.len()
        );
    };
    tracing::info!("Funded external address successfully");

    let dest = sidechain.rpc_client.get_new_address().await?;
    let utxo_hash = hash(&PointedOutput {
        outpoint: *outpoint,
        output: output.clone(),
    });
    let transaction = Transaction {
        inputs: vec![(*outpoint, utxo_hash)].into(),
        proof: Default::default(),
        outputs: vec![Output {
            address: dest,
            content: OutputContent::Value(TRANSFER_AMOUNT - TRANSFER_FEE),
        }]
        .into(),
    };
    let expected_txid = transaction.txid();
    let authorized = authorization::authorize(
        rand::rng(),
        &[(external_address, &external_signing_key)],
        transaction,
    )?;
    let txid = sidechain.rpc_client.submit_transaction(authorized).await?;
    anyhow::ensure!(txid == expected_txid);
    let () = sidechain.bmm_single(&mut enforcer_post_setup).await?;
    let block_hash = sidechain
        .rpc_client
        .get_transaction(txid)
        .await?
        .and_then(|tx| tx.block_hash);
    anyhow::ensure!(block_hash.is_some(), "{txid} was not mined");
    let external_utxos = sidechain
        .rpc_client
        .get_utxos(HashSet::from([external_address]))
        .await?;
    anyhow::ensure!(external_utxos.is_empty());
    tracing::info!("Mined externally signed transfer successfully");

    drop(sidechain);
    drop(enforcer_post_setup.tasks);
    // Wait for tasks to die
    sleep(std::time::Duration::from_secs(1)).await;
    enforcer_post_setup.directories.base_dir.cleanup()?;
    Ok(())
}

async fn external_signer(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = external_signer_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn external_signer_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "external_signer",
        external_signer(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
