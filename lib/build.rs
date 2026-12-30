use std::{env, fs, path::PathBuf};

use prost::Message;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const BLOCK_PRODUCER_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/mainchain/v1/block_producer.proto";
    const COMMON_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/common/v1/common.proto";
    const MAINCHAIN_COMMON_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/mainchain/v1/common.proto";
    const MINING_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/mainchain/v1/mining.proto";
    const VALIDATOR_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/mainchain/v1/validator.proto";
    const WALLET_PROTO: &str =
        "../bip300301_enforcer/proto/cusf/mainchain/v1/wallet.proto";
    const ALL_PROTOS: &[&str] = &[
        BLOCK_PRODUCER_PROTO,
        COMMON_PROTO,
        MAINCHAIN_COMMON_PROTO,
        MINING_PROTO,
        VALIDATOR_PROTO,
        WALLET_PROTO,
    ];
    const GENERATED_PROTOS: &[&str] = &[
        "cusf/mainchain/v1/block_producer.proto",
        "cusf/common/v1/common.proto",
        "cusf/mainchain/v1/common.proto",
        "cusf/mainchain/v1/mining.proto",
        "cusf/mainchain/v1/validator.proto",
        "cusf/mainchain/v1/wallet.proto",
    ];
    const INCLUDES: &[&str] = &["../bip300301_enforcer/proto"];

    for proto in ALL_PROTOS {
        println!("cargo:rerun-if-changed={proto}");
    }

    let file_descriptors = protox::compile(ALL_PROTOS, INCLUDES)?;
    let file_descriptor_path = PathBuf::from(
        env::var("OUT_DIR").expect("OUT_DIR environment variable not set"),
    )
    .join("file_descriptor_set.bin");
    fs::write(&file_descriptor_path, file_descriptors.encode_to_vec())?;

    let mut buffa_config = connectrpc_build::CodeGenConfig::default();
    buffa_config.preserve_unknown_fields = false;
    connectrpc_build::Config::new()
        .descriptor_set(&file_descriptor_path)
        .files(GENERATED_PROTOS)
        .buffa_config(buffa_config)
        .file_per_package(true)
        .generate_json(true)
        .include_file("connectrpc_generated.rs")
        .compile()?;
    Ok(())
}
