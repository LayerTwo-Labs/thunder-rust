use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::{M6id, OutPoint, Output, WithdrawalBundle, WithdrawalBundleStatus};

/// Information we have regarding a withdrawal bundle
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub enum WithdrawalBundleInfo {
    /// Withdrawal bundle is known
    Known(WithdrawalBundle),
    /// Withdrawal bundle is unknown but unconfirmed / failed
    Unknown,
    /// If an unknown withdrawal bundle is confirmed, ALL UTXOs are
    /// considered spent.
    UnknownConfirmed {
        spend_utxos: BTreeMap<OutPoint, Output>,
    },
}

/// A withdrawal bundle this sidechain built
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct KnownWithdrawalBundle {
    pub m6id: M6id,
    pub bundle: WithdrawalBundle,
    /// Sidechain height at which the bundle was created
    pub height_created: u32,
    pub status: WithdrawalBundleStatus,
    /// Sidechain height at which the bundle reached its status
    pub status_height: u32,
}
