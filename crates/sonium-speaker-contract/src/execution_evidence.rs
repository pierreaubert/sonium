//! Frozen campaign policies and independently transportable worker-limit receipts.
//!
//! These records describe execution, separately from scientific input identity.
//! Hashes bind retained records; they are not signatures or independent proof of
//! kernel enforcement. An uncapped request does not report actual inherited limits.

// Rust guideline compliant 2026-10-09

use crate::job::ExecutionLimits;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Diagnostic format for failure before a worker enters Running.
pub const WORKER_START_FAILURE_FORMAT: &str = "sonium-worker-start-failure-v1";

/// Startup failure context, separate from scientific outputs and installed-limit receipts.
///
/// The diagnostic records where execution stopped and the immutable request. It
/// does not classify an operating-system error as an allocation failure or claim
/// that a requested limit was installed. The original message remains available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerStartFailure {
    /// Must equal [`WORKER_START_FAILURE_FORMAT`].
    pub format: String,
    /// Diagnostic schema version, currently one.
    pub schema_version: u32,
    /// Exact admitted job identity.
    pub job_id: String,
    /// SHA-256 of the exact scientific input bytes.
    pub input_hash: String,
    /// Frozen request; this is not a measurement of installed OS limits.
    pub requested_limits: Option<ExecutionLimits>,
    /// Original startup diagnostic without interpreting its OS error code.
    pub detail: String,
}

impl WorkerStartFailure {
    /// Check diagnostic identity against the selected immutable job and request.
    ///
    /// # Errors
    /// Rejects unsupported formats, malformed input digests and changed bindings.
    pub fn validate_for(
        &self,
        job_id: &str,
        input_hash: &str,
        limits: Option<ExecutionLimits>,
    ) -> Result<(), String> {
        ExecutionPolicy { limits }.validate()?;
        if self.format != WORKER_START_FAILURE_FORMAT
            || self.schema_version != 1
            || self.job_id != job_id
            || self.input_hash != input_hash
            || !valid_digest(input_hash)
            || self.requested_limits != limits
        {
            return Err(
                "Worker startup diagnostic differs from the selected immutable request".into(),
            );
        }
        Ok(())
    }
}

/// Explicit execution policy, including a deliberate absence of requested limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPolicy {
    /// Per-worker virtual-address-space request, not RSS or aggregate memory.
    pub limits: Option<ExecutionLimits>,
}

impl ExecutionPolicy {
    /// Check the requested finite byte range without requiring a native platform.
    ///
    /// # Errors
    /// Rejects invalid byte limits; platform support is checked at admission.
    pub fn validate(self) -> Result<(), String> {
        if let Some(limits) = self.limits {
            limits.validate().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Frozen execution request shared by every case of one campaign.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignExecution {
    /// Durable campaign identity used to derive case job IDs.
    pub campaign_id: String,
    /// Complete scientific campaign-plan fingerprint, separate from this policy.
    pub plan_sha256: String,
    /// One immutable policy for every original and future campaign case.
    pub policy: ExecutionPolicy,
    /// SHA-256 of the campaign identity, scientific fingerprint and policy tuple.
    pub request_sha256: String,
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl CampaignExecution {
    /// Bind a validated policy to one complete scientific campaign identity.
    ///
    /// # Errors
    /// Rejects unsafe identities, invalid fingerprints, policies or encoding.
    pub fn new(
        campaign_id: String,
        plan_sha256: String,
        policy: ExecutionPolicy,
    ) -> Result<Self, String> {
        let mut value = Self {
            campaign_id,
            plan_sha256,
            policy,
            request_sha256: String::new(),
        };
        value.request_sha256 = value.fingerprint()?;
        value.validate()?;
        Ok(value)
    }

    fn fingerprint(&self) -> Result<String, String> {
        let bytes = serde_json::to_vec(&(&self.campaign_id, &self.plan_sha256, self.policy))
            .map_err(|e| e.to_string())?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    /// Validate the frozen execution identity without reading jobs or defaults.
    ///
    /// # Errors
    /// Rejects changed execution requests, malformed identities or invalid limits.
    pub fn validate(&self) -> Result<(), String> {
        self.policy.validate()?;
        if self.campaign_id.is_empty()
            || self.campaign_id.len() >= 120
            || !self
                .campaign_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            || !valid_digest(&self.plan_sha256)
            || self.request_sha256 != self.fingerprint()?
        {
            return Err("Frozen campaign execution identity or policy changed".into());
        }
        Ok(())
    }
}

/// Actual limits observed by the child before its Running transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledLimits {
    /// Actual soft virtual-address-space bytes.
    pub address_space_soft_bytes: u64,
    /// Actual hard virtual-address-space bytes.
    pub address_space_hard_bytes: u64,
    /// Ordinary core-file limit; host piped collectors are separate.
    pub core_file_bytes: u64,
    /// Mapped virtual bytes observed at execution start.
    pub virtual_bytes_at_start: u64,
}

/// Exact worker receipt bound to one input and frozen execution request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerLimitReceipt {
    /// Must equal `sonium-worker-execution-limits-v1`.
    pub format: String,
    /// Receipt encoding version, currently one.
    pub schema_version: u32,
    /// Exact admitted job identity.
    pub job_id: String,
    /// SHA-256 of the unchanged scientific input bytes.
    pub input_hash: String,
    /// Original worker process identity, historical after export.
    pub worker_pid: u32,
    /// Immutable requested limit, possibly above a tighter inherited limit.
    pub requested: ExecutionLimits,
    /// Actual child limits and initial mapped footprint.
    pub installed: InstalledLimits,
}

/// Receipt metadata contains scalar fields only, never scientific arrays.
pub const MAX_RECEIPT_BYTES: usize = 16 * 1024;

impl WorkerLimitReceipt {
    /// Verify a decoded receipt against an exact case and requested policy.
    ///
    /// # Errors
    /// Rejects unsupported formats, changed job/input/policy, or impossible limits.
    pub fn validate_for(
        &self,
        job_id: &str,
        input_hash: &str,
        policy: ExecutionPolicy,
    ) -> Result<(), String> {
        policy.validate()?;
        let actual = &self.installed;
        if self.format != "sonium-worker-execution-limits-v1"
            || self.schema_version != 1
            || self.job_id != job_id
            || self.input_hash != input_hash
            || !valid_digest(input_hash)
            || self.worker_pid == 0
            || policy.limits != Some(self.requested)
            || actual.address_space_soft_bytes == 0
            || actual.address_space_soft_bytes > actual.address_space_hard_bytes
            || actual.address_space_hard_bytes > self.requested.max_address_space_bytes
            || actual.virtual_bytes_at_start > actual.address_space_soft_bytes
            || actual.core_file_bytes != 0
        {
            return Err(
                "Worker receipt differs from its frozen case or installed limit contract".into(),
            );
        }
        Ok(())
    }
}
