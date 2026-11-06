//! Portable lifecycle and progress values for speaker job clients and workers.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Local job-service wire protocol understood by this contract.
pub const JOB_PROTOCOL_VERSION: u32 = 2;

/// Immutable operating-system limits requested for one worker process.
///
/// Address space includes mappings, reserved thread stacks and libraries. It is
/// distinct from resident RAM, GPU memory and a budget for a process tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionLimits {
    /// Maximum virtual address-space bytes, installed before native execution.
    pub max_address_space_bytes: u64,
}

/// Invalid byte policy supplied at an execution-policy boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitError {
    /// Original byte value, retained for an actionable input diagnostic.
    pub bytes: u64,
}

impl std::fmt::Display for LimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "execution_limits.max_address_space_bytes: expected positive finite bytes <= i64::MAX, got {}",
            self.bytes
        )
    }
}
impl std::error::Error for LimitError {}

impl ExecutionLimits {
    /// Checks a finite positive byte limit without platform-dependent coercion.
    ///
    /// # Errors
    /// Rejects zero and values above the signed 64-bit byte range, including
    /// the operating-system infinity sentinel. Absence means no requested limit.
    pub fn validate(self) -> Result<(), LimitError> {
        if self.max_address_space_bytes == 0 || self.max_address_space_bytes > i64::MAX as u64 {
            return Err(LimitError {
                bytes: self.max_address_space_bytes,
            });
        }
        Ok(())
    }
}

/// Reports the native address-space enforcement backend built into this target.
#[must_use]
pub const fn supports_execution_limits() -> bool {
    cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))
}

/// Current defaults and enforcement support for future local job admissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionDefaults {
    /// Worker protocol version carrying this policy.
    pub protocol_version: u32,
    /// Whether this native installation can enforce configured process limits.
    pub supported: bool,
    /// Policy copied into new jobs; existing records retain their own policy.
    pub limits: Option<ExecutionLimits>,
}

/// Modeling worker shipped alongside the native app.
pub const MODELING_WORKER_BINARY_NAME: &str = if cfg!(windows) {
    "workbench-worker.exe"
} else {
    "workbench-worker"
};
/// Product worker shipped alongside the native app.
pub const PRODUCT_WORKER_BINARY_NAME: &str = if cfg!(windows) {
    "speaker-product-worker.exe"
} else {
    "speaker-product-worker"
};

/// Solver executable role selected from scientific study inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    /// Driver, chamber, port, and loaded passive-circuit execution.
    Modeling,
    /// Exterior product-radiation execution.
    Product,
}

/// Worker handshake; unsupported versions or roles fail before queue admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCapabilities {
    /// Native executable identity, absent for nonnative transport adapters.
    #[serde(default)]
    pub executable: Option<std::path::PathBuf>,
    /// Version of the job protocol, not the numerical project schema.
    pub protocol_version: u32,
    /// Executable's solver role.
    pub worker: WorkerKind,
    /// Whether this executable can own the persistent local queue.
    pub supports_supervision: bool,
    /// Whether durable crossover campaign continuation is supported.
    #[serde(default)]
    pub supports_campaign_resume: bool,
    /// Whether exact-job cancellation is supported.
    pub supports_cancellation: bool,
    /// Whether this queue owner can enforce frozen process limits before exec.
    #[serde(default)]
    pub supports_execution_limits: bool,
    /// Whether this product worker build can execute Speaker Lab CUDA studies.
    #[serde(default)]
    pub supports_cuda: bool,
}

impl WorkerCapabilities {
    /// Declares the native worker capabilities provided by this build.
    #[must_use]
    pub fn native(worker: WorkerKind) -> Self {
        Self {
            executable: None,
            protocol_version: JOB_PROTOCOL_VERSION,
            worker,
            supports_supervision: worker == WorkerKind::Modeling,
            supports_cancellation: true,
            supports_campaign_resume: true,
            supports_execution_limits: worker == WorkerKind::Modeling
                && supports_execution_limits(),
            supports_cuda: false,
        }
    }
}

/// Supervisor activity, separate from execution state of any individual job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServicePhase {
    /// Available to dispatch the next admitted job.
    Idle,
    /// A child worker is executing.
    Executing,
    /// A prior worker still holds execution ownership after supervisor restart.
    WaitingForExecution,
    /// Stop requested; current execution may finish and queued inputs remain.
    Stopping,
    /// No supervisor currently owns the service lease.
    Stopped,
}

/// Observed service status; liveness comes from its OS lease, never a stale PID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceStatus {
    /// A previous owner disappeared without a clean shutdown; native clients may reconnect.
    #[serde(default)]
    pub restart_needed: bool,
    /// Configured local modeling executor identity.
    #[serde(default)]
    pub modeling_worker: Option<std::path::PathBuf>,
    /// Configured local product executor identity.
    #[serde(default)]
    pub product_worker: Option<std::path::PathBuf>,
    /// Job protocol supported by the owner.
    pub protocol_version: u32,
    /// Whether the service lease is currently held.
    pub running: bool,
    /// Diagnostic PID; clients never signal it to cancel jobs.
    pub pid: Option<u32>,
    /// Last reported supervisor activity.
    pub phase: ServicePhase,
    /// Currently supervised job, if known.
    pub active_job_id: Option<String>,
}

/// Persisted execution state, independent of a client's connection state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Admitted immutable input awaiting execution.
    Queued,
    /// A worker owns execution.
    Running,
    /// Cancellation won admission to the next terminal publication.
    Cancelling,
    /// A valid result was published.
    Completed,
    /// Execution failed; retained artifacts are diagnostic.
    Failed,
    /// Cancellation was honored; no valid result is published.
    Cancelled,
    /// The execution owner exited without publishing a terminal state.
    Interrupted,
}

impl JobState {
    /// Reports whether execution can no longer advance this record.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::Interrupted
        )
    }
}

/// Work completed by the solver, separate from its liveness heartbeat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobProgress {
    /// Human-readable phase; not a lifecycle state.
    pub phase: String,
    /// Completed work units, never inferred from wall time.
    pub completed: usize,
    /// Declared work units for this phase or aggregate sweep.
    pub total: usize,
    /// Most recently active acoustic frequency; parallel lanes may differ.
    pub frequency_hz: Option<f64>,
}
