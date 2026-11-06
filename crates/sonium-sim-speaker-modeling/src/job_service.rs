//! Unified job records for the Speaker Workbench service.
//!
//! One job model replaces the three legacy ones (Speaker Lab SQLite
//! jobs, Speaker Studio run directories, and the demo lab shell). A job
//! owns an immutable, hash-identified input snapshot and a status file;
//! cancellation is exact (one job id, one status file), reconnecting
//! never duplicates a job. Recovery marks abandoned running jobs interrupted;
//! explicit cancellation becomes terminal only after execution ownership is free.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[path = "job_artifact.rs"]
mod artifact;
#[doc(inline)]
pub use artifact::{ArtifactId, ArtifactStage, ReadyArtifact};

#[path = "job_execution.rs"]
mod execution;

#[derive(Clone, Copy)]
enum AdmissionPolicy {
    PreserveExisting,
    Fixed(Option<sonium_speaker_contract::job::ExecutionLimits>),
}

#[doc(inline)]
pub use sonium_speaker_contract::job::{JobProgress, JobState};

/// Persisted identity, lifecycle, and progress for one Workbench job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    /// Caller-chosen stable job identifier.
    pub id: String,
    /// Project name the job was submitted from.
    pub project_name: String,
    /// Study identifier within the project tree.
    pub study_id: String,
    /// SHA-256 hex digest of the canonical input snapshot.
    pub input_hash: String,
    /// Current lifecycle state.
    pub state: JobState,
    /// Monotonic heartbeat counter from the worker.
    pub heartbeat: u64,
    /// Store admission order, independent of job-name sorting or client clocks.
    #[serde(default)]
    pub sequence: u64,
    /// Last solver progress; absent for workers without progress support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<JobProgress>,
    /// Frozen process limits, independent of the scientific snapshot hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_limits: Option<sonium_speaker_contract::job::ExecutionLimits>,
}

impl JobRecord {
    /// Creates a queued job over a canonical input snapshot.
    ///
    /// The snapshot bytes are hashed, never mutated afterwards; two
    /// submissions with identical bytes share an input hash, so a
    /// reconnect can recognise its job instead of duplicating it.
    #[must_use]
    pub fn queued(id: &str, project_name: &str, study_id: &str, input_snapshot: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(input_snapshot);
        Self {
            id: id.to_owned(),
            project_name: project_name.to_owned(),
            study_id: study_id.to_owned(),
            input_hash: format!("{:x}", hasher.finalize()),
            state: JobState::Queued,
            heartbeat: 0,
            sequence: 0,
            progress: None,
            execution_limits: None,
        }
    }

    /// Advances the lifecycle if the transition is legal.
    ///
    /// Terminal states never transition again; a restart reconciliation
    /// uses [`JobRecord::mark_interrupted_on_restart`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`JobServiceError::IllegalTransition`] for moves out of
    /// a terminal state or backwards moves.
    pub fn transition(&mut self, next: JobState) -> Result<(), JobServiceError> {
        let legal = matches!(
            (self.state, next),
            (JobState::Queued, JobState::Running)
                | (JobState::Queued, JobState::Cancelled)
                | (JobState::Queued, JobState::Failed)
                | (JobState::Running, JobState::Completed)
                | (JobState::Running, JobState::Failed)
                | (JobState::Running, JobState::Cancelled)
                | (JobState::Running, JobState::Cancelling)
                | (JobState::Cancelling, JobState::Cancelled)
        );
        if !legal {
            return Err(JobServiceError::IllegalTransition {
                from: self.state,
                to: next,
            });
        }
        self.state = next;
        Ok(())
    }

    /// Records one worker heartbeat.
    pub fn beat(&mut self) {
        self.heartbeat = self.heartbeat.saturating_add(1);
    }

    /// Marks abandoned execution interrupted while preserving queued inputs.
    ///
    /// Returns true when the state changed.
    pub fn mark_interrupted_on_restart(&mut self) -> bool {
        if !matches!(self.state, JobState::Running | JobState::Cancelling) {
            return false;
        }
        self.state = JobState::Interrupted;
        true
    }
}

/// Directory-backed persistence for Workbench jobs.
///
/// Each job owns one directory under the store root containing the
/// immutable `input.snapshot`, the `status.json` lifecycle record, and
/// a `result.json` once the job reaches a terminal state. Status
/// writes go through a temporary file plus rename, so a crash cannot
/// leave a torn status behind. Opening and listing never change job states.
/// The supervisor explicitly recovers abandoned jobs after establishing
/// exclusive ownership of the execution service.
#[derive(Debug, Clone)]
pub struct JobStore {
    root: std::path::PathBuf,
}

/// Exclusive execution ownership released automatically when the handle closes.
///
/// The persistent lock file is never removed. Its operating-system lock is
/// released on process exit, including crashes, so stale PID files cannot
/// prevent recovery. Keep the lease alive until result publication finishes.
#[derive(Debug)]
pub struct ExecutionLease {
    root: std::path::PathBuf,
    file: std::fs::File,
}

impl Drop for ExecutionLease {
    fn drop(&mut self) {
        // Closing alone may retain the lock while a concurrent fork still
        // holds a duplicate before exec. Ownership ends with this guard;
        // explicitly unlock the shared description before closing our file.
        // Drop cannot report an unlock error; closing remains the fallback.
        let _ = self.file.unlock();
    }
}

/// Errors returned by the Workbench job store.
#[derive(Debug, thiserror::Error)]
pub enum JobStoreError {
    /// Persisted queued work has reached the local admission bound.
    #[error("workbench queue is full (limit {0})")]
    QueueFull(usize),
    /// Another worker or recovery operation owns the execution store.
    #[error("workbench execution store is busy")]
    Busy,
    /// A filesystem operation failed.
    #[error("job store io error at {path}: {source}")]
    Io {
        /// Path being operated on.
        path: std::path::PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A persisted job file could not be decoded.
    #[error("job store decode error at {path}: {message}")]
    Decode {
        /// Path being decoded.
        path: std::path::PathBuf,
        /// Decoder message.
        message: String,
    },
    /// Job lifecycle transition was rejected.
    #[error(transparent)]
    Service(#[from] JobServiceError),
    /// A resume request lacks a stopped source, intact input, or checkpoint.
    #[error("cannot resume campaign: {0}")]
    InvalidResume(String),
    /// No job with this id exists in the store.
    #[error("unknown job id {0}")]
    UnknownJob(String),
    /// The job id is not a safe single path component.
    #[error("invalid job id {0:?}")]
    InvalidJobId(String),
    /// A job id was resubmitted with different input bytes.
    #[error("job id {id} already exists with a different immutable request")]
    ConflictingJobId {
        /// Reused job identifier.
        id: String,
    },
}

impl JobStore {
    /// Opens the store without changing persisted job states.
    ///
    /// Creates the directory if necessary. Workers and history readers may
    /// open the same store while a solve is running. Restart recovery is a
    /// separate supervisor operation, not a side effect of opening a handle.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError::Io`] when the root cannot be created.
    pub fn open(root: impl Into<std::path::PathBuf>) -> Result<Self, JobStoreError> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(|source| JobStoreError::Io {
            path: root.clone(),
            source,
        })?;
        let root = std::fs::canonicalize(&root)
            .map_err(|source| JobStoreError::Io { path: root, source })?;
        Ok(Self { root })
    }

    /// Acquires exclusive execution ownership without waiting.
    ///
    /// All workers sharing a store use this lease across submission, solving,
    /// and result publication. Readers do not need a lease. Initially one solve
    /// per store is admitted, matching the native application resource policy.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError::Busy`] if execution or recovery is active,
    /// or [`JobStoreError::Io`] if the lock file cannot be opened or locked.
    pub fn execution_lease(&self) -> Result<ExecutionLease, JobStoreError> {
        let path = self.root.join("execution.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|source| JobStoreError::Io {
                path: path.clone(),
                source,
            })?;
        file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => JobStoreError::Busy,
            std::fs::TryLockError::Error(source) => JobStoreError::Io { path, source },
        })?;
        Ok(ExecutionLease {
            file,
            root: self.root.clone(),
        })
    }

    /// Waits for execution ownership while retaining exact queued cancellation.
    ///
    /// Returns None when the queued job became terminal. This is used only by
    /// supervisor-owned children; ordinary direct execution still fails Busy.
    ///
    /// # Errors
    /// Returns store/lock errors or an unknown job identity.
    pub fn wait_for_execution(&self, id: &str) -> Result<Option<ExecutionLease>, JobStoreError> {
        loop {
            if self.load(id)?.state.is_terminal() {
                return Ok(None);
            }
            match self.execution_lease() {
                Ok(owner) => return Ok(Some(owner)),
                Err(JobStoreError::Busy) => {
                    std::thread::sleep(std::time::Duration::from_millis(50))
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Root directory of the store.
    #[must_use]
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    /// Submits a job over an immutable input snapshot.
    ///
    /// Resubmitting the same id with identical bytes returns the
    /// existing record (reconnects never duplicate a job); the same
    /// id with different bytes is a conflict and fails closed.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] for invalid ids, conflicts, or I/O
    /// failures.
    pub fn submit(
        &self,
        id: &str,
        project_name: &str,
        study_id: &str,
        input_snapshot: &[u8],
    ) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        self.submit_unlocked(
            id,
            project_name,
            study_id,
            input_snapshot,
            None,
            AdmissionPolicy::PreserveExisting,
        )
    }

    /// Admits a new immutable attempt from a stopped campaign checkpoint.
    ///
    /// Preserves the source's terminal state, result, snapshot and checkpoint.
    /// Only the product executor can validate scientific checkpoint compatibility.
    ///
    /// # Errors
    /// Rejects live/completed sources, missing/corrupt input, unsafe ids, conflicts,
    /// missing/oversized checkpoint files and ordinary admission failures.
    pub fn submit_resume(&self, source_id: &str, id: &str) -> Result<JobRecord, JobStoreError> {
        validate_job_id(source_id)?;
        validate_job_id(id)?;
        let _lock = self.metadata_lock()?;
        let source = self.load_unlocked(source_id)?;
        if !matches!(
            source.state,
            JobState::Cancelled | JobState::Interrupted | JobState::Failed
        ) || source_id == id
        {
            return Err(JobStoreError::InvalidResume(
                "source must be a distinct cancelled, interrupted or failed run".into(),
            ));
        }
        let read = |name: &str, maximum: u64| -> Result<Vec<u8>, JobStoreError> {
            use std::io::Read;
            let path = self.job_dir(source_id).join(name);
            let mut bytes = Vec::new();
            std::fs::File::open(&path)
                .and_then(|file| file.take(maximum + 1).read_to_end(&mut bytes))
                .map_err(|source| JobStoreError::Io {
                    path: path.clone(),
                    source,
                })?;
            if bytes.len() as u64 > maximum {
                return Err(JobStoreError::InvalidResume(format!(
                    "{name} exceeds resume size limit"
                )));
            }
            Ok(bytes)
        };
        let snapshot = read("input.snapshot", 64 * 1024 * 1024)?;
        if format!("{:x}", Sha256::digest(&snapshot)) != source.input_hash {
            return Err(JobStoreError::InvalidResume(
                "source input hash mismatch".into(),
            ));
        }
        let document = std::str::from_utf8(&snapshot)
            .map_err(|e| JobStoreError::InvalidResume(e.to_string()))
            .and_then(|text| {
                sonium_speaker_contract::document::ProjectDocument::decode(text)
                    .map_err(|e| JobStoreError::InvalidResume(e.to_string()))
            })?;
        if !document.studies.iter().any(|s| {
            s.study.id == source.study_id
                && s.study.enabled
                && matches!(
                    s.inputs,
                    Some(
                        sonium_speaker_contract::document::StudyInputs::PassiveRadiation {
                            crossover_campaign: Some(_),
                            ..
                        }
                    )
                )
        }) {
            return Err(JobStoreError::InvalidResume(
                "source is not an enabled crossover campaign".into(),
            ));
        }
        let checkpoint = read("campaign.checkpoint.json", 64 * 1024 * 1024)?;
        self.submit_unlocked(
            id,
            &source.project_name,
            &source.study_id,
            &snapshot,
            Some((source_id, &checkpoint)),
            AdmissionPolicy::Fixed(source.execution_limits),
        )
    }

    fn submit_unlocked(
        &self,
        id: &str,
        project_name: &str,
        study_id: &str,
        input_snapshot: &[u8],
        resume: Option<(&str, &[u8])>,
        policy: AdmissionPolicy,
    ) -> Result<JobRecord, JobStoreError> {
        validate_job_id(id)?;
        let mut candidate = JobRecord::queued(id, project_name, study_id, input_snapshot);
        if let AdmissionPolicy::Fixed(limits) = policy {
            if let Some(limits) = limits {
                crate::worker_limits::validate(limits).map_err(|source| JobStoreError::Io {
                    path: self.root.clone(),
                    source,
                })?;
            }
            candidate.execution_limits = limits;
        }
        if self.status_path(id).exists() {
            let existing = self.load_unlocked(id)?;
            if existing.input_hash != candidate.input_hash
                || existing.study_id != candidate.study_id
                || existing.project_name != candidate.project_name
                || matches!(policy, AdmissionPolicy::Fixed(limits) if existing.execution_limits != limits)
            {
                return Err(JobStoreError::ConflictingJobId { id: id.to_owned() });
            }
            let expected = resume.map(|(source, bytes)| serde_json::json!({"source_job_id":source,"checkpoint_sha256":format!("{:x}", Sha256::digest(bytes))}));
            let origin_path = self.job_dir(id).join("resume-source.json");
            let actual = if origin_path.exists() {
                Some(
                    serde_json::from_slice::<serde_json::Value>(
                        &std::fs::read(&origin_path).map_err(|source| JobStoreError::Io {
                            path: origin_path.clone(),
                            source,
                        })?,
                    )
                    .map_err(|e| JobStoreError::Decode {
                        path: origin_path,
                        message: e.to_string(),
                    })?,
                )
            } else {
                None
            };
            if resume.is_some() && actual != expected {
                return Err(JobStoreError::ConflictingJobId { id: id.into() });
            }
            return Ok(existing);
        }
        // One active solver plus bounded waiting work is the initial native
        // admission policy; archived terminal jobs do not consume queue slots.
        const MAX_QUEUED_JOBS: usize = 128;
        if self
            .list_unlocked()?
            .iter()
            .filter(|r| r.state == JobState::Queued)
            .count()
            >= MAX_QUEUED_JOBS
        {
            return Err(JobStoreError::QueueFull(MAX_QUEUED_JOBS));
        }
        candidate.sequence = self.next_sequence()?;
        let dir = self.job_dir(id);
        std::fs::create_dir_all(&dir).map_err(|source| JobStoreError::Io {
            path: dir.clone(),
            source,
        })?;
        let input_path = dir.join("input.snapshot");
        std::fs::write(&input_path, input_snapshot).map_err(|source| JobStoreError::Io {
            path: input_path,
            source,
        })?;
        if let Some((source, bytes)) = resume {
            for name in ["campaign.checkpoint.json", "campaign.resume.snapshot"] {
                write_atomically(&dir.join(name), bytes)?;
            }
            let origin = serde_json::json!({"source_job_id":source,"checkpoint_sha256":format!("{:x}", Sha256::digest(bytes))});
            write_atomically(
                &dir.join("resume-source.json"),
                origin.to_string().as_bytes(),
            )?;
        }
        self.write_status(&candidate)?;
        Ok(candidate)
    }

    /// Loads the current record for `id`.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError::UnknownJob`] when absent, or a decode
    /// or I/O error when the status file is unreadable.
    pub fn load(&self, id: &str) -> Result<JobRecord, JobStoreError> {
        self.load_unlocked(id)
    }

    fn load_unlocked(&self, id: &str) -> Result<JobRecord, JobStoreError> {
        validate_job_id(id)?;
        let path = self.status_path(id);
        let bytes = std::fs::read(&path).map_err(|source| {
            if source.kind() == std::io::ErrorKind::NotFound {
                JobStoreError::UnknownJob(id.to_owned())
            } else {
                JobStoreError::Io {
                    path: path.clone(),
                    source,
                }
            }
        })?;
        let record: JobRecord =
            serde_json::from_slice(&bytes).map_err(|error| JobStoreError::Decode {
                path: path.clone(),
                message: error.to_string(),
            })?;
        if let Some(limits) = record.execution_limits {
            limits.validate().map_err(|message| JobStoreError::Decode {
                path,
                message: message.to_string(),
            })?;
        }
        Ok(record)
    }

    /// Lists every admitted job in admission order, with legacy IDs as a tie-breaker.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] when the root cannot be scanned or a
    /// status file is unreadable.
    pub fn list(&self) -> Result<Vec<JobRecord>, JobStoreError> {
        self.list_unlocked()
    }

    fn list_unlocked(&self) -> Result<Vec<JobRecord>, JobStoreError> {
        let entries = std::fs::read_dir(&self.root).map_err(|source| JobStoreError::Io {
            path: self.root.clone(),
            source,
        })?;
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|source| JobStoreError::Io {
                path: self.root.clone(),
                source,
            })?;
            if entry
                .file_type()
                .map_err(|source| JobStoreError::Io {
                    path: entry.path(),
                    source,
                })?
                .is_dir()
                && entry.path().join("status.json").is_file()
            {
                ids.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        let mut records: Vec<_> = ids
            .iter()
            .map(|id| self.load_unlocked(id))
            .collect::<Result<_, _>>()?;
        records.sort_by(|a, b| a.sequence.cmp(&b.sequence).then_with(|| a.id.cmp(&b.id)));
        Ok(records)
    }

    /// Advances a job's lifecycle and persists the new status.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] when the transition is illegal or
    /// the status cannot be persisted.
    pub fn transition(&self, id: &str, next: JobState) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        record.transition(next)?;
        if next == JobState::Running {
            self.verify_start(&record)?;
        }
        self.write_status(&record)?;
        Ok(record)
    }

    /// Records one worker heartbeat and persists the status.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] when the job is unknown or the
    /// status cannot be persisted.
    pub fn beat(&self, id: &str) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        if !record.state.is_terminal() {
            record.beat();
            self.write_status(&record)?;
        }
        Ok(record)
    }

    /// Starts queued work once, returning false if cancellation or a prior run won.
    ///
    /// # Errors
    /// Returns store errors. Execution callers must also hold the execution lease.
    pub fn start_queued(&self, id: &str) -> Result<bool, JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        if record.state != JobState::Queued {
            return Ok(false);
        }
        self.verify_start(&record)?;
        record.transition(JobState::Running)?;
        self.write_status(&record)?;
        Ok(true)
    }

    /// Requests cancellation of one exact job without acquiring the execution lease.
    ///
    /// Terminal requests are idempotent. Running work becomes cancelling. Its
    /// worker acknowledges cancellation, or the supervisor does so after child
    /// exit and exclusive execution ownership establish that publication stopped.
    ///
    /// # Errors
    /// Returns store errors for unknown IDs or persistence failures.
    pub fn request_cancel(&self, id: &str) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        match record.state {
            JobState::Queued => record.transition(JobState::Cancelled)?,
            JobState::Running => record.transition(JobState::Cancelling)?,
            _ => return Ok(record),
        }
        self.write_status(&record)?;
        Ok(record)
    }

    /// Updates worker liveness and measured progress without overwriting cancellation.
    ///
    /// # Errors
    /// Rejects invalid progress or store failures. Terminal records remain immutable.
    pub fn update_worker(
        &self,
        id: &str,
        progress: Option<JobProgress>,
    ) -> Result<JobRecord, JobStoreError> {
        if let Some(value) = &progress
            && (value.completed > value.total
                || value.phase.trim().is_empty()
                || value
                    .frequency_hz
                    .is_some_and(|f| !f.is_finite() || f <= 0.0))
        {
            return Err(JobStoreError::Decode {
                path: self.status_path(id),
                message: "invalid worker progress".into(),
            });
        }
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        if record.state.is_terminal() {
            return Ok(record);
        }
        record.beat();
        if let Some(value) = progress {
            record.progress = Some(value);
        }
        self.write_status(&record)?;
        Ok(record)
    }

    /// Publishes an outcome and terminal state in the same cancellation transaction.
    ///
    /// A cancellation that acquired the metadata lock first discards the valid
    /// result and publishes only a diagnostic cancellation marker. If completion
    /// won, subsequent cancellation requests preserve the completed artifact.
    ///
    /// # Errors
    /// Returns store errors or rejects publication from a nonrunning state.
    pub fn finish(
        &self,
        id: &str,
        outcome: Result<serde_json::Value, String>,
    ) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        let (next, result) = if record.state == JobState::Cancelling {
            (
                JobState::Cancelled,
                serde_json::json!({"cancelled":true,"diagnostic_only":true}),
            )
        } else if record.state == JobState::Running {
            match outcome {
                Ok(value) => (JobState::Completed, value),
                Err(error) => (
                    JobState::Failed,
                    serde_json::json!({"error":error,"diagnostic_only":true}),
                ),
            }
        } else {
            return Err(JobServiceError::IllegalTransition {
                from: record.state,
                to: JobState::Completed,
            }
            .into());
        };
        self.write_result_unlocked(id, &result)?;
        record.transition(next)?;
        self.write_status(&record)?;
        Ok(record)
    }

    /// Finds a job by project, study, and exact input bytes.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] when the store cannot be scanned.
    pub fn find_by_input(
        &self,
        project_name: &str,
        study_id: &str,
        input_snapshot: &[u8],
    ) -> Result<Option<JobRecord>, JobStoreError> {
        let probe = JobRecord::queued("probe", project_name, study_id, input_snapshot);
        Ok(self.list()?.into_iter().find(|record| {
            record.project_name == project_name
                && record.study_id == study_id
                && record.input_hash == probe.input_hash
        }))
    }

    /// Writes the terminal result document for a job.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] when the job is unknown or the
    /// result cannot be encoded or written.
    pub fn write_result(&self, id: &str, result: &serde_json::Value) -> Result<(), JobStoreError> {
        let _lock = self.metadata_lock()?;
        self.write_result_unlocked(id, result)
    }

    fn write_result_unlocked(
        &self,
        id: &str,
        result: &serde_json::Value,
    ) -> Result<(), JobStoreError> {
        validate_job_id(id)?;
        if !self.job_dir(id).exists() {
            return Err(JobStoreError::UnknownJob(id.to_owned()));
        }
        let path = self.job_dir(id).join("result.json");
        let bytes = serde_json::to_vec_pretty(result).map_err(|error| JobStoreError::Decode {
            path: path.clone(),
            message: error.to_string(),
        })?;
        write_atomically(&path, &bytes)
    }

    /// Recovers abandoned execution after acquiring exclusive ownership.
    ///
    /// Acquires the same exclusive lease as execution workers, preventing
    /// recovery while any worker can publish. Only the execution supervisor
    /// calls this after a confirmed restart; client connections and history
    /// refreshes never trigger recovery. Pending cancellation discards private
    /// staging and becomes cancelled; other abandoned execution is interrupted.
    /// Queued inputs and completed artifacts remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`JobStoreError`] if records cannot be read or updated.
    pub fn recover_after_restart(&self) -> Result<(), JobStoreError> {
        let lease = self.execution_lease()?;
        self.recover_quiescent(&lease)
    }

    /// Requires this store's execution lease; queued inputs are retained.
    pub(crate) fn recover_quiescent(&self, owner: &ExecutionLease) -> Result<(), JobStoreError> {
        if owner.root != self.root {
            return Err(JobStoreError::Decode {
                path: self.root.clone(),
                message: "Recovery execution lease belongs to another store".into(),
            });
        }
        let _lock = self.metadata_lock()?;
        for mut record in self.list_unlocked()? {
            if record.state == JobState::Cancelling {
                self.discard_staging(&record.id)?;
                self.write_result_unlocked(
                    &record.id,
                    &serde_json::json!({"cancelled":true,"diagnostic_only":true}),
                )?;
                record.transition(JobState::Cancelled)?;
                self.write_status(&record)?;
            } else if record.state == JobState::Running {
                self.discard_staging(&record.id)?;
                record.mark_interrupted_on_restart();
                self.write_status(&record)?;
            }
        }
        Ok(())
    }

    fn metadata_lock(&self) -> Result<std::fs::File, JobStoreError> {
        let path = self.root.join("metadata.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|source| JobStoreError::Io {
                path: path.clone(),
                source,
            })?;
        file.lock()
            .map_err(|source| JobStoreError::Io { path, source })?;
        Ok(file)
    }

    fn next_sequence(&self) -> Result<u64, JobStoreError> {
        let path = self.root.join("admission-sequence.json");
        let previous = match std::fs::read(&path) {
            Ok(bytes) => {
                serde_json::from_slice::<u64>(&bytes).map_err(|e| JobStoreError::Decode {
                    path: path.clone(),
                    message: e.to_string(),
                })?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => self
                .list_unlocked()?
                .iter()
                .map(|r| r.sequence)
                .max()
                .unwrap_or(0),
            Err(source) => return Err(JobStoreError::Io { path, source }),
        };
        let next = previous
            .checked_add(1)
            .ok_or_else(|| JobStoreError::Decode {
                path: path.clone(),
                message: "admission sequence exhausted".into(),
            })?;
        write_atomically(&path, next.to_string().as_bytes())?;
        Ok(next)
    }

    fn job_dir(&self, id: &str) -> std::path::PathBuf {
        self.root.join(id)
    }

    fn status_path(&self, id: &str) -> std::path::PathBuf {
        self.job_dir(id).join("status.json")
    }

    fn write_status(&self, record: &JobRecord) -> Result<(), JobStoreError> {
        let path = self.status_path(&record.id);
        let bytes = serde_json::to_vec_pretty(record).map_err(|error| JobStoreError::Decode {
            path: path.clone(),
            message: error.to_string(),
        })?;
        write_atomically(&path, &bytes)
    }
}

fn validate_job_id(id: &str) -> Result<(), JobStoreError> {
    let valid = !id.is_empty()
        && id != "."
        && id != ".."
        && id != "incoming"
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if valid {
        Ok(())
    } else {
        Err(JobStoreError::InvalidJobId(id.to_owned()))
    }
}

pub(crate) fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> Result<(), JobStoreError> {
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, bytes).map_err(|source| JobStoreError::Io {
        path: temporary.clone(),
        source,
    })?;
    std::fs::rename(&temporary, path).map_err(|source| JobStoreError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Errors returned by the Workbench job service.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JobServiceError {
    /// A lifecycle transition was attempted from a terminal state.
    #[error("illegal job transition from {from:?} to {to:?}")]
    IllegalTransition {
        /// State the job was in.
        from: JobState,
        /// State that was requested.
        to: JobState,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_creates_a_distinct_request_and_preserves_terminal_source() {
        let dir = tempfile::tempdir().expect("directory");
        let store = JobStore::open(dir.path()).expect("store");
        let snapshot =
            include_bytes!("../../../../reference/speaker/l150/crossover-campaign-demo.json");
        store
            .submit("source", "p", "radiation-neutral", snapshot)
            .expect("source");
        assert!(
            store.submit_resume("source", "new").is_err(),
            "live source rejected"
        );
        store.request_cancel("source").expect("cancel queued");
        assert!(
            store.submit_resume("source", "new").is_err(),
            "missing checkpoint rejected"
        );
        let checkpoint = store.job_dir("source").join("campaign.checkpoint.json");
        std::fs::write(&checkpoint, b"opaque-executor-owned-checkpoint").expect("checkpoint");
        let original = store.load("source").expect("source");
        let next = store.submit_resume("source", "new").expect("resume");
        assert_eq!(next.input_hash, original.input_hash);
        assert_eq!(next.state, JobState::Queued);
        assert!(next.sequence > original.sequence);
        assert_eq!(store.load("source").expect("unchanged"), original);
        assert_eq!(
            std::fs::read(&checkpoint).expect("source checkpoint"),
            std::fs::read(store.job_dir("new").join("campaign.resume.snapshot"))
                .expect("immutable resume source")
        );
        assert_eq!(
            store.submit_resume("source", "new").expect("idempotent"),
            next
        );
        assert_eq!(
            store
                .submit("new", "p", "radiation-neutral", snapshot)
                .expect("worker claims admission"),
            next
        );
        assert!(store.submit_resume("source", "../escape").is_err());
        assert!(store.submit_resume("source", "source").is_err());
        std::fs::write(store.job_dir("source").join("input.snapshot"), b"changed").expect("tamper");
        assert!(store.submit_resume("source", "bad").is_err());
        assert!(!store.status_path("bad").exists());
    }

    #[test]
    fn identical_inputs_share_a_hash() {
        let first = JobRecord::queued("a", "p", "s", b"input");
        let second = JobRecord::queued("b", "p", "s", b"input");
        assert_eq!(first.input_hash, second.input_hash);
        assert_ne!(
            first.input_hash,
            JobRecord::queued("c", "p", "s", b"other").input_hash
        );
    }

    #[test]
    fn staging_is_not_a_job_and_partial_unadmitted_submission_can_be_retried() {
        let (store, root) = scratch_store("staging");
        std::fs::create_dir(root.join("incoming")).expect("staging");
        std::fs::create_dir(root.join("partial")).expect("unadmitted directory");
        std::fs::write(root.join("partial/input.snapshot"), b"torn").expect("partial");
        assert!(store.list().expect("history").is_empty());
        store
            .submit("partial", "p", "s", b"complete")
            .expect("retry");
        assert_eq!(
            std::fs::read(root.join("partial/input.snapshot")).expect("snapshot"),
            b"complete"
        );
        assert_eq!(store.list().expect("history").len(), 1);
        assert!(
            store
                .submit("partial", "p", "another-study", b"complete")
                .is_err()
        );
        std::fs::write(root.join("partial/status.json"), b"malformed").expect("corrupt");
        assert!(
            store.list().is_err(),
            "a corrupt admitted job must stay visible as an error"
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn admission_order_survives_random_job_names_and_store_reopen() {
        let (store, root) = scratch_store("admission-order");
        let first = store.submit("z-first", "p", "s", b"input").expect("first");
        let second = store.submit("a-next", "p", "s", b"input").expect("second");
        assert!(second.sequence > first.sequence);
        assert_eq!(
            store
                .submit("z-first", "p", "s", b"input")
                .expect("reconnect")
                .sequence,
            first.sequence
        );
        let reopened = JobStore::open(&root).expect("reopen");
        let records = reopened.list().expect("admission order");
        assert_eq!(
            records.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            ["z-first", "a-next"]
        );
        assert!(
            reopened
                .submit("middle-last", "p", "s", b"input")
                .expect("next admission")
                .sequence
                > second.sequence
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn queue_admission_is_bounded_but_reconnects_and_cancellation_remain_available() {
        let (store, root) = scratch_store("queue-bound");
        for i in 0..128 {
            store
                .submit(&format!("queued-{i}"), "p", "s", b"input")
                .expect("bounded admission");
        }
        assert!(matches!(
            store.submit("overflow", "p", "s", b"input"),
            Err(JobStoreError::QueueFull(128))
        ));
        assert_eq!(
            store
                .submit("queued-0", "p", "s", b"input")
                .expect("reconnect at capacity")
                .id,
            "queued-0"
        );
        store.request_cancel("queued-0").expect("cancel queued");
        store
            .submit("after-cancel", "p", "s", b"input")
            .expect("released queue slot");
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn cancellation_wins_publication_without_losing_concurrent_heartbeats() {
        let (store, root) = scratch_store("cancel-race");
        store.submit("active", "p", "s", b"input").expect("submit");
        assert!(store.start_queued("active").expect("start"));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let client = store.clone();
                scope.spawn(move || {
                    for _ in 0..25 {
                        client.beat("active").expect("heartbeat");
                    }
                });
            }
            store.request_cancel("active").expect("cancel");
        });
        let record = store.load("active").expect("record");
        assert_eq!(
            record.heartbeat, 100,
            "updates must not be lost across store handles"
        );
        assert_eq!(record.state, JobState::Cancelling);
        let done = store
            .finish("active", Ok(serde_json::json!({"scientific_response":42})))
            .expect("finish");
        assert_eq!(done.state, JobState::Cancelled);
        let result: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("active/result.json")).expect("diagnostic"),
        )
        .expect("json");
        assert_eq!(result["diagnostic_only"], true);
        assert!(result.get("scientific_response").is_none());
        assert_eq!(store.beat("active").expect("late monitor"), done);
        assert_eq!(store.request_cancel("active").expect("repeat cancel"), done);
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn completed_results_survive_late_cancellation_and_queued_cancel_prevents_start() {
        let (store, root) = scratch_store("cancel-boundary");
        store.submit("done", "p", "s", b"input").expect("submit");
        store.start_queued("done").expect("start");
        let done = store
            .finish("done", Ok(serde_json::json!({"response":1})))
            .expect("finish");
        let bytes = std::fs::read(root.join("done/result.json")).expect("result");
        assert_eq!(store.request_cancel("done").expect("late cancel"), done);
        assert_eq!(
            std::fs::read(root.join("done/result.json")).expect("preserved result"),
            bytes
        );
        store.submit("queued", "p", "s", b"input").expect("submit");
        assert_eq!(
            store.request_cancel("queued").expect("cancel").state,
            JobState::Cancelled
        );
        assert!(
            !store
                .start_queued("queued")
                .expect("cancelled cannot start")
        );
        assert!(!root.join("queued/result.json").exists());
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn lifecycle_and_restart_reconciliation() {
        let mut job = JobRecord::queued("a", "p", "s", b"input");
        job.transition(JobState::Running)
            .expect("queued to running");
        job.beat();
        assert_eq!(job.heartbeat, 1);
        assert!(job.mark_interrupted_on_restart());
        assert_eq!(job.state, JobState::Interrupted);
        assert!(job.transition(JobState::Running).is_err());
        let mut done = JobRecord::queued("b", "p", "s", b"input");
        done.transition(JobState::Running).expect("running");
        done.transition(JobState::Completed).expect("completed");
        assert!(!done.mark_interrupted_on_restart());
    }

    fn scratch_store(test_name: &str) -> (JobStore, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "sonium-job-store-{test_name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let store = JobStore::open(&root).expect("open scratch store");
        (store, root)
    }

    #[test]
    fn execution_lease_excludes_workers_and_restart_recovery() {
        let (store, root) = scratch_store("lease");
        store.submit("active", "p", "s", b"input").expect("submit");
        let lease = store.execution_lease().expect("worker ownership");
        store
            .transition("active", JobState::Running)
            .expect("running");
        let client = JobStore::open(&root).expect("client open");
        assert!(matches!(client.execution_lease(), Err(JobStoreError::Busy)));
        assert!(matches!(
            client.recover_after_restart(),
            Err(JobStoreError::Busy)
        ));
        assert_eq!(client.list().expect("history")[0].state, JobState::Running);
        drop(lease);
        client
            .recover_after_restart()
            .expect("recovery after worker exit");
        assert_eq!(
            store.load("active").expect("recovered").state,
            JobState::Interrupted
        );
        drop(store);
        drop(client);
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn execution_lease_drop_releases_ownership_despite_a_duplicated_descriptor() {
        let (store, root) = scratch_store("lease-duplicate");
        let owner = store.execution_lease().expect("first owner");
        // A duplicate shares the open-file description, as a descriptor
        // inherited during a concurrent fork before close-on-exec would.
        let duplicate = owner.file.try_clone().expect("duplicate descriptor");
        drop(owner);
        let next_owner = store.execution_lease().expect("owner explicitly released");
        drop(duplicate);
        assert!(matches!(store.execution_lease(), Err(JobStoreError::Busy)));
        drop(next_owner);
        store.recover_after_restart().expect("quiescent recovery");
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn store_submit_is_idempotent_and_conflicts_fail_closed() {
        let (store, root) = scratch_store("submit");
        let first = store.submit("job-1", "p", "s", b"input").expect("submit");
        let second = store.submit("job-1", "p", "s", b"input").expect("resubmit");
        assert_eq!(first, second);
        assert_eq!(store.list().expect("list").len(), 1);
        assert!(matches!(
            store.submit("job-1", "p", "s", b"different"),
            Err(JobStoreError::ConflictingJobId { .. })
        ));
        assert!(matches!(
            store.submit("../escape", "p", "s", b"input"),
            Err(JobStoreError::InvalidJobId(_))
        ));
        assert_eq!(
            store
                .find_by_input("p", "s", b"input")
                .expect("find")
                .map(|r| r.id),
            Some("job-1".to_owned())
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn store_reopen_preserves_running_jobs_until_explicit_recovery() {
        let (store, root) = scratch_store("persist");
        store.submit("job-1", "p", "s", b"input").expect("submit");
        let running = store.transition("job-1", JobState::Running).expect("run");
        assert_eq!(running.state, JobState::Running);
        store.beat("job-1").expect("heartbeat");
        // A history client opening the store must not interrupt the worker.
        let reopened = JobStore::open(&root).expect("reopen");
        assert_eq!(
            reopened.list().expect("history"),
            store.list().expect("worker")
        );
        assert_eq!(
            reopened.load("job-1").expect("load").state,
            JobState::Running
        );
        assert_eq!(reopened.load("job-1").expect("load").heartbeat, 1);
        store
            .transition("job-1", JobState::Completed)
            .expect("worker can finish");
        reopened
            .submit("job-2", "p", "s", b"other")
            .expect("queued job");
        reopened.recover_after_restart().expect("confirmed restart");
        assert_eq!(
            reopened.load("job-1").expect("completed job").state,
            JobState::Completed
        );
        assert_eq!(
            reopened.load("job-2").expect("retained queued job").state,
            JobState::Queued
        );
        reopened
            .recover_after_restart()
            .expect("idempotent recovery");
        assert!(
            reopened
                .start_queued("job-2")
                .expect("queued work may resume")
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }
}
