//! Persistent defaults and immutable per-admission process policies.

// Rust guideline compliant 2026-10-09

use super::{
    AdmissionPolicy, JobRecord, JobState, JobStore, JobStoreError, validate_job_id,
    write_atomically,
};
use sonium_speaker_contract::job::ExecutionLimits;
use std::io::Read;

// A configuration contains one small scalar policy, never scientific arrays.
const MAX_DEFAULT_BYTES: u64 = 4096;

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Defaults {
    schema_version: u32,
    limits: Option<ExecutionLimits>,
}

impl JobStore {
    /// Caller holds the metadata lock; no running state precedes this receipt.
    pub(super) fn verify_start(&self, record: &JobRecord) -> Result<(), JobStoreError> {
        if let Some(requested) = record.execution_limits {
            let installed =
                crate::worker_limits::verify(requested).map_err(|source| JobStoreError::Io {
                    path: self.job_dir(&record.id),
                    source,
                })?;
            let receipt = serde_json::json!({"format":"sonium-worker-execution-limits-v1", "schema_version":1,
                "job_id":record.id,"input_hash":record.input_hash,"worker_pid":std::process::id(),
                "requested":requested,"installed":installed});
            let path = self.job_dir(&record.id).join("execution-limits.json");
            let bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| JobStoreError::Decode {
                path: path.clone(),
                message: e.to_string(),
            })?;
            write_atomically(&path, &bytes)?;
        }
        Ok(())
    }

    fn read_defaults(&self) -> Result<Option<ExecutionLimits>, JobStoreError> {
        let path = self.root.join("execution-defaults.json");
        let info = match std::fs::symlink_metadata(&path) {
            Ok(value) => value,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(JobStoreError::Io { path, source }),
        };
        if !info.file_type().is_file() || info.len() > MAX_DEFAULT_BYTES {
            return Err(JobStoreError::Decode {
                path,
                message: "Execution defaults must be a small regular file".into(),
            });
        }
        let mut bytes = Vec::new();
        std::fs::File::open(&path)
            .and_then(|file| file.take(MAX_DEFAULT_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|source| JobStoreError::Io {
                path: path.clone(),
                source,
            })?;
        if bytes.len() as u64 > MAX_DEFAULT_BYTES {
            return Err(JobStoreError::Decode {
                path,
                message: "Execution defaults exceed their byte bound".into(),
            });
        }
        let defaults: Defaults =
            serde_json::from_slice(&bytes).map_err(|e| JobStoreError::Decode {
                path: path.clone(),
                message: e.to_string(),
            })?;
        if defaults.schema_version != 1 {
            return Err(JobStoreError::Decode {
                path,
                message: "Unsupported execution-default version".into(),
            });
        }
        if let Some(limits) = defaults.limits {
            limits.validate().map_err(|message| JobStoreError::Decode {
                path,
                message: message.to_string(),
            })?;
        }
        Ok(defaults.limits)
    }

    /// Reads configured limits for future admissions without changing live jobs.
    ///
    /// # Errors
    /// Rejects corrupt, unknown, oversized or linked configuration files.
    pub fn execution_defaults(&self) -> Result<Option<ExecutionLimits>, JobStoreError> {
        let _lock = self.metadata_lock()?;
        self.read_defaults()
    }

    /// Persists limits for future jobs, retaining every existing job policy.
    ///
    /// # Errors
    /// Rejects invalid or unsupported configured limits and storage failures.
    pub fn set_execution_defaults(
        &self,
        limits: Option<ExecutionLimits>,
    ) -> Result<(), JobStoreError> {
        let path = self.root.join("execution-defaults.json");
        if let Some(limits) = limits {
            crate::worker_limits::validate(limits).map_err(|source| JobStoreError::Io {
                path: path.clone(),
                source,
            })?;
        }
        let _lock = self.metadata_lock()?;
        let bytes = serde_json::to_vec_pretty(&Defaults {
            schema_version: 1,
            limits,
        })
        .map_err(|e| JobStoreError::Decode {
            path: path.clone(),
            message: e.to_string(),
        })?;
        write_atomically(&path, &bytes)
    }

    /// Freezes defaults for new IDs and preserves existing policies on reconnect.
    ///
    /// # Errors
    /// Rejects unsupported limits, changed IDs, malformed defaults or store errors.
    pub fn submit_configured(
        &self,
        id: &str,
        project: &str,
        study: &str,
        input: &[u8],
    ) -> Result<JobRecord, JobStoreError> {
        validate_job_id(id)?;
        let _lock = self.metadata_lock()?;
        let policy = if self.status_path(id).exists() {
            AdmissionPolicy::PreserveExisting
        } else {
            AdmissionPolicy::Fixed(self.read_defaults()?)
        };
        self.submit_unlocked(id, project, study, input, None, policy)
    }

    /// Admits an explicit immutable policy, including an explicitly unlimited job.
    ///
    /// # Errors
    /// Rejects changed policy on an existing ID, invalid limits or store failures.
    pub fn submit_with_limits(
        &self,
        id: &str,
        project: &str,
        study: &str,
        input: &[u8],
        limits: Option<ExecutionLimits>,
    ) -> Result<JobRecord, JobStoreError> {
        let _lock = self.metadata_lock()?;
        self.submit_unlocked(
            id,
            project,
            study,
            input,
            None,
            AdmissionPolicy::Fixed(limits),
        )
    }

    /// Fails queued admission without executing work in the supervisor process.
    ///
    /// # Errors
    /// Returns record or publication failures; nonqueued records remain unchanged.
    pub(crate) fn fail_queued(&self, id: &str, error: String) -> Result<(), JobStoreError> {
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        if record.state == JobState::Queued {
            let failure = sonium_speaker_contract::execution_evidence::WorkerStartFailure {
                format: sonium_speaker_contract::execution_evidence::WORKER_START_FAILURE_FORMAT
                    .into(),
                schema_version: 1,
                job_id: record.id.clone(),
                input_hash: record.input_hash.clone(),
                requested_limits: record.execution_limits,
                detail: error.clone(),
            };
            self.write_result_unlocked(
                id,
                &serde_json::json!({"error":error,"diagnostic_only":true,"worker_start_failure":failure}),
            )?;
            record.transition(JobState::Failed)?;
            self.write_status(&record)?;
        }
        Ok(())
    }
}
