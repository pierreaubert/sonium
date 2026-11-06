//! Execution-owned object staging and cancellation-ordered manifest publication.

// Rust guideline compliant 2026-10-09

use super::{
    ExecutionLease, JobRecord, JobServiceError, JobState, JobStore, JobStoreError, validate_job_id,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
};

/// Workbench object budget, separate from the existing result document budget.
const MAX_OBJECT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Compact scientific metadata stays bounded even with the fixed display cache.
const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
/// Bound hashing buffers without retaining complete scientific originals.
const BUFFER_BYTES: usize = 64 * 1024;

/// Exact identity of one complete, externally stored scientific object.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ArtifactId {
    /// Lowercase content digest; the object path is derived, never supplied.
    pub sha256: String,
    /// Complete byte count, checked before publication.
    pub bytes: u64,
}

/// Private writable staging tied to one live execution owner and immutable job.
#[derive(Debug)]
pub struct ArtifactStage<'owner> {
    owner: &'owner ExecutionLease,
    job_id: String,
    input_hash: String,
    file: tempfile::NamedTempFile,
    written: u64,
}

/// Sealed original with no public write handle, retaining its execution owner.
#[derive(Debug)]
pub struct ReadyArtifact<'owner> {
    stage: ArtifactStage<'owner>,
    identity: ArtifactId,
}

fn invalid(path: &Path, message: &str) -> JobStoreError {
    JobStoreError::Decode {
        path: path.to_owned(),
        message: message.into(),
    }
}
fn io(path: &Path, source: std::io::Error) -> JobStoreError {
    JobStoreError::Io {
        path: path.to_owned(),
        source,
    }
}
fn directory(path: &Path) -> Result<bool, JobStoreError> {
    let created = match std::fs::create_dir(path) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(e) => return Err(io(path, e)),
    };
    if !std::fs::symlink_metadata(path)
        .map_err(|e| io(path, e))?
        .file_type()
        .is_dir()
    {
        return Err(invalid(
            path,
            "Artifact directory must not be a symlink or non-directory",
        ));
    }
    Ok(created)
}

impl<'owner> ArtifactStage<'owner> {
    /// Borrow only writable bytes; filesystem handles and paths remain private.
    pub fn writer(&mut self) -> &mut dyn Write {
        self
    }

    /// Rewind staging for executor-specific scientific verification before sealing.
    ///
    /// # Errors
    /// Returns a seek failure; no object or manifest is published.
    pub fn reader(&mut self) -> Result<&mut dyn Read, JobStoreError> {
        self.file
            .as_file_mut()
            .rewind()
            .map_err(|e| io(self.file.path(), e))?;
        Ok(self.file.as_file_mut())
    }

    /// Seal exact bytes, removing staging automatically on mismatch or failure.
    ///
    /// The executor must separately verify scientific payload-to-object/source
    /// binding. This generic store checks byte integrity and execution identity.
    ///
    /// # Errors
    /// Rejects unsafe digests, over-budget/missing/changed bytes or storage errors.
    pub fn seal(
        mut self,
        sha256: &str,
        bytes: u64,
    ) -> Result<ReadyArtifact<'owner>, JobStoreError> {
        if sha256.len() != 64
            || !sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            || bytes == 0
            || bytes > MAX_OBJECT_BYTES
        {
            return Err(invalid(
                self.file.path(),
                "Invalid original object digest or byte budget",
            ));
        }
        self.file
            .as_file()
            .sync_all()
            .map_err(|e| io(self.file.path(), e))?;
        self.file
            .as_file_mut()
            .rewind()
            .map_err(|e| io(self.file.path(), e))?;
        let mut digest = Sha256::new();
        let mut count = 0u64;
        let mut buffer = [0u8; BUFFER_BYTES];
        let mut reader = Read::by_ref(self.file.as_file_mut()).take(bytes + 1);
        loop {
            let n = reader
                .read(&mut buffer)
                .map_err(|e| invalid(Path::new("staged object"), &e.to_string()))?;
            if n == 0 {
                break;
            }
            digest.update(&buffer[..n]);
            count += n as u64;
        }
        if count != bytes || format!("{:x}", digest.finalize()) != sha256 {
            return Err(invalid(
                self.file.path(),
                "Original object length or digest changed before sealing",
            ));
        }
        Ok(ReadyArtifact {
            stage: self,
            identity: ArtifactId {
                sha256: sha256.into(),
                bytes,
            },
        })
    }
}
impl Write for ArtifactStage<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() as u64 > MAX_OBJECT_BYTES.saturating_sub(self.written) {
            return Err(std::io::Error::other(
                "Staged object exceeds its byte budget",
            ));
        }
        let count = self.file.as_file_mut().write(bytes)?;
        self.written += count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.as_file_mut().flush()
    }
}

impl ReadyArtifact<'_> {
    /// Rewind a sealed original for read-only publication preparation.
    ///
    /// # Errors
    /// Returns a seek failure without exposing storage paths or writable handles.
    pub fn reader(&mut self) -> Result<&mut dyn Read, JobStoreError> {
        self.stage.reader()
    }

    /// Inspect immutable identity without exposing storage or writable handles.
    pub fn identity(&self) -> &ArtifactId {
        &self.identity
    }
}

struct Published {
    path: Option<PathBuf>,
    directory: Option<PathBuf>,
    manifest: Option<PathBuf>,
    keep: bool,
}
impl Drop for Published {
    fn drop(&mut self) {
        if !self.keep {
            if let Some(path) = &self.manifest {
                let _ = std::fs::remove_file(path);
            }
            if let Some(path) = &self.path {
                let _ = std::fs::remove_file(path);
            }
            if let Some(path) = &self.directory {
                let _ = std::fs::remove_dir(path);
            }
        }
    }
}
struct Encoded {
    bytes: Vec<u8>,
    limit: usize,
}
impl Write for Encoded {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other(
                "Sealed result exceeds its encoded byte budget",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl JobStore {
    /// Removes only private regular staging files under exclusive recovery ownership.
    ///
    /// The caller holds this store's execution lease and metadata lock. Validate
    /// all entries before deleting any; unexpected directories or links require
    /// explicit repair rather than recursive deletion outside the job boundary.
    pub(super) fn discard_staging(&self, id: &str) -> Result<(), JobStoreError> {
        validate_job_id(id)?;
        let job = self.job_dir(id);
        if !std::fs::symlink_metadata(&job)
            .map_err(|e| io(&job, e))?
            .file_type()
            .is_dir()
        {
            return Err(invalid(&job, "Recovery job directory must be regular"));
        }
        let folder = job.join(".artifact-staging");
        match std::fs::symlink_metadata(&folder) {
            Ok(info) if info.file_type().is_dir() => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(io(&folder, e)),
            Ok(_) => {
                return Err(invalid(
                    &folder,
                    "Recovery staging must be a regular directory",
                ));
            }
        }
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&folder).map_err(|e| io(&folder, e))? {
            let entry = entry.map_err(|e| io(&folder, e))?;
            let path = entry.path();
            if !entry.file_type().map_err(|e| io(&path, e))?.is_file() {
                return Err(invalid(
                    &path,
                    "Recovery staging entries must be regular files",
                ));
            }
            files.push(path);
        }
        for path in files {
            std::fs::remove_file(&path).map_err(|e| io(&path, e))?;
        }
        Ok(())
    }

    /// Reserve private original-object staging under a running job's execution lease.
    ///
    /// The lease borrow outlives staging, sealing and publication. Writing and
    /// expensive verification do not hold the job metadata/cancellation lock.
    ///
    /// # Errors
    /// Rejects foreign owners, unsafe/missing/nonrunning jobs or unsafe storage.
    pub fn stage_artifact<'owner>(
        &self,
        owner: &'owner ExecutionLease,
        id: &str,
    ) -> Result<ArtifactStage<'owner>, JobStoreError> {
        validate_job_id(id)?;
        if owner.root != self.root {
            return Err(invalid(
                &self.root,
                "Execution lease belongs to another store",
            ));
        }
        let _lock = self.metadata_lock()?;
        let record = self.load_unlocked(id)?;
        if record.state != JobState::Running {
            return Err(JobServiceError::IllegalTransition {
                from: record.state,
                to: JobState::Completed,
            }
            .into());
        }
        let job = self.job_dir(id);
        if !std::fs::symlink_metadata(&job)
            .map_err(|e| io(&job, e))?
            .file_type()
            .is_dir()
        {
            return Err(invalid(&job, "Artifact job directory must be regular"));
        }
        let folder = job.join(".artifact-staging");
        directory(&folder)?;
        let file = tempfile::NamedTempFile::new_in(&folder).map_err(|e| io(&folder, e))?;
        Ok(ArtifactStage {
            owner,
            job_id: id.into(),
            input_hash: record.input_hash,
            file,
            written: 0,
        })
    }

    /// Commit a sealed object and compact manifest in the cancellation transaction.
    ///
    /// The executor validates its scientific manifest and source before this call.
    /// A prior cancellation publishes only a diagnostic marker and drops staging.
    /// Completion moves the object without replacement, then publishes metadata
    /// and terminal status. Normal publication failures remove the new object.
    /// No power-loss or hostile concurrent filesystem-writer guarantee is made.
    ///
    /// # Errors
    /// Rejects foreign job/store identities, terminal states, oversized metadata,
    /// existing objects/unsafe directories and filesystem publication failures.
    pub fn finish_artifact(
        &self,
        id: &str,
        ready: ReadyArtifact<'_>,
        result: &serde_json::Value,
    ) -> Result<JobRecord, JobStoreError> {
        self.finish_sealed(id, ready, result, true, JobState::Completed)
    }

    /// Commit a bounded legacy inline result while retaining original ownership.
    ///
    /// The executor separately verifies scientific binding. Pretty encoding is
    /// bounded to the existing result limit outside the cancellation lock. Prior
    /// cancellation discards both representations; successful inline completion
    /// removes private staging without publishing an unused external object.
    ///
    /// # Errors
    /// Rejects foreign identities, terminal states, oversized encoding, existing
    /// result files and publication failures; normal errors remove new output.
    pub fn finish_inline_artifact(
        &self,
        id: &str,
        ready: ReadyArtifact<'_>,
        result: &serde_json::Value,
    ) -> Result<JobRecord, JobStoreError> {
        self.finish_sealed(id, ready, result, false, JobState::Completed)
    }

    /// Retain sealed diagnostic originals while keeping the owning study failed.
    ///
    /// Cancellation still wins under the same metadata transaction and discards
    /// the object. Scientific source binding remains the executor's obligation.
    ///
    /// # Errors
    /// Rejects non-diagnostic payloads and the same ownership, budget and storage
    /// failures as complete publication. It never creates a completed job.
    pub fn finish_failed_artifact(
        &self,
        id: &str,
        ready: ReadyArtifact<'_>,
        result: &serde_json::Value,
    ) -> Result<JobRecord, JobStoreError> {
        if result["diagnostic_only"] != true
            || result["error"].as_str().is_none_or(|s| s.trim().is_empty())
        {
            return Err(invalid(
                &self.job_dir(id),
                "Failed evidence requires an explicit diagnostic error",
            ));
        }
        self.finish_sealed(id, ready, result, true, JobState::Failed)
    }

    fn finish_sealed(
        &self,
        id: &str,
        ready: ReadyArtifact<'_>,
        result: &serde_json::Value,
        external: bool,
        terminal: JobState,
    ) -> Result<JobRecord, JobStoreError> {
        validate_job_id(id)?;
        if ready.stage.owner.root != self.root || ready.stage.job_id != id {
            return Err(invalid(
                &self.root,
                "Sealed artifact belongs to another execution store or job",
            ));
        }
        let mut encoded = Encoded {
            bytes: Vec::new(),
            limit: if external {
                MAX_MANIFEST_BYTES
            } else {
                sonium_speaker_contract::report_bundle::MAX_REPORT_RESULT_BYTES
            },
        };
        let encoding = if external {
            serde_json::to_writer(&mut encoded, result)
        } else {
            serde_json::to_writer_pretty(&mut encoded, result)
        }
        .map_err(|e| invalid(&self.job_dir(id), &e.to_string()));
        let _lock = self.metadata_lock()?;
        let mut record = self.load_unlocked(id)?;
        if ready.stage.input_hash != record.input_hash {
            return Err(invalid(
                &self.job_dir(id),
                "Sealed artifact input identity changed",
            ));
        }
        if record.state == JobState::Cancelling {
            self.write_result_unlocked(
                id,
                &serde_json::json!({"cancelled":true,"diagnostic_only":true}),
            )?;
            record.transition(JobState::Cancelled)?;
            self.write_status(&record)?;
            return Ok(record);
        }
        if record.state != JobState::Running {
            return Err(JobServiceError::IllegalTransition {
                from: record.state,
                to: terminal,
            }
            .into());
        }
        encoding?;
        let mut published = Published {
            path: None,
            directory: None,
            manifest: None,
            keep: false,
        };
        if external {
            let objects = self.job_dir(id).join("objects");
            let created = directory(&objects)?;
            published.directory = created.then_some(objects.clone());
            let path = objects.join(&ready.identity.sha256);
            ready
                .stage
                .file
                .persist_noclobber(&path)
                .map_err(|e| io(&path, e.error))?;
            published.path = Some(path);
            #[cfg(unix)]
            File::open(&objects)
                .and_then(|f| f.sync_all())
                .map_err(|e| io(&objects, e))?;
        }
        let result_path = self.job_dir(id).join("result.json");
        let mut temporary =
            tempfile::NamedTempFile::new_in(self.job_dir(id)).map_err(|e| io(&result_path, e))?;
        temporary
            .write_all(&encoded.bytes)
            .map_err(|e| io(&result_path, e))?;
        temporary
            .as_file()
            .sync_all()
            .map_err(|e| io(&result_path, e))?;
        temporary
            .persist_noclobber(&result_path)
            .map_err(|e| io(&result_path, e.error))?;
        published.manifest = Some(result_path);
        #[cfg(unix)]
        File::open(self.job_dir(id))
            .and_then(|f| f.sync_all())
            .map_err(|e| io(&self.job_dir(id), e))?;
        record.transition(terminal)?;
        self.write_status(&record)?;
        published.keep = true;
        Ok(record)
    }
}
