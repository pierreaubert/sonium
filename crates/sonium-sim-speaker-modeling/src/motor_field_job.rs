//! Bind streamed motor production to an immutable job and execution owner.

// Rust guideline compliant 2026-10-09

use crate::job_service::{ExecutionLease, JobStore, ReadyArtifact};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::ProjectDocument,
    motor_field_artifact::{Artifact, IO_CHUNK_BYTES},
    report_bundle::MAX_REPORT_INPUT_BYTES,
};
use std::io::{BufWriter, Read};

/// Prepare a complete original for atomic job-service publication.
///
/// Snapshot identity and decoded science must match the owning job before any
/// solve. Full field production, scientific replay and byte sealing happen off
/// the metadata lock; cancellation may win before the caller commits completion.
/// No original field string is accumulated or payload limit raised.
///
/// # Errors
/// Rejects wrong job/study/source/snapshot, foreign execution owners, unsupported
/// motor solves, changed original bindings and storage/byte-integrity failures.
pub fn execute_staged<'owner>(
    store: &JobStore,
    owner: &'owner ExecutionLease,
    id: &str,
    document: &ProjectDocument,
    study_id: &str,
) -> Result<(ReadyArtifact<'owner>, Artifact), String> {
    let record = store.load(id).map_err(|e| e.to_string())?;
    if record.study_id != study_id {
        return Err("Motor artifact study differs from its owning job".into());
    }
    let path = store.root().join(id).join("input.snapshot");
    let info = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
    if !info.file_type().is_file() || info.len() > MAX_REPORT_INPUT_BYTES as u64 {
        return Err("Owning job input is not a regular bounded snapshot".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_REPORT_INPUT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > MAX_REPORT_INPUT_BYTES
        || format!("{:x}", Sha256::digest(&bytes)) != record.input_hash
    {
        return Err("Owning job input bytes changed".into());
    }
    let saved = ProjectDocument::decode(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if saved != *document {
        return Err("Motor artifact document differs from the immutable job snapshot".into());
    }
    drop(saved);
    drop(bytes);
    let mut stage = store.stage_artifact(owner, id).map_err(|e| e.to_string())?;
    let artifact = {
        let mut writer = BufWriter::with_capacity(IO_CHUNK_BYTES, stage.writer());
        super::execute_to_writer(document, study_id, &mut writer)?
    };
    artifact.validate_with(|_| stage.reader().map_err(|e| e.to_string()))?;
    let ready = stage
        .seal(&artifact.metadata.field_sha256, artifact.field_bytes)
        .map_err(|e| e.to_string())?;
    Ok((ready, artifact))
}
