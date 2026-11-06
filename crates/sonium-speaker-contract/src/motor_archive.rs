//! Portable archives containing exact motor input and result artifacts.
//!
//! The envelope preserves original UTF-8 bytes, including complete fine/coarse
//! fields inside the result. Integrity and source binding are distinct from
//! independent equation recovery, convergence, material and hardware validation.
//! This module performs no filesystem access, worker admission or solver work.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    motor_field::{Definition, Metadata, ResultData, Study},
    report_bundle::{MAX_REPORT_INPUT_BYTES, MAX_REPORT_RESULT_BYTES},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Discriminator for source-bound static motor archives.
pub const FORMAT: &str = "sonium-motor-field-archive-v1";

/// Maximum encoded archive size supported by the native reader.
///
/// Valid source/result JSON needs at most two bytes per byte when escaped as
/// nested JSON strings. An additional64KiB bounds envelope metadata/formatting.
/// This does not increase the original64MiB input or128MiB result limits.
pub const MAX_ARCHIVE_BYTES: usize =
    2 * (MAX_REPORT_INPUT_BYTES + MAX_REPORT_RESULT_BYTES) + 64 * 1024;

/// Untrusted archive wire data, requiring validation before presentation.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    /// Stable envelope discriminator.
    pub format: String,
    /// Envelope schema, currently1.
    pub schema_version: u32,
    /// Recorded original completed-job identity; not an authenticity signature.
    pub job_id: String,
    /// Selected enabled motor study in the exact input snapshot.
    pub study_id: String,
    /// Exact original submitted UTF-8 JSON, including its whitespace.
    pub input_snapshot_json: String,
    /// SHA-256 of the exact input bytes.
    pub input_sha256: String,
    /// Exact original completed result UTF-8 JSON, including all field states.
    pub result_json: String,
    /// SHA-256 of the exact result bytes.
    pub result_sha256: String,
}

/// Bind a typed result to an enabled study and its physical motor.
///
/// Original field hashing/header checks can be expensive; run off the event loop.
/// This verifies producer-reported diagnostics without independently solving or
/// recovering the field equations and without inheriting qualification cohorts.
///
/// # Errors
/// Rejects invalid documents, disabled/wrong studies, changed physical/numerical
/// sources, invalid original-field bindings and failed producer closure checks.
pub fn bind_result(
    document: &ProjectDocument,
    study_id: &str,
    result: &ResultData,
) -> Result<(), String> {
    bind_source(document, study_id, &result.motor, &result.study)?;
    result.validate_binding().map_err(|e| e.to_string())
}

/// Bind external metadata to its selected source without validating field bytes.
///
/// This checks only source/settings/header identity. Callers must separately
/// verify complete original bytes before creating scientific evidence.
///
/// # Errors
/// Rejects invalid documents, disabled/wrong studies or changed source/header data.
pub fn bind_metadata(
    document: &ProjectDocument,
    study_id: &str,
    metadata: &Metadata,
) -> Result<(), String> {
    bind_source(document, study_id, &metadata.motor, &metadata.study)?;
    metadata.validate_header().map_err(|e| e.to_string())
}

fn bind_source(
    document: &ProjectDocument,
    study_id: &str,
    expected_motor: &Definition,
    expected_study: &Study,
) -> Result<(), String> {
    document.validate().map_err(|e| e.to_string())?;
    let selected = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("Enabled motor field study missing")?;
    let Some(StudyInputs::MotorField { study }) = &selected.inputs else {
        return Err("Selected study is not a static motor field study".into());
    };
    let motor = document
        .product
        .motors
        .iter()
        .find(|m| m.id == study.motor_id)
        .ok_or("Physical motor source missing")?;
    if *expected_motor != *motor || *expected_study != *study {
        return Err("Motor result belongs to different physical or numerical inputs".into());
    }
    Ok(())
}

impl Archive {
    /// Decode bound source and result while preserving the exact archived bytes.
    ///
    /// Hashes detect integrity/mixing errors; they do not authenticate job authors
    /// or establish physical accuracy. No external paths or services are opened.
    ///
    /// # Errors
    /// Rejects unsupported envelopes, invalid identities, oversized artifacts,
    /// changed hashes, malformed JSON and failed motor source/result bindings.
    pub fn validate(&self) -> Result<(ProjectDocument, ResultData), String> {
        if self.format != FORMAT
            || self.schema_version != 1
            || self.job_id.is_empty()
            || self.job_id.len() > 256
            || self.job_id == "."
            || self.job_id == ".."
            || !self
                .job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            || self.study_id.is_empty()
            || self.study_id.len() > 256
        {
            return Err("Unsupported motor archive format or identity".into());
        }
        if self.input_snapshot_json.len() > MAX_REPORT_INPUT_BYTES
            || self.result_json.len() > MAX_REPORT_RESULT_BYTES
        {
            return Err("Motor archive exceeds the original artifact byte limits".into());
        }
        if self.input_sha256 != format!("{:x}", Sha256::digest(self.input_snapshot_json.as_bytes()))
            || self.result_sha256 != format!("{:x}", Sha256::digest(self.result_json.as_bytes()))
        {
            return Err("Motor archive original artifact digest mismatch".into());
        }
        let document =
            ProjectDocument::decode(&self.input_snapshot_json).map_err(|e| e.to_string())?;
        let result: ResultData =
            serde_json::from_str(&self.result_json).map_err(|e| e.to_string())?;
        bind_result(&document, &self.study_id, &result)?;
        Ok((document, result))
    }
}
