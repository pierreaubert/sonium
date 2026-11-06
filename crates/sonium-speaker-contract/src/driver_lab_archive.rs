//! Immutable original Driver Lab results and explicitly derived canonical settings.
//!
//! Validation checks declared settings, display structure and retained identity.
//! It does not authenticate an old producer or recompute its scientific values.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ImportRecord, ProjectDocument},
    lab::ResultData,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Original saved-result format, independently of current worker job identity.
pub const FORMAT: &str = "sonium-driver-lab-archive-v1";
/// Same64 MiB original scientific-input/result envelope used by native readers.
pub const MAX_ORIGINAL_BYTES: usize = 64 * 1024 * 1024;

/// Exact self-described historical output, without invented job or producer identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverLabArchive {
    pub format: String,
    pub schema_version: u32,
    pub result_sha256: String,
    pub original_result_json: String,
}

fn original(raw: &str) -> Result<ResultData, String> {
    if raw.len() > MAX_ORIGINAL_BYTES {
        return Err("Driver Lab original exceeds64 MiB".into());
    }
    let value: serde_json::Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let fields = value
        .as_object()
        .ok_or("Driver Lab result must be an object")?;
    let allowed = [
        "schema_version",
        "physics_revision",
        "project",
        "actual_backend",
        "precision",
        "provenance",
        "elapsed_s",
        "frames",
        "surfaces",
        "curves",
        "metrics",
        "diagnostics",
    ];
    if fields.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(
            "Unsupported Driver Lab result field; original cannot be silently reinterpreted".into(),
        );
    }
    // Decode original text directly so duplicate known fields remain errors.
    let result: ResultData = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    crate::driver_lab::validate(&result.project)?;
    result.validate()?;
    Ok(result)
}

impl DriverLabArchive {
    /// Retain exact original bytes after structural and declared-settings checks.
    ///
    /// # Errors
    /// Rejects unsupported, malformed, oversized or out-of-domain saved results.
    pub fn from_original(raw: String) -> Result<Self, String> {
        original(&raw)?;
        Ok(Self {
            format: FORMAT.into(),
            schema_version: 1,
            result_sha256: format!("{:x}", Sha256::digest(raw.as_bytes())),
            original_result_json: raw,
        })
    }

    /// Recheck original identity and return its validated declared result.
    ///
    /// Hashes establish identity only. A new valid raw file remains self-described
    /// imported data rather than independently authenticated scientific evidence.
    ///
    /// # Errors
    /// Rejects changed format/schema/hash, malformed fields or unsupported settings.
    pub fn result(&self) -> Result<ResultData, String> {
        if self.format != FORMAT
            || self.schema_version != 1
            || self.result_sha256
                != format!("{:x}", Sha256::digest(self.original_result_json.as_bytes()))
        {
            return Err("Saved Driver Lab archive identity changed".into());
        }
        original(&self.original_result_json)
    }

    /// Derive editable canonical settings while retaining the full original result.
    ///
    /// The embedded project is reencoded; separate historical project-file bytes
    /// are unavailable here. Parameter strings and all original result bytes remain.
    /// No old result is admitted as a completed canonical job.
    ///
    /// # Errors
    /// Rejects changed originals and unsupported canonical settings/import capacity.
    pub fn document(&self) -> Result<ProjectDocument, String> {
        let result = self.result()?;
        let settings = serde_json::to_string_pretty(&result.project).map_err(|e| e.to_string())?;
        let mut document =
            ProjectDocument::from_driver_lab_json(&settings).map_err(|e| e.to_string())?;
        document.imports.push(ImportRecord {format:FORMAT.into(),original_json:self.original_result_json.clone(),gaps:vec![
            "Imported saved result: declared settings and display structure checked; producer and values are not independently authenticated or recomputed.".into(),
            "The embedded project is reencoded. Exact separate historical project-file bytes and job/history identity were not supplied.".into(),
            format!("Exact original result SHA-256: {}",self.result_sha256),
        ]});
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }
}
