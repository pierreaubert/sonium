//! Complete spatial-only studies, separate from whole-workflow and failed evidence.

// Rust guideline compliant 2026-10-09

use crate::{
    studio_partial::{CHECKPOINT, Stage},
    studio_whole::{Run, Settings},
};
use sha2::{Digest, Sha256};

/// Discriminator binding completion to the spatial-only request mode.
pub const FORMAT: &str = "sonium-studio-spatial-artifact-v1";
/// Completion of this numerical model does not qualify the physical assembly.
pub const SCOPE: &str = "Completed distributed spatial-only study: consistent coil force, two-face acoustic feedback, original equations, fields and continuous bounds. Compact scalar, nonlinear bias, eddy, sector and auxiliary stages were not executed. Mesh, material, measured L150 accuracy and physical qualification remain unassessed.";

pub(crate) fn validate(run: &Run, settings: &Settings) -> Result<serde_json::Value, String> {
    if !settings.spatial_only || run.format != FORMAT || run.scope != SCOPE {
        return Err("Spatial-only completion differs from its frozen mode or scope".into());
    }
    let stage: Stage = serde_json::from_str(&run.report_json).map_err(|e| e.to_string())?;
    let originals = run
        .files
        .iter()
        .filter(|f| f.name != "whole-speaker-report.json")
        .cloned()
        .collect::<Vec<_>>();
    stage.validate(settings, &originals)?;
    let checkpoint = run
        .files
        .iter()
        .find(|f| f.name == CHECKPOINT)
        .ok_or("Original spatial checkpoint missing")?;
    if checkpoint.bytes != run.report_json.len() as u64
        || checkpoint.sha256 != format!("{:x}", Sha256::digest(run.report_json.as_bytes()))
    {
        return Err("Completed spatial report differs from original checkpoint".into());
    }
    serde_json::to_value(stage).map_err(|e| e.to_string())
}
