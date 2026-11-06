//! Canonical guide jobs without changing physical-model ownership or solver gates.

// Rust guideline compliant 2026-10-09

use crate::{simulation::SimulationControl, waveguide_acoustics::AxisymmetricGuideStudy};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideResult, GuideRun},
};

/// Executes a snapshot-bound resolved guide with complete field retention.
///
/// # Errors
/// Rejects malformed/disabled/wrong-kind studies, failed geometry/solver gates or cancellation.
pub fn execute(
    document: &ProjectDocument,
    study_id: &str,
    input_snapshot_sha256: &str,
    control: Option<&SimulationControl>,
) -> Result<GuideRun, String> {
    document.validate().map_err(|e| e.to_string())?;
    let spec = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("Enabled resolved guide study missing")?;
    let Some(StudyInputs::ResolvedGuide { study }) = &spec.inputs else {
        return Err("Selected study is not a resolved guide".into());
    };
    let numerical: AxisymmetricGuideStudy =
        serde_json::from_value(serde_json::to_value(study).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let result = numerical.solve_with_control(control)?;
    let portable: GuideResult =
        serde_json::from_value(serde_json::to_value(result).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if portable.study != *study {
        return Err("Guide adapter changed scientific input".into());
    }
    let run = GuideRun {
        schema_version: 1,
        study_id: study_id.into(),
        input_snapshot_sha256: input_snapshot_sha256.into(),
        canonical_document_sha256: format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
        ),
        result: portable,
    };
    run.validate()?;
    Ok(run)
}
