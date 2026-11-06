//! Original completed spatial stages from a failed parent study.
//!
//! These manifests never represent complete whole-speaker runs, candidates or
//! cohort assessments. The shared object reader verifies byte integrity; the
//! source verifier separately checks original equations, fields and peak bounds.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    spatial_reference::Report,
    studio_whole::{self, File, Run, StructuralMesh},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Discriminator that complete whole-speaker readers deliberately refuse.
pub const FORMAT: &str = "sonium-whole-partial-v1";
/// Flat checkpoint name written only after spatial export completes.
pub const CHECKPOINT: &str = "spatial-stage.json";
/// A completed substage cannot qualify its failed parent.
pub const SCOPE: &str = "Completed spatial companion retained from a failed whole-speaker study. Diagnostic only; no complete study, candidate eligibility, convergence or physical qualification.";

/// Executed ownership and controls saved at the completed spatial boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub schema_version: u32,
    pub configuration: serde_json::Value,
    pub source_discretization: StructuralMesh,
    pub resolved_discretization: serde_json::Value,
    pub spatial_reference: Report,
    pub members: Vec<String>,
}

/// Execution-bound original object retained without promoting a failed study.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Partial {
    pub format: String,
    pub schema_version: u32,
    pub diagnostic_only: bool,
    pub job_id: String,
    pub input_sha256: String,
    pub canonical_document_sha256: String,
    pub study_id: String,
    pub request_sha256: String,
    pub error: String,
    pub failure_phase: Option<String>,
    pub stage_json: String,
    pub object_sha256: String,
    pub object_bytes: u64,
    pub files: Vec<File>,
    pub scope: String,
}
fn digest(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
impl Partial {
    /// Adapt storage layout without constructing a valid complete-study identity.
    ///
    /// The returned format remains `sonium-whole-partial-v1`, so `Run::validate`
    /// refuses it. This adapter only shares byte verification and field catalogs.
    pub fn object_manifest(&self) -> Run {
        Run {
            format: self.format.clone(),
            schema_version: self.schema_version,
            canonical_document_sha256: self.canonical_document_sha256.clone(),
            study_id: self.study_id.clone(),
            request_sha256: self.request_sha256.clone(),
            report_json: self.stage_json.clone(),
            object_sha256: self.object_sha256.clone(),
            object_bytes: self.object_bytes,
            files: self.files.clone(),
            scope: self.scope.clone(),
        }
    }

    /// Bind the failed study and completed spatial stage to its original input.
    ///
    /// # Errors
    /// Rejects promotion, changed controls, unsupported stages, incomplete original
    /// inventories, invalid ownership and oversized metadata. Scientific original-
    /// field recomputation remains the storage caller's separate obligation.
    pub fn validate(&self, document: &ProjectDocument, input: &[u8]) -> Result<Stage, String> {
        document.validate().map_err(|e| e.to_string())?;
        if input.len() > crate::report_bundle::MAX_REPORT_INPUT_BYTES
            || ProjectDocument::decode(std::str::from_utf8(input).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
                != *document
        {
            return Err("Partial evidence input bytes differ from its canonical document".into());
        }

        if self.format != FORMAT
            || self.schema_version != 1
            || !self.diagnostic_only
            || self.scope != SCOPE
            || self.job_id.is_empty()
            || self.job_id.len() > 120
            || !self
                .job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            || self.error.trim().is_empty()
            || self.error.len() > 8192
            || self
                .failure_phase
                .as_ref()
                .is_some_and(|p| p.trim().is_empty() || p.len() > 1024)
            || !hash(&self.object_sha256)
            || !hash(&self.input_sha256)
            || self.input_sha256 != digest(input)
            || self.canonical_document_sha256
                != digest(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
            || serde_json::to_vec(self).map_err(|e| e.to_string())?.len() > 4 * 1024 * 1024
        {
            return Err("Invalid failed-study evidence identity, scope or budget".into());
        }
        let Some(StudyInputs::StudioWholeSpeaker { request }) = document
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Partial evidence needs its original whole-speaker study".into());
        };
        let settings = request.settings()?;
        if !settings.spatial_reference
            || settings.spatial_source.is_legacy()
            || self.request_sha256 != request.sha256()?
        {
            return Err("Partial spatial source differs from frozen explicit intent".into());
        }
        self.object_manifest().validate_object_layout()?;
        let checkpoint = self
            .files
            .iter()
            .find(|f| f.name == CHECKPOINT)
            .ok_or("Completed spatial checkpoint missing")?;
        if checkpoint.bytes != self.stage_json.len() as u64
            || checkpoint.sha256 != digest(self.stage_json.as_bytes())
        {
            return Err("Original spatial checkpoint differs from manifest".into());
        }
        let stage: Stage = serde_json::from_str(&self.stage_json).map_err(|e| e.to_string())?;
        stage.validate(&settings, &self.files)?;

        Ok(stage)
    }
}

impl Stage {
    /// Validate all completed spatial originals against frozen executed controls.
    ///
    /// # Errors
    /// Rejects changed degree, mesh, settings, missing originals or unexpected files.
    /// Original equation and field recomputation remains the reader's obligation.
    pub fn validate(
        &self,
        settings: &studio_whole::Settings,
        files: &[File],
    ) -> Result<(), String> {
        if self.schema_version != 1 || self.members.is_empty() || self.members.len() >= 4096 {
            return Err("Invalid completed spatial checkpoint version or members".into());
        }
        let mut members = self
            .members
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        if members.len() != self.members.len() || members.contains(CHECKPOINT) {
            return Err("Repeated spatial original or self-referencing checkpoint".into());
        }
        members.insert(CHECKPOINT);
        if files
            .iter()
            .map(|f| f.name.as_str())
            .collect::<BTreeSet<_>>()
            != members
        {
            return Err("Partial evidence contains omitted or uncompleted-stage files".into());
        }
        let value = serde_json::to_value(self).map_err(|e| e.to_string())?;
        studio_whole::validate_configuration(settings, &value)?;
        self.source_discretization.validate()?;
        let source = self
            .spatial_reference
            .source
            .as_ref()
            .ok_or("Executed consistent source ownership missing")?;
        if source.policy != settings.spatial_source
            || source.geometry_nodes != self.source_discretization.nodes
            || source.cells != self.source_discretization.elements
            || source.geometry_sha256 != self.source_discretization.mesh_sha256
            || self.resolved_discretization["radial_pml_metric"] != "stretched_radius"
            || self.spatial_reference.points.iter().any(|p| {
                self.resolved_discretization["nodes"].as_u64() != Some(p.fluid_dofs as u64)
            })
        {
            return Err("Completed spatial ownership differs from actual original meshes".into());
        }
        self.spatial_reference
            .validate(&settings.frequencies_hz, settings.voltage_rms_v, files)?;
        let mut expected = BTreeSet::from([source.source_file.clone(), CHECKPOINT.to_owned()]);
        for (index, point) in self.spatial_reference.points.iter().enumerate() {
            expected.insert(point.equations_file.clone());
            for domain in ["solid", "acoustic"] {
                let stem = format!("{}-{domain}", point.motion.stem());
                expected.insert(format!("{stem}.pvd"));
                expected.insert(format!("{stem}_{:04}.vtu", index / 2));
                expected.insert(format!("{stem}_{:04}.vtu.json", index / 2));
            }
        }
        if files
            .iter()
            .map(|f| f.name.clone())
            .collect::<BTreeSet<_>>()
            != expected
        {
            return Err(
                "Partial inventory includes unsupported or uncompleted scientific members".into(),
            );
        }

        Ok(())
    }
}
