//! Frozen three-level fixed-polygon refinement, independent of renderer and solver.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    evidence::RefinementCriterion,
    geometry_preview::GeometryPreview,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Complete predeclared mesh ladder, including the actual baseline preview.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefinementCampaignPlan {
    /// Current plan format version.
    pub schema_version: u32,
    /// Unchanged scientific inputs before refinement.
    pub baseline: ProjectDocument,
    /// Enabled canonical radiation study.
    pub study_id: String,
    /// Actual worker-prepared baseline, bound to the exact baseline bytes.
    pub preview: GeometryPreview,
    /// Observable-change criteria fixed before admission, never error bounds.
    pub criterion: RefinementCriterion,
}

impl RefinementCampaignPlan {
    /// Prepares three consecutive levels within the unchanged triangle budget.
    ///
    /// # Errors
    /// Rejects stale previews, unsupported studies, invalid criteria and excessive budgets.
    pub fn prepare(
        baseline: ProjectDocument,
        study_id: String,
        preview: GeometryPreview,
    ) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            baseline,
            study_id,
            preview,
            criterion: RefinementCriterion::default(),
        };
        plan.validate()?;
        Ok(plan)
    }

    fn controls(&self) -> Result<(u8, usize), String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        let Some(StudyInputs::PassiveRadiation {
            mesh_subdivision_levels,
            max_triangles,
            crossover_campaign: None,
            all_switch_states: false,
            system_study_id,
            ..
        }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id && s.study.enabled)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err(
                "Select an enabled canonical radiation study without nested campaigns".into(),
            );
        };
        let Some(StudyInputs::PassiveSystem { drive, .. }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == *system_study_id && s.study.enabled)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Missing enabled passive source study".into());
        };
        if drive.points > 512 || *mesh_subdivision_levels > 2 {
            return Err("Refinement requires at most 512 frequencies and room for two further subdivision levels (maximum level 4)".into());
        }
        Ok((*mesh_subdivision_levels, *max_triangles))
    }

    /// Returns predicted triangle counts for the fixed-polygon subdivision ladder.
    ///
    /// # Errors
    /// Rejects invalid preview geometry or multiplication overflow.
    pub fn triangle_counts(&self) -> Result<[usize; 3], String> {
        let n = self.preview.inspect()?.triangles;
        Ok([
            n,
            n.checked_mul(4).ok_or("Triangle count overflow")?,
            n.checked_mul(16).ok_or("Triangle count overflow")?,
        ])
    }

    /// Generates a case changing only its name and selected subdivision level.
    ///
    /// # Errors
    /// Rejects unsupported studies, invalid generated documents or indices outside 0..3.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        if index >= 3 {
            return Err("Refinement case index must be in 0..3".into());
        }
        let (level, _) = self.controls()?;
        let mut document = self.baseline.clone();
        document.name = format!(
            "{} · mesh refinement level {}",
            document.name,
            level + index as u8
        );
        if let Some(StudyInputs::PassiveRadiation {
            mesh_subdivision_levels,
            ..
        }) = document
            .studies
            .iter_mut()
            .find(|s| s.study.id == self.study_id)
            .and_then(|s| s.inputs.as_mut())
        {
            *mesh_subdivision_levels = level + index as u8;
        }
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }

    /// Checks preview identity, resource bounds and all three generated cases.
    ///
    /// # Errors
    /// Rejects invalid plans before admission; completed mesh counts are checked again.
    pub fn validate(&self) -> Result<(), String> {
        let (_, budget) = self.controls()?;
        let hash = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec_pretty(&self.baseline).map_err(|e| e.to_string())?)
        );
        if self.schema_version != 1
            || self.preview.input_hash != hash
            || self.preview.requested_study_id != self.study_id
            || self.preview.prepared_study_id != self.study_id
            || self.preview.interior_fluid
            || self.preview.model != "one-way finite-cabinet exterior surface mesh"
        {
            return Err(
                "Refinement preview is stale or does not describe the selected exterior study"
                    .into(),
            );
        }
        if !self.criterion.on_axis_change_db.is_finite()
            || self.criterion.on_axis_change_db <= 0.
            || !self.criterion.field_relative_l2_change.is_finite()
            || self.criterion.field_relative_l2_change <= 0.
        {
            return Err("Refinement criteria must be finite and positive".into());
        }
        let counts = self.triangle_counts()?;
        if counts[2] > budget {
            return Err(format!(
                "Refinement needs {} triangles at the finest level; unchanged study budget is {budget}. Reduce the starting mesh or explicitly revise its budget before preparing again.",
                counts[2]
            ));
        }
        for i in 0..3 {
            self.case_document(i)?;
        }
        Ok(())
    }

    /// Hashes the complete validated plan, including preview and criteria.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization errors.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.validate()?;
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}
