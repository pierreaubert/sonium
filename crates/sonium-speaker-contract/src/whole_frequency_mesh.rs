//! Source ownership for frequency studies at an original common fine mesh setting.
//!
//! Content links retain the common-setting mesh study and optional original design.
//! They identify saved evidence, without authenticating a producer or qualifying
//! numerical accuracy. Local frequency and later mesh studies preserve the links.

// Rust guideline compliant 2026-10-09

use crate::{
    document::ProjectDocument,
    spatial_source::Policy,
    studio_whole::Settings,
    whole_design::ResponseModel,
    whole_frequency::{self, DesignOrigin, Plan},
    whole_joint_mesh,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Content and numerical-policy link to the original common fine mesh case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    pub joint_mesh_plan_sha256: String,
    pub source_document_sha256: String,
    /// Original fine counts in fluid, radial and thickness order.
    pub fine_cells: [usize; 3],
    pub source_policy: Policy,
    pub relative_criterion: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_origin: Option<DesignOrigin>,
}
pub(crate) fn document_hash(document: &ProjectDocument) -> Result<String, String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
    ))
}
impl Origin {
    pub(crate) fn validate_link(&self, settings: &Settings, criterion: f64) -> Result<(), String> {
        let hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        // Use the existing mesh planner bounds, without raising worker budgets.
        if !hash(&self.joint_mesh_plan_sha256)
            || !hash(&self.source_document_sha256)
            || !(2..=32).contains(&self.fine_cells[0])
            || !(6..=96).contains(&self.fine_cells[1])
            || !self.fine_cells[1].is_multiple_of(6)
            || !(1..=16).contains(&self.fine_cells[2])
            || !self.relative_criterion.is_finite()
            || self.relative_criterion <= 0.
            || self.relative_criterion > 1.
            || self.relative_criterion != criterion
            || self.source_policy != settings.spatial_source
            || !settings.spatial_reference
        {
            return Err("Common mesh origin, degree, counts or inherited criterion differs".into());
        }
        if self.design_origin.as_ref().is_some_and(|d| {
            !hash(&d.design_plan_sha256)
                || !hash(&d.source_document_sha256)
                || d.case_index >= crate::whole_design::MAX_CASES
                || !d.response_model.is_spatial()
                || d.response_model.validate_source(settings).is_err()
        }) {
            return Err("Common mesh origin has an invalid original design link".into());
        }
        Ok(())
    }
    pub(crate) fn validate_frequency_source(
        &self,
        settings: &Settings,
        criterion: f64,
    ) -> Result<(), String> {
        self.validate_link(settings, criterion)?;
        let actual = [
            settings
                .acoustic_cells_per_interval
                .unwrap_or(if settings.quick { 10 } else { 14 }),
            settings.structural_radial_cells.unwrap_or(6),
            settings.structural_axial_cells.unwrap_or(1),
        ];
        if actual != self.fine_cells {
            return Err("Frequency study changes its original common fine mesh".into());
        }
        Ok(())
    }
}
/// Freeze a frequency study from the exact original common fine mesh case.
///
/// The source's physical and numerical settings, model, original imports and
/// criterion remain fixed. Full original artifact verification is the storage
/// caller's responsibility. No failed mesh check is turned into acceptance.
///
/// # Errors
/// Rejects changed originals, unavailable models, invalid grids or source links.
pub fn prepare(
    parent: &whole_joint_mesh::Plan,
    original: &ProjectDocument,
) -> Result<Plan, String> {
    parent.validate_case(original, 6)?;
    let settings = whole_frequency::document_request(original, &parent.study_id)?.settings()?;
    let model = if settings.spatial_source.is_legacy() {
        ResponseModel::SpatialP1
    } else {
        ResponseModel::SpatialSource
    };
    let frequency = parent.source_plan.origin.as_ref().or_else(|| {
        parent
            .source_plan
            .mesh_origin
            .as_ref()
            .and_then(|o| o.frequency_origin.as_ref())
    });
    let design_origin = frequency.and_then(|o| {
        o.design_origin.clone().or_else(|| {
            o.joint_mesh_origin
                .as_ref()
                .and_then(|o| o.design_origin.clone())
        })
    });
    let mut plan = Plan::prepare_for_model(original.clone(), parent.study_id.clone(), model)?;
    plan.relative_criterion = parent.source_plan.relative_criterion;
    plan.joint_mesh_origin = Some(Origin {
        joint_mesh_plan_sha256: parent.fingerprint()?,
        source_document_sha256: document_hash(original)?,
        fine_cells: [
            parent.levels.fluid[2],
            parent.levels.radial[2],
            parent.levels.thickness[2],
        ],
        source_policy: settings.spatial_source,
        relative_criterion: plan.relative_criterion,
        design_origin,
    });
    plan.grids()?;
    Ok(plan)
}
