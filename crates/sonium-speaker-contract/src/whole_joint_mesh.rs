//! Three independent mesh ladders meeting at one common fine spatial setting.
//!
//! Seven original jobs share the fine case. Frequency, physical model, degree,
//! drive, PML and all unselected controls remain fixed. The result is sampled
//! mesh sensitivity, not an error bound, full factorial interaction study or
//! physical qualification. Full original object/member checks belong to storage.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::Run,
    whole_frequency::document_request,
    whole_mesh::{self, StructuralAxis, StructuralLadder},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Independent direction ordering in plans, observations and original case maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    Fluid,
    Radial,
    Thickness,
}
impl Axis {
    pub const ALL: [Self; 3] = [Self::Fluid, Self::Radial, Self::Thickness];
    /// Human-readable direction for native review.
    pub fn label(self) -> &'static str {
        match self {
            Self::Fluid => "fluid intervals",
            Self::Radial => "structural radial",
            Self::Thickness => "structural thickness",
        }
    }
    /// Original indices for two coarser cases and the common fine case.
    pub fn indices(self) -> [usize; 3] {
        let first = match self {
            Self::Fluid => 0,
            Self::Radial => 2,
            Self::Thickness => 4,
        };
        [first, first + 1, 6]
    }
}
/// Three ascending levels per direction, ending at one common fine setting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    pub fluid: [usize; 3],
    pub radial: [usize; 3],
    pub thickness: [usize; 3],
}
/// Discriminator preventing reinterpretation as a one-direction campaign.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    WholeSpeakerJointMesh,
}
/// Bounded common-setting campaign linked to an exact original finest mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema_version: u32,
    pub kind: Kind,
    pub study_id: String,
    pub baseline: ProjectDocument,
    pub source_plan: whole_mesh::Plan,
    pub levels: Levels,
}
fn hash(value: &impl Serialize) -> Result<String, String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(value).map_err(|e| e.to_string())?)
    ))
}
impl Plan {
    /// Freeze three common-setting ladders from a verified finest mesh source.
    ///
    /// # Errors
    /// Rejects changed parents, coarsened fine settings, invalid levels or sources.
    pub fn prepare(
        source_plan: whole_mesh::Plan,
        baseline: ProjectDocument,
        levels: Levels,
    ) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            kind: Kind::WholeSpeakerJointMesh,
            study_id: source_plan.study_id.clone(),
            baseline,
            source_plan,
            levels,
        };
        plan.fingerprint()?;
        Ok(plan)
    }
    fn fine_document(&self) -> Result<ProjectDocument, String> {
        self.source_plan.validate_case(&self.baseline, 2)?;
        if self.schema_version != 1 || self.study_id != self.source_plan.study_id {
            return Err("Invalid joint mesh source or version".into());
        }
        let request = document_request(&self.baseline, &self.study_id)?;
        let settings = request.settings()?;
        let current_fluid = settings
            .acoustic_cells_per_interval
            .unwrap_or(if settings.quick { 10 } else { 14 });
        if !settings.spatial_reference
            || self.levels.fluid[2] < current_fluid
            || self.levels.radial[2] < StructuralAxis::Radial.count(&settings)
            || self.levels.thickness[2] < StructuralAxis::Axial.count(&settings)
        {
            return Err("Joint fine setting cannot coarsen the original source".into());
        }
        self.with_counts(
            &self.baseline,
            [
                self.levels.fluid[2],
                self.levels.radial[2],
                self.levels.thickness[2],
            ],
        )
    }
    fn with_counts(
        &self,
        source: &ProjectDocument,
        counts: [usize; 3],
    ) -> Result<ProjectDocument, String> {
        let request = document_request(source, &self.study_id)?;
        let mut controls = request.controls()?;
        controls.acoustic_cells_per_interval = Some(counts[0]);
        controls.structural_radial_cells = Some(counts[1]);
        controls.structural_axial_cells = Some(counts[2]);
        let edited = request.with_controls(&controls, &request.source_json)?;
        let mut doc = source.clone();
        doc.studies
            .iter_mut()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Joint source missing")?
            .inputs = Some(StudyInputs::StudioWholeSpeaker {
            request: Box::new(edited),
        });
        doc.validate().map_err(|e| e.to_string())?;
        Ok(doc)
    }
    /// Build one independent ladder with both other directions at the fine setting.
    ///
    /// # Errors
    /// Rejects invalid source bindings, counts, criteria or worker planning bounds.
    pub fn mesh_plan(&self, axis: Axis) -> Result<whole_mesh::Plan, String> {
        let fine = self.fine_document()?;
        let mut counts = [
            self.levels.fluid[2],
            self.levels.radial[2],
            self.levels.thickness[2],
        ];
        let index = match axis {
            Axis::Fluid => 0,
            Axis::Radial => 1,
            Axis::Thickness => 2,
        };
        let levels = match axis {
            Axis::Fluid => self.levels.fluid,
            Axis::Radial => self.levels.radial,
            Axis::Thickness => self.levels.thickness,
        };
        counts[index] = levels[0];
        let baseline = self.with_counts(&fine, counts)?;
        let mut plan = if axis == Axis::Fluid {
            whole_mesh::Plan::prepare(baseline, self.study_id.clone(), levels)?
        } else {
            whole_mesh::Plan {
                schema_version: 2,
                kind: whole_mesh::Kind::WholeSpeakerSpatialMesh,
                baseline,
                study_id: self.study_id.clone(),
                cells_per_interval: [self.levels.fluid[2]; 3],
                relative_criterion: self.source_plan.relative_criterion,
                origin: None,
                mesh_origin: None,
                structural: Some(StructuralLadder {
                    axis: if axis == Axis::Radial {
                        StructuralAxis::Radial
                    } else {
                        StructuralAxis::Axial
                    },
                    cells: levels,
                }),
            }
        };
        plan.relative_criterion = self.source_plan.relative_criterion;
        plan.fingerprint()?;
        Ok(plan)
    }
    /// Generate one of seven unique controlled original job documents.
    ///
    /// # Errors
    /// Rejects invalid plans or indices outside the seven-case budget.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        self.fingerprint()?;
        if index == 6 {
            return self.fine_document();
        }
        let axis = *Axis::ALL
            .get(index / 2)
            .ok_or("Joint mesh case index out of bounds")?;
        self.mesh_plan(axis)?.case_document(index % 2)
    }
    /// Bind an original document to its exact controlled case, allowing JSON key order.
    ///
    /// # Errors
    /// Rejects any changes beyond the declared selected mesh direction.
    pub fn validate_case(&self, document: &ProjectDocument, index: usize) -> Result<(), String> {
        self.fingerprint()?;
        if index == 6 {
            self.mesh_plan(Axis::Fluid)?.validate_case(document, 2)
        } else {
            let axis = *Axis::ALL
                .get(index / 2)
                .ok_or("Joint mesh case index out of bounds")?;
            self.mesh_plan(axis)?.validate_case(document, index % 2)
        }
    }
    /// Hash the complete validated source, common setting and inherited criterion.
    ///
    /// # Errors
    /// Rejects invalid ladders, changed sources or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        for axis in Axis::ALL {
            self.mesh_plan(axis)?;
        }
        hash(self)
    }
}
/// Three reconstructed ladders at one common fine point; physics stays unqualified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub fine_document_sha256: String,
    pub axes: [whole_mesh::Assessment; 3],
    pub both_pairs_all_axes_met: bool,
    pub final_pairs_all_axes_met: bool,
    pub qualification: String,
}
/// Assess all seven original runs with three independent same-setting comparisons.
///
/// Reconstructs original one-direction checks instead of trusting saved flags.
/// Requires the same fine spatial report at every endpoint. Storage must verify
/// the full original files before calling this function. No interaction/error
/// estimate, unsampled-band guarantee or material qualification is inferred.
///
/// # Errors
/// Rejects changed cases, mixed fine originals and failed original equation checks.
pub fn assess(
    plan: &Plan,
    documents: &[ProjectDocument; 7],
    runs: &[Run; 7],
) -> Result<Assessment, String> {
    let fingerprint = plan.fingerprint()?;
    for (i, doc) in documents.iter().enumerate() {
        plan.validate_case(doc, i)?;
    }
    let mut axes = Vec::new();
    for axis in Axis::ALL {
        let indices = axis.indices();
        let member = plan.mesh_plan(axis)?;
        let docs = indices.map(|i| documents[i].clone());
        let states = indices.map(|i| runs[i].clone());
        axes.push(whole_mesh::assess(&member, &docs, &states)?);
    }
    let axes: [whole_mesh::Assessment; 3] = axes
        .try_into()
        .map_err(|_| "Three independent mesh directions required")?;
    if axes.iter().skip(1).any(|a| {
        a.cases[2].spatial != axes[0].cases[2].spatial
            || a.cases[2].mesh_sha256 != axes[0].cases[2].mesh_sha256
    }) {
        return Err("Joint fine observations differ between directions".into());
    }
    Ok(Assessment {
        schema_version: 1,
        plan_sha256: fingerprint,
        fine_document_sha256: hash(&documents[6])?,
        both_pairs_all_axes_met: axes
            .iter()
            .all(|a| a.pairs.iter().flatten().all(|c| c.sampled_changes_met)),
        final_pairs_all_axes_met: axes
            .iter()
            .all(|a| a.pairs[1].iter().all(|c| c.sampled_changes_met)),
        axes,
        qualification: "unqualified".into(),
    })
}
