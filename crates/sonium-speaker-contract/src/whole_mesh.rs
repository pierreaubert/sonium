//! Controlled independent fluid or structural mesh changes from original spatial solutions.
//!
//! Frequencies, physical inputs and PML settings stay fixed; only the selected
//! mesh direction changes. Agreement is empirical, not an error bound or
//! combined structural/acoustic mesh qualification.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    spatial_reference::{Motion, Report},
    studio_whole::{Run, Settings},
    whole_frequency::{distance, document_request},
    whole_spatial_frequency::{self, Grid, Sample},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Discriminator separating mesh studies from frequency and design campaigns.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    WholeSpeakerSpatialMesh,
}

/// Content link to an original finest frequency case; no producer authentication.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    pub frequency_plan_sha256: String,
    pub source_document_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_origin: Option<crate::whole_frequency::DesignOrigin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_mesh_origin: Option<crate::whole_frequency_mesh::Origin>,
}

/// Links a continuation to its original finest mesh and initial frequency source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshOrigin {
    pub mesh_plan_sha256: String,
    pub source_document_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_origin: Option<Origin>,
}

/// Independent structural mesh direction; the other direction stays frozen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructuralAxis {
    Radial,
    Axial,
}
impl StructuralAxis {
    /// Human-readable physical direction for native review and summaries.
    pub fn label(self) -> &'static str {
        match self {
            Self::Radial => "radial",
            Self::Axial => "thickness",
        }
    }

    /// Maximum bounded study level, independent of worker/direct-solve guards.
    pub fn maximum(self) -> usize {
        match self {
            Self::Radial => 96,
            Self::Axial => 16,
        }
    }
    /// Actual source control name.
    pub fn field(self) -> &'static str {
        match self {
            Self::Radial => "structural_radial_cells",
            Self::Axial => "structural_axial_cells",
        }
    }
    /// Resolve the source's requested count or unchanged production default.
    pub fn count(self, settings: &Settings) -> usize {
        match self {
            Self::Radial => settings.structural_radial_cells.unwrap_or(6),
            Self::Axial => settings.structural_axial_cells.unwrap_or(1),
        }
    }
}
/// Three original structural levels on one axis; radial levels retain material partitions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralLadder {
    pub axis: StructuralAxis,
    pub cells: [usize; 3],
}

/// Three mesh levels with the exact original baseline first.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema_version: u32,
    pub kind: Kind,
    pub baseline: ProjectDocument,
    pub study_id: String,
    pub cells_per_interval: [usize; 3],
    pub relative_criterion: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_origin: Option<MeshOrigin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural: Option<StructuralLadder>,
}
fn hash(document: &ProjectDocument) -> Result<String, String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
    ))
}
impl Plan {
    /// Freeze an acoustic mesh ladder with the explicitly enabled spatial model.
    ///
    /// The first level must equal the original requested/default resolution.
    /// The bounded planning range does not enlarge native direct-solve/resource caps.
    ///
    /// # Errors
    /// Rejects unavailable sources, nonincreasing levels, baseline changes or budgets.
    pub fn prepare(
        baseline: ProjectDocument,
        study_id: String,
        cells_per_interval: [usize; 3],
    ) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            kind: Kind::WholeSpeakerSpatialMesh,
            baseline,
            study_id,
            cells_per_interval,
            relative_criterion: 0.01,
            origin: None,
            mesh_origin: None,
            structural: None,
        };
        plan.settings()?;
        Ok(plan)
    }
    /// Continue from the exact original finest mesh without changing other inputs.
    ///
    /// Retains the initial frequency/design links without embedding recursive plans.
    /// Links identify content; they do not authenticate a producer or qualify accuracy.
    ///
    /// # Errors
    /// Rejects changed original documents, baseline mismatches and invalid mesh ladders.
    pub fn from_mesh(
        parent: &Self,
        original: &ProjectDocument,
        levels: [usize; 3],
    ) -> Result<Self, String> {
        parent.validate_case(original, 2)?;
        let mut plan = Self::prepare(original.clone(), parent.study_id.clone(), levels)?;
        plan.relative_criterion = parent.relative_criterion;
        plan.mesh_origin = Some(MeshOrigin {
            mesh_plan_sha256: parent.fingerprint()?,
            source_document_sha256: hash(original)?,
            frequency_origin: parent.origin.clone().or_else(|| {
                parent
                    .mesh_origin
                    .as_ref()
                    .and_then(|o| o.frequency_origin.clone())
            }),
        });
        plan.settings()?;
        Ok(plan)
    }
    /// Preserve the actual original finest frequency case without adopting it.
    ///
    /// # Errors
    /// Rejects scalar selection, changed original documents or invalid mesh ladders.
    pub fn from_frequency(
        parent: &crate::whole_frequency::Plan,
        original: &ProjectDocument,
        levels: [usize; 3],
    ) -> Result<Self, String> {
        if !parent.response_model.is_spatial() {
            return Err(
                "Fluid-mesh follow-up requires the selected distributed source model".into(),
            );
        }
        parent.validate_case(original, 2)?;
        let mut plan = Self::prepare(original.clone(), parent.study_id.clone(), levels)?;
        plan.relative_criterion = parent.relative_criterion;
        plan.origin = Some(Origin {
            frequency_plan_sha256: parent.fingerprint()?,
            source_document_sha256: hash(original)?,
            joint_mesh_origin: parent.common_mesh_origin().cloned(),
            design_origin: parent
                .design_origin
                .clone()
                .or_else(|| {
                    parent
                        .local_origin
                        .as_ref()
                        .and_then(|o| o.design_origin.clone())
                })
                .or_else(|| {
                    parent
                        .common_mesh_origin()
                        .and_then(|o| o.design_origin.clone())
                }),
        });
        plan.settings()?;
        Ok(plan)
    }
    /// Freeze a structural ladder from an exact original finest mesh case.
    ///
    /// Radial levels are multiples of six to retain existing material boundaries.
    /// Resolved fluid/PML, other structural direction and all physics inputs stay fixed.
    ///
    /// # Errors
    /// Rejects changed parents, unsupported levels or unavailable spatial sources.
    pub fn from_structural(
        parent: &Self,
        original: &ProjectDocument,
        axis: StructuralAxis,
        cells: [usize; 3],
    ) -> Result<Self, String> {
        parent.validate_case(original, 2)?;
        let settings = document_request(original, &parent.study_id)?.settings()?;
        let fluid = settings
            .acoustic_cells_per_interval
            .unwrap_or(if settings.quick { 10 } else { 14 });
        let plan = Self {
            schema_version: 2,
            kind: Kind::WholeSpeakerSpatialMesh,
            baseline: original.clone(),
            study_id: parent.study_id.clone(),
            cells_per_interval: [fluid; 3],
            relative_criterion: parent.relative_criterion,
            origin: None,
            mesh_origin: Some(MeshOrigin {
                mesh_plan_sha256: parent.fingerprint()?,
                source_document_sha256: hash(original)?,
                frequency_origin: parent.origin.clone().or_else(|| {
                    parent
                        .mesh_origin
                        .as_ref()
                        .and_then(|o| o.frequency_origin.clone())
                }),
            }),
            structural: Some(StructuralLadder { axis, cells }),
        };
        plan.settings()?;
        Ok(plan)
    }
    /// Borrow the selected independent direction's three levels.
    pub fn levels(&self) -> [usize; 3] {
        self.structural
            .as_ref()
            .map_or(self.cells_per_interval, |s| s.cells)
    }

    fn settings(&self) -> Result<Settings, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        let settings = document_request(&self.baseline, &self.study_id)?.settings()?;
        let first = settings
            .acoustic_cells_per_interval
            .unwrap_or(if settings.quick { 10 } else { 14 });
        // Initial bounded three-level planning policy; the worker's unchanged
        // mesh, direct-solve and address-space guards remain independent.
        let levels_valid = match &self.structural {
            None => {
                self.schema_version == 1 && self.cells_per_interval.windows(2).all(|w| w[0] < w[1])
            }
            Some(ladder) => {
                self.schema_version == 2
                    && self.cells_per_interval == [first; 3]
                    && ladder.cells[0] == ladder.axis.count(&settings)
                    && ladder.cells.windows(2).all(|w| w[0] < w[1])
                    && ladder.cells.iter().all(|n| {
                        *n >= 1
                            && *n <= ladder.axis.maximum()
                            && (ladder.axis != StructuralAxis::Radial || *n % 6 == 0)
                    })
            }
        };
        if !levels_valid
            || !settings.spatial_reference
            || !self
                .baseline
                .studies
                .iter()
                .any(|s| s.study.id == self.study_id && s.study.enabled)
            || self.cells_per_interval[0] != first
            || self
                .cells_per_interval
                .iter()
                .any(|n| !(2..=32).contains(n))
            || !self.relative_criterion.is_finite()
            || self.relative_criterion <= 0.
            || self.relative_criterion > 1.
        {
            return Err("Invalid spatial fluid-mesh source, baseline, levels or criterion".into());
        }
        let valid_hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        if self.origin.is_some() && self.mesh_origin.is_some() {
            return Err("Fluid-mesh plan cannot have two direct parents".into());
        }
        let frequency_origin = self.origin.as_ref().or_else(|| {
            self.mesh_origin
                .as_ref()
                .and_then(|o| o.frequency_origin.as_ref())
        });
        if let Some(origin) = frequency_origin {
            if let Some(joint) = &origin.joint_mesh_origin {
                joint.validate_link(&settings, self.relative_criterion)?;
                if joint.design_origin != origin.design_origin {
                    return Err("Mesh common-source design ancestry differs".into());
                }
            }

            if origin.design_origin.as_ref().is_some_and(|d| {
                !d.response_model.is_spatial()
                    || d.response_model.validate_source(&settings).is_err()
                    || d.case_index >= crate::whole_design::MAX_CASES
                    || !valid_hash(&d.design_plan_sha256)
                    || !valid_hash(&d.source_document_sha256)
            }) {
                return Err(
                    "Fluid-mesh design link has an invalid original model or identity".into(),
                );
            }
            if !valid_hash(&origin.frequency_plan_sha256)
                || !valid_hash(&origin.source_document_sha256)
                || (self.origin.is_some() && origin.source_document_sha256 != hash(&self.baseline)?)
            {
                return Err("Fluid-mesh origin differs from the original source".into());
            }
        }
        if let Some(origin) = &self.mesh_origin
            && (!valid_hash(&origin.mesh_plan_sha256)
                || origin.source_document_sha256 != hash(&self.baseline)?)
        {
            return Err("Fluid-mesh continuation differs from its original source".into());
        }
        Ok(settings)
    }
    /// Build an exact controlled input; only the selected mesh resolution changes.
    ///
    /// # Errors
    /// Rejects invalid plans, case indices and original source bindings.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        self.settings()?;
        let level = *self
            .cells_per_interval
            .get(index)
            .ok_or("Fluid-mesh case index out of bounds")?;
        if index == 0 {
            return Ok(self.baseline.clone());
        }
        let request = document_request(&self.baseline, &self.study_id)?;
        let mut controls = request.controls()?;
        if let Some(ladder) = &self.structural {
            match ladder.axis {
                StructuralAxis::Radial => {
                    controls.structural_radial_cells = Some(ladder.cells[index])
                }
                StructuralAxis::Axial => {
                    controls.structural_axial_cells = Some(ladder.cells[index])
                }
            }
        } else {
            controls.acoustic_cells_per_interval = Some(level);
        }
        let edited = self
            .baseline
            .imports
            .iter()
            .filter(|i| i.format == "speaker-studio-config-v1")
            .find_map(|i| request.with_controls(&controls, &i.original_json).ok())
            .ok_or("Fluid-mesh original binding missing")?;
        let mut document = self.baseline.clone();
        document
            .studies
            .iter_mut()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Fluid-mesh source missing")?
            .inputs = Some(StudyInputs::StudioWholeSpeaker {
            request: Box::new(edited),
        });
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }
    /// Validate exact originals, permitting equivalent derived JSON key ordering.
    ///
    /// # Errors
    /// Rejects changed frequencies, numerical/physical controls, assets or imports.
    pub fn validate_case(&self, document: &ProjectDocument, index: usize) -> Result<(), String> {
        document.validate().map_err(|e| e.to_string())?;
        let mut expected = self.case_document(index)?;
        if index != 0 {
            let actual = document_request(document, &self.study_id)?;
            let expected_request = expected
                .studies
                .iter_mut()
                .find(|s| s.study.id == self.study_id)
                .and_then(|s| s.inputs.as_mut())
                .ok_or("Fluid-mesh source missing")?;
            if let StudyInputs::StudioWholeSpeaker { request } = expected_request {
                let a: serde_json::Value =
                    serde_json::from_str(&actual.source_json).map_err(|e| e.to_string())?;
                let b: serde_json::Value =
                    serde_json::from_str(&request.source_json).map_err(|e| e.to_string())?;
                if a == b {
                    request.source_json.clone_from(&actual.source_json);
                }
            }
        }
        if document != &expected {
            return Err("Fluid-mesh case differs from its frozen original source".into());
        }
        Ok(())
    }
    /// Hash the complete validated plan and its predeclared criterion.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.settings()?;
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}
/// Original per-grid observations, with scalar consistency retained separately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub cells_per_interval: usize,
    pub nodes: usize,
    pub mesh_sha256: String,
    pub spatial: [Grid; 2],
    pub scalar_interface_met: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural: Option<crate::studio_whole::StructuralMesh>,
}
/// Separate original complex and nodal-amplitude changes at identical frequencies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub motion: Motion,
    pub pressure_relative: f64,
    pub impedance_relative: Option<f64>,
    pub nodal_peak_amplitude_relative: f64,
    pub maximum_peak_change_relative: f64,
    pub sampled_changes_met: bool,
}
/// Reconstructed mesh observations; no combined accuracy or design qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub relative_criterion: f64,
    pub frequencies_hz: Vec<f64>,
    pub cases: [Case; 3],
    pub pairs: [[Change; 2]; 2],
    pub qualification: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_axis: Option<StructuralAxis>,
}
fn compare(a: &[Sample], b: &[Sample], motion: Motion, criterion: f64) -> Result<Change, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err("Identical nonempty spatial frequency grids required".into());
    }
    let mut pressure = 0_f64;
    let mut impedance = Some(0_f64);
    let mut amplitude = 0_f64;
    for (a, b) in a.iter().zip(b) {
        if a.frequency != b.frequency {
            return Err("Fluid-mesh frequencies differ".into());
        }
        pressure = pressure.max(distance(a.pressure, b.pressure));
        impedance = impedance
            .zip(a.impedance.zip(b.impedance).map(|(a, b)| distance(a, b)))
            .map(|(a, b)| a.max(b));
        amplitude = amplitude.max(distance([a.excursion, 0.], [b.excursion, 0.]));
    }
    let max_a = a.iter().map(|s| s.excursion).fold(0_f64, f64::max);
    let max_b = b.iter().map(|s| s.excursion).fold(0_f64, f64::max);
    let peak = distance([max_a, 0.], [max_b, 0.]);
    Ok(Change {
        motion,
        pressure_relative: pressure,
        impedance_relative: impedance,
        nodal_peak_amplitude_relative: amplitude,
        maximum_peak_change_relative: peak,
        sampled_changes_met: pressure <= criterion
            && impedance.is_some_and(|v| v <= criterion)
            && amplitude <= criterion
            && peak <= criterion,
    })
}
/// Bind original runs and assess one independent mesh change at frozen frequencies.
///
/// Checks actual levels, unchanged geometry/medium/PML and unselected source
/// controls, increasing selected-mesh node counts and distinct identities.
/// Full original member/object verification remains the storage caller's duty.
///
/// # Errors
/// Rejects changed or ignored inputs, mixed physics/PML/structures, missing spatial
/// operating originals and unrepresentable observations.
pub fn assess(
    plan: &Plan,
    documents: &[ProjectDocument; 3],
    runs: &[Run; 3],
) -> Result<Assessment, String> {
    let settings = plan.settings()?;
    let mut cases = Vec::new();
    let mut references = Vec::new();
    let mut discretization = None;
    let mut structure = None;
    let mut solid_dofs = None;
    for i in 0..3 {
        plan.validate_case(&documents[i], i)?;
        let bound = crate::studio_whole::bind(
            &documents[i],
            &plan.study_id,
            serde_json::to_value(&runs[i]).map_err(|e| e.to_string())?,
        )?;
        let report: serde_json::Value =
            serde_json::from_str(&bound.report_json).map_err(|e| e.to_string())?;
        let mut actual = report["resolved_discretization"].clone();
        if actual["physical_cells_per_interval"] != serde_json::json!(plan.cells_per_interval[i]) {
            return Err("Actual fluid mesh differs from planned level".into());
        }
        let nodes = actual["nodes"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or("Actual mesh node count missing")?;
        let object = actual
            .as_object_mut()
            .ok_or("Actual discretization missing")?;
        object.remove("physical_cells_per_interval");
        object.remove("nodes");
        if discretization.as_ref().is_some_and(|d| d != &actual) {
            return Err("Fluid-mesh comparison changes resolved geometry, medium or PML".into());
        }
        discretization = Some(actual);
        let reference: Report = serde_json::from_value(report["spatial_reference"].clone())
            .map_err(|e| e.to_string())?;
        let structural = if let Some(ladder) = &plan.structural {
            let actual: crate::studio_whole::StructuralMesh =
                serde_json::from_value(report["source_discretization"].clone())
                    .map_err(|e| e.to_string())?;
            actual.validate()?;
            let expected_radial = if ladder.axis == StructuralAxis::Radial {
                ladder.cells[i]
            } else {
                settings.structural_radial_cells.unwrap_or(6)
            };
            let expected_axial = if ladder.axis == StructuralAxis::Axial {
                ladder.cells[i]
            } else {
                settings.structural_axial_cells.unwrap_or(1)
            };
            if actual.radial_cells != expected_radial
                || actual.axial_cells != expected_axial
                || reference.points.iter().any(|p| {
                    p.solid_dofs
                        != 2 * reference
                            .source
                            .as_ref()
                            .map_or(actual.nodes, |s| s.interpolation_nodes)
                })
            {
                return Err("Actual structural study mesh differs from frozen levels".into());
            }
            Some(actual)
        } else {
            None
        };
        let normalized_source = if let Some(ladder) = &plan.structural {
            let field = ladder.axis.field();
            let text = format!("{field}: {},", ladder.cells[i]);
            if reference.source_config.matches(&text).count() != 1 {
                return Err("Actual structural source count missing".into());
            }
            reference
                .source_config
                .replacen(&text, &format!("{field}: ORIGINAL,"), 1)
        } else {
            reference.source_config.clone()
        };
        if reference.points.iter().any(|p| p.fluid_dofs != nodes)
            || structure.as_ref().is_some_and(|s| s != &normalized_source)
        {
            return Err("Actual fluid DOFs or structural source differs".into());
        }
        let dofs = reference
            .points
            .first()
            .ok_or("Spatial mesh points missing")?
            .solid_dofs;
        if reference.points.iter().any(|p| p.solid_dofs != dofs)
            || (plan.structural.is_none() && solid_dofs.is_some_and(|n| n != dofs))
        {
            return Err("Fluid refinement changes the structural discretization".into());
        }
        solid_dofs = Some(dofs);
        structure = Some(normalized_source);
        let flags = if settings.spatial_only {
            Vec::new()
        } else {
            report["frequency_points"]
                .as_array()
                .ok_or("Original scalar observations missing")?
                .iter()
                .map(|p| p["interface_transfer_within_tolerance"].as_bool())
                .collect::<Vec<_>>()
        };
        cases.push(Case {
            cells_per_interval: plan.cells_per_interval[i],
            nodes,
            mesh_sha256: reference.acoustic_mesh_sha256.clone(),
            spatial: whole_spatial_frequency::grids(&reference, &settings)?,
            structural,
            scalar_interface_met: (!settings.spatial_only
                && !flags.is_empty()
                && flags.iter().all(Option::is_some))
            .then(|| flags.iter().all(|v| *v == Some(true))),
        });
        references.push(reference);
    }
    let meshes_valid = cases
        .windows(2)
        .all(|w| match (&w[0].structural, &w[1].structural) {
            (Some(a), Some(b)) => {
                w[0].nodes == w[1].nodes
                    && w[0].mesh_sha256 == w[1].mesh_sha256
                    && a.nodes < b.nodes
                    && a.elements < b.elements
                    && a.mesh_sha256 != b.mesh_sha256
            }
            (None, None) => w[0].nodes < w[1].nodes && w[0].mesh_sha256 != w[1].mesh_sha256,
            _ => false,
        });
    if !meshes_valid {
        return Err("Selected mesh did not refine independently with distinct identities".into());
    }
    let mut pairs = Vec::new();
    for i in 0..2 {
        let mut changes = Vec::new();
        for motion in settings.spatial_source.motions() {
            changes.push(compare(
                &whole_spatial_frequency::samples(&references[i], &settings, motion)?,
                &whole_spatial_frequency::samples(&references[i + 1], &settings, motion)?,
                motion,
                plan.relative_criterion,
            )?);
        }
        pairs.push(
            changes
                .try_into()
                .map_err(|_| "Two spatial models required")?,
        );
    }
    Ok(Assessment {
        schema_version: plan.schema_version,
        structural_axis: plan.structural.as_ref().map(|s| s.axis),
        plan_sha256: plan.fingerprint()?,
        relative_criterion: plan.relative_criterion,
        frequencies_hz: settings.frequencies_hz,
        cases: cases.try_into().map_err(|_| "Three mesh cases required")?,
        pairs: pairs.try_into().map_err(|_| "Two mesh pairs required")?,
        qualification: "unqualified".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn point(
        frequency: f64,
        pressure: [f64; 2],
        impedance: Option<[f64; 2]>,
        excursion: f64,
    ) -> Sample {
        Sample {
            frequency,
            pressure,
            impedance,
            excursion,
        }
    }
    #[test]
    fn phase_changes_fail_even_when_pressure_magnitudes_and_operating_extrema_agree() {
        let a = [point(100., [1., 0.], Some([6., 0.]), 0.001)];
        let b = [point(100., [-1., 0.], Some([6., 0.]), 0.001)];
        let change = compare(&a, &b, Motion::DistributedP1, 0.01).unwrap();
        assert_eq!(change.pressure_relative, 2.);
        assert_eq!(change.impedance_relative, Some(0.));
        assert_eq!(change.maximum_peak_change_relative, 0.);
        assert!(!change.sampled_changes_met);
    }
    #[test]
    fn unchanged_global_peak_does_not_hide_nodal_amplitude_changes_or_missing_impedance() {
        let a = [
            point(100., [1., 0.], Some([6., 0.]), 0.002),
            point(175., [1., 0.], Some([6., 0.]), 0.001),
        ];
        let b = [
            point(100., [1., 0.], Some([6., 0.]), 0.002),
            point(175., [1., 0.], None, 0.0015),
        ];
        let change = compare(&a, &b, Motion::DistributedP1, 0.01).unwrap();
        assert_eq!(change.maximum_peak_change_relative, 0.);
        assert!((change.nodal_peak_amplitude_relative - 1. / 3.).abs() < 1e-14);
        assert_eq!(change.impedance_relative, None);
        assert!(!change.sampled_changes_met);
    }
    #[test]
    fn mesh_changes_require_identical_frequency_observations() {
        let a = [point(100., [1., 0.], Some([6., 0.]), 0.001)];
        let b = [point(101., [1., 0.], Some([6., 0.]), 0.001)];
        assert!(compare(&a, &b, Motion::DistributedP1, 0.01).is_err());
    }
}
