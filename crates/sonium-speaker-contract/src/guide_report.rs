//! Exact-artifact guide archives and reproducible component comparisons.
//!
//! No solver or renderer is linked. Saved algebraic and sampled refinement
//! evidence stays distinct from finite-cabinet or measured qualification.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide::GuideRun,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

mod refinement;
#[doc(inline)]
pub use refinement::{
    GuideAxisEvidence, GuideAxisRefinement, GuideDiscretization, assess_discretization,
};

/// Bound a report to a small saved mesh/mouth study family.
pub const MAX_RELATED_GUIDE_RESULTS: usize = 8;
const SCOPE: &str = "Saved prescribed-source guide component. RMS exp(+i omega t). Infinite-baffle coefficients, when present, are asymptotic Pa m RMS relative to the mouth center, not finite-distance receiver pressure. Refinement is sampled, not an absolute error bound. Export adds no finite-cabinet, dome-feedback, full-band, shape or measured qualification.";

/// Presentation state captured when the native export is requested.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideDisplay {
    /// Index into the original saved frequency grid.
    pub frequency_index: usize,
    /// Display instantaneous pressure instead of RMS magnitude.
    pub instantaneous: bool,
    /// Instantaneous exp(+i omega t) phase in degrees.
    pub phase_degrees: f64,
}

/// Exact related result bytes, sharing the selected input snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideReportSource {
    /// Exact completed source job identity.
    pub job_id: String,
    /// SHA-256 of the original result bytes.
    pub result_sha256: String,
    /// Original UTF-8 worker result, including retained metadata.
    pub result_json: String,
}

/// Portable original guide artifacts and reproducible comparison evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideReportBundle {
    /// Archive schema: two includes separate-axis evidence; one remains readable.
    pub schema_version: u32,
    /// Exact completed selected job identity.
    pub job_id: String,
    /// Selected scientific study identity.
    pub study_id: String,
    /// Project name from the original snapshot.
    pub project_name: String,
    /// SHA-256 of exact input bytes.
    pub input_sha256: String,
    /// SHA-256 of exact selected result bytes.
    pub result_sha256: String,
    /// Canonical scientific document hash.
    pub canonical_document_sha256: String,
    /// Original UTF-8 immutable input snapshot.
    pub input_snapshot_json: String,
    /// Original UTF-8 selected worker result.
    pub result_json: String,
    /// Original related result bytes, bounded collectively with the selected result.
    pub related_results: Vec<GuideReportSource>,
    /// Captured display state; no new physical excitation or solve is implied.
    pub display: GuideDisplay,
    /// Three-level sampled mesh assessment, or None when unassessed.
    pub refinement: Option<GuideRefinement>,
    /// Explicit reason when the saved study family cannot assess refinement.
    pub refinement_unassessed_reason: Option<String>,
    /// Separate pressure/velocity checks in schema two; absent in legacy archives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discretization: Option<GuideDiscretization>,
    /// Identical-mesh mouth-model comparisons against compatible retained runs.
    pub boundary_comparisons: Vec<BoundaryComparison>,
    /// Explicit limits of exporting these saved results.
    pub qualification_scope: String,
}

fn digest(value: &[u8]) -> String {
    format!("{:x}", Sha256::digest(value))
}

/// Tests compatibility for mesh/mouth families or a separate frequency-only family.
pub fn related_study(a: &crate::guide::GuideStudy, b: &crate::guide::GuideStudy) -> bool {
    let mut normalized = b.clone();
    normalized.axial_cells = a.axial_cells;
    normalized.radial_cells_per_band = a.radial_cells_per_band;
    normalized.mouth_termination = a.mouth_termination.clone();
    let mut frequency_only = b.clone();
    frequency_only.frequencies_hz = a.frequencies_hz.clone();
    normalized == *a || frequency_only == *a
}

fn inspect(
    input: &str,
    raw: &str,
    canonical: &str,
    input_hash: &str,
    document: &ProjectDocument,
) -> Result<GuideRun, String> {
    let run: GuideRun = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    run.validate()?;
    let selected = document
        .studies
        .iter()
        .find(|s| s.study.id == run.study_id && s.study.enabled)
        .ok_or("Enabled guide report study absent from snapshot")?;
    let Some(StudyInputs::ResolvedGuide { study }) = &selected.inputs else {
        return Err("Report result is not a resolved guide".into());
    };
    if run.input_snapshot_sha256 != input_hash
        || run.canonical_document_sha256 != canonical
        || run.result.study != *study
        || digest(input.as_bytes()) != input_hash
    {
        return Err("Guide report artifacts belong to different scientific inputs".into());
    }
    Ok(run)
}

impl GuideReportBundle {
    /// Creates an archive from exact selected and related immutable artifacts.
    ///
    /// # Errors
    /// Rejects invalid identity, snapshots, arrays, comparisons, duplicates or byte budgets.
    pub fn from_artifacts(
        job_id: String,
        study_id: String,
        expected_input_sha256: &str,
        input_snapshot_json: String,
        result_json: String,
        related: Vec<(String, String)>,
        display: GuideDisplay,
    ) -> Result<Self, String> {
        use crate::report_bundle::{MAX_REPORT_INPUT_BYTES, MAX_REPORT_RESULT_BYTES};
        let valid_id = |s: &str| {
            !s.is_empty()
                && s != "."
                && s != ".."
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        };
        let total = related
            .iter()
            .try_fold(result_json.len(), |total, (_, raw)| {
                total.checked_add(raw.len())
            })
            .ok_or("Guide report byte count overflow")?;
        if input_snapshot_json.len() > MAX_REPORT_INPUT_BYTES
            || total > MAX_REPORT_RESULT_BYTES
            || related.len() > MAX_RELATED_GUIDE_RESULTS
            || !valid_id(&job_id)
            || related.iter().any(|(id, _)| !valid_id(id))
        {
            return Err(
                "Guide report identity, related count or aggregate byte budget exceeded".into(),
            );
        }
        let document = ProjectDocument::decode(&input_snapshot_json).map_err(|e| e.to_string())?;
        let canonical = digest(&serde_json::to_vec(&document).map_err(|e| e.to_string())?);
        let selected = inspect(
            &input_snapshot_json,
            &result_json,
            &canonical,
            expected_input_sha256,
            &document,
        )?;
        if display.frequency_index >= selected.result.points.len()
            || !display.phase_degrees.is_finite()
            || !(0.0..360.).contains(&display.phase_degrees)
        {
            return Err("Invalid captured guide display state".into());
        }
        if selected.study_id != study_id {
            return Err("Selected guide report study identity changed".into());
        }
        let mut ids = BTreeSet::from([job_id.clone()]);
        let mut studies = BTreeSet::from([study_id.clone()]);
        let mut others = Vec::new();
        let mut sources = Vec::new();
        for (id, raw) in related {
            let run = inspect(
                &input_snapshot_json,
                &raw,
                &canonical,
                expected_input_sha256,
                &document,
            )?;
            if !ids.insert(id.clone())
                || !studies.insert(run.study_id.clone())
                || !related_study(&selected.result.study, &run.result.study)
            {
                return Err("Duplicate or scientifically incompatible related guide result".into());
            }
            sources.push(GuideReportSource {
                job_id: id,
                result_sha256: digest(raw.as_bytes()),
                result_json: raw,
            });
            others.push(run);
        }
        let (refinement, refinement_unassessed_reason) = match assess_refinement(&selected, &others)
        {
            Ok(value) => (Some(value), None),
            Err(reason) => (None, Some(reason)),
        };
        let boundary_comparisons = others
            .iter()
            .filter_map(|other| compare_boundaries(&selected, other).ok())
            .collect();
        let discretization = Some(assess_discretization(&selected, &others));
        Ok(Self {
            schema_version: 2,
            job_id,
            study_id,
            project_name: document.name,
            input_sha256: expected_input_sha256.into(),
            result_sha256: digest(result_json.as_bytes()),
            canonical_document_sha256: canonical,
            input_snapshot_json,
            result_json,
            related_results: sources,
            display,
            refinement,
            refinement_unassessed_reason,
            discretization,
            boundary_comparisons,
            qualification_scope: SCOPE.into(),
        })
    }

    /// Replays all byte identities and derives comparisons from original archived results.
    ///
    /// # Errors
    /// Rejects altered bytes, hashes, derived evidence, scope, identity or unsupported schema.
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.schema_version, 1 | 2)
            || (self.schema_version == 1 && self.discretization.is_some())
            || self
                .related_results
                .iter()
                .any(|s| digest(s.result_json.as_bytes()) != s.result_sha256)
        {
            return Err("Invalid guide report schema or related result hash".into());
        }
        let mut replay = Self::from_artifacts(
            self.job_id.clone(),
            self.study_id.clone(),
            &self.input_sha256,
            self.input_snapshot_json.clone(),
            self.result_json.clone(),
            self.related_results
                .iter()
                .map(|s| (s.job_id.clone(), s.result_json.clone()))
                .collect(),
            self.display,
        )?;
        if self.schema_version == 1 {
            replay.schema_version = 1;
            replay.discretization = None;
        }
        if replay != *self {
            return Err("Guide report hashes, scope or derived comparisons changed".into());
        }
        Ok(())
    }
}

/// Controlled mouth-model difference on identical geometry and physical inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryComparison {
    pub frequencies_hz: Vec<f64>,
    pub relative_mouth_difference_percent: Vec<f64>,
    pub absolute_mouth_difference_pa_s_per_m: Vec<f64>,
    pub maximum_relative_difference_percent: f64,
    pub alternative_study_id: String,
    pub reference_label: String,
}

/// Compares different mouth models while rejecting all other scientific changes.
///
/// Relative differences use baffle, then duct, then local as the fixed reference.
/// They are assumption sensitivity, not measured errors or design improvement.
///
/// # Errors
/// Rejects differing meshes, source/medium/grids, snapshots or equal mouth models.
pub fn compare_boundaries(a: &GuideRun, b: &GuideRun) -> Result<BoundaryComparison, String> {
    use crate::guide::MouthTermination;
    a.validate()?;
    b.validate()?;
    let mut normalized = a.result.study.clone();
    normalized.mouth_termination = b.result.study.mouth_termination.clone();
    let rank = |m: &MouthTermination| match m {
        MouthTermination::LocalMatched => 0,
        MouthTermination::UniformRigidDuct { .. } => 1,
        MouthTermination::InfiniteRigidBaffle { .. } => 2,
    };
    if rank(&a.result.study.mouth_termination) == rank(&b.result.study.mouth_termination)
        || normalized != b.result.study
        || a.result.mesh != b.result.mesh
        || a.canonical_document_sha256 != b.canonical_document_sha256
        || a.input_snapshot_sha256 != b.input_snapshot_sha256
    {
        return Err("Mouth comparison requires identical snapshot, geometry and scientific inputs except the declared mouth model".into());
    }
    let (local, duct) =
        if rank(&a.result.study.mouth_termination) < rank(&b.result.study.mouth_termination) {
            (a, b)
        } else {
            (b, a)
        };
    let mut absolute = Vec::new();
    let mut relative = Vec::new();
    let mut maximum = 0_f64;
    for (x, y) in local.result.points.iter().zip(&duct.result.points) {
        let x = x.mouth_pressure_per_source_velocity_pa_s_per_m;
        let y = y.mouth_pressure_per_source_velocity_pa_s_per_m;
        let delta = (x[0] - y[0]).hypot(x[1] - y[1]);
        let magnitude = y[0].hypot(y[1]);
        if magnitude == 0. {
            return Err(
                "Reference transfer is exactly zero; relative mouth sensitivity is unavailable"
                    .into(),
            );
        }
        let ratio = 100. * delta / magnitude;
        if !ratio.is_finite() {
            return Err("Mouth sensitivity ratio is nonfinite".into());
        }
        absolute.push(delta);
        relative.push(ratio);
        maximum = maximum.max(ratio);
    }
    Ok(BoundaryComparison {
        frequencies_hz: duct.result.points.iter().map(|p| p.frequency_hz).collect(),
        relative_mouth_difference_percent: relative,
        absolute_mouth_difference_pa_s_per_m: absolute,
        maximum_relative_difference_percent: maximum,
        alternative_study_id: b.study_id.clone(),
        reference_label: duct.result.study.mouth_termination.label().into(),
    })
}

/// Saved three-level refinement evidence on identical physical inputs and snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideRefinement {
    pub study_ids: Vec<String>,
    pub pressure_nodes: Vec<usize>,
    /// Max complex changes [input impedance, mouth transfer, far coefficient] per step.
    pub successive_relative_changes: [[f64; 3]; 2],
    pub criterion_met: bool,
}

/// Assesses a three-level baffle mesh ladder without promoting physical qualification.
///
/// # Errors
/// Rejects missing levels, changed physical inputs, snapshots or nonincreasing meshes.
pub fn assess_refinement(
    current: &GuideRun,
    others: &[GuideRun],
) -> Result<GuideRefinement, String> {
    use crate::guide::MouthTermination;
    current.validate()?;
    if !matches!(
        current.result.study.mouth_termination,
        MouthTermination::InfiniteRigidBaffle { .. }
    ) {
        return Err("This refinement assessment requires coupled baffle radiation".into());
    }
    let mut levels = vec![current];
    for other in others {
        let mut normalized = other.result.study.clone();
        normalized.axial_cells = current.result.study.axial_cells;
        normalized.radial_cells_per_band = current.result.study.radial_cells_per_band;
        if normalized == current.result.study
            && other.canonical_document_sha256 == current.canonical_document_sha256
            && other.input_snapshot_sha256 == current.input_snapshot_sha256
        {
            other.validate()?;
            levels.push(other);
        }
    }
    levels.sort_by_key(|r| {
        (
            r.result.study.axial_cells,
            r.result.study.radial_cells_per_band,
        )
    });
    levels.dedup_by_key(|r| {
        (
            r.result.study.axial_cells,
            r.result.study.radial_cells_per_band,
        )
    });
    if levels.len() != 3
        || levels.windows(2).any(|w| {
            w[0].result.study.axial_cells >= w[1].result.study.axial_cells
                || w[0].result.study.radial_cells_per_band
                    >= w[1].result.study.radial_cells_per_band
                || w[0].result.mesh.nodes.len() >= w[1].result.mesh.nodes.len()
        })
    {
        return Err("Run exactly three distinct increasing axial/radial mesh levels on identical scientific inputs".into());
    }
    let changes = sampled_changes(&levels)?;
    // Matches the declared sampled campaign criterion, not an absolute error bound.
    let criterion_met = (0..3).all(|i| changes[1][i] <= 0.01 && changes[1][i] <= changes[0][i]);
    Ok(GuideRefinement {
        study_ids: levels.iter().map(|r| r.study_id.clone()).collect(),
        pressure_nodes: levels.iter().map(|r| r.result.mesh.nodes.len()).collect(),
        successive_relative_changes: changes,
        criterion_met,
    })
}

// Same complex observables and normalizations for joint and separate ladders.
fn sampled_changes(levels: &[&GuideRun]) -> Result<[[f64; 3]; 2], String> {
    let mut changes = [[0_f64; 3]; 2];
    for (step, pair) in levels.windows(2).enumerate() {
        for (a, b) in pair[0].result.points.iter().zip(&pair[1].result.points) {
            for (field, (x, y)) in [
                (a.input_impedance_pa_s_per_m3, b.input_impedance_pa_s_per_m3),
                (
                    a.mouth_pressure_per_source_velocity_pa_s_per_m,
                    b.mouth_pressure_per_source_velocity_pa_s_per_m,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let magnitude = y[0].hypot(y[1]);
                if magnitude == 0. {
                    return Err("Refinement reference observable is zero".into());
                }
                changes[step][field] =
                    changes[step][field].max((x[0] - y[0]).hypot(x[1] - y[1]) / magnitude);
            }
            let a = a
                .baffled_radiation
                .as_ref()
                .ok_or("Missing coarse radiation")?;
            let b = b
                .baffled_radiation
                .as_ref()
                .ok_or("Missing fine radiation")?;
            if a.far_field_angles_degrees != b.far_field_angles_degrees {
                return Err("Changed far-field angular grid".into());
            }
            let scale = b
                .far_field_pressure_radius_product_pa_m
                .iter()
                .map(|v| v[0].hypot(v[1]))
                .fold(0_f64, f64::max);
            if scale == 0. {
                return Err("Refinement angular reference is zero".into());
            }
            let delta = a
                .far_field_pressure_radius_product_pa_m
                .iter()
                .zip(&b.far_field_pressure_radius_product_pa_m)
                .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                .fold(0_f64, f64::max);
            changes[step][2] = changes[step][2].max(delta / scale);
        }
    }
    if changes.iter().flatten().any(|v| !v.is_finite()) {
        return Err("Refinement metric is not representable".into());
    }
    Ok(changes)
}
