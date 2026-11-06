//! Controlled saved-run comparisons with replayable empirical refinement evidence.
//!
//! This module performs no solves and makes no hardware-accuracy claim. Original
//! bundles accompany every derived value; validation recomputes the report.

// Rust guideline compliant 2026-10-09

use crate::{
    document::ProjectDocument, radiation_result::PassiveRadiationResult,
    report_bundle::RadiationReportBundle,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Four cases keep offline comparisons and repeated validation bounded.
pub const MAX_EVIDENCE_CASES: usize = 4;
/// Bound combined original artifacts independently of each report's read limit.
pub const MAX_EVIDENCE_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
const SCOPE: &str = "Empirical fixed-polygon one-way BEM refinement at saved frequencies/angles only. No rigorous error bound, closed exterior feedback, full-band, acoustic-load convergence, or measured hardware qualification. Missing measurement evidence remains not tested.";

/// Predeclared observable-change criteria, not certified error bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefinementCriterion {
    /// Maximum final on-axis SPL change, in dB.
    pub on_axis_change_db: f64,
    /// Maximum final receiver-field relative L2 change over saved angles.
    pub field_relative_l2_change: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved() -> PassiveRadiationResult {
        serde_json::from_str(include_str!(
            "../../../../reference/speaker/validation/native-angular-linked-source-v2.result.json"
        ))
        .unwrap()
    }

    #[test]
    fn complex_rotation_is_detected_even_when_magnitudes_and_spl_are_identical() {
        let a = saved();
        let mut b = a.clone();
        for row in &mut b.pressure_rms_pa {
            for p in row {
                *p = [-p[1], p[0]];
            }
        }
        let c = compare(&a, &b, 0, 1, vec![]).unwrap();
        for (i, s) in c.samples.iter().enumerate() {
            assert_eq!(s.on_axis_difference_db, 0.);
            assert!((s.field_relative_l2_change.unwrap() - 2_f64.sqrt()).abs() < 1e-14);
            let p = a.pressure_rms_pa[i][0];
            assert!(
                (s.on_axis_complex_difference_pa - 2_f64.sqrt() * p[0].hypot(p[1])).abs() < 1e-14
            );
        }
    }

    #[test]
    fn candidate_zero_field_keeps_absolute_difference_and_has_no_relative_ratio() {
        let a = saved();
        let mut b = a.clone();
        for row in &mut b.pressure_rms_pa {
            row.fill([0., 0.]);
        }
        let c = compare(&a, &b, 0, 1, vec![]).unwrap();
        assert!(
            c.samples
                .iter()
                .all(|s| s.field_relative_l2_change.is_none() && s.field_difference_l2_pa > 0.)
        );
    }

    #[test]
    fn mixed_receivers_or_frequency_axes_are_never_interpolated() {
        let a = saved();
        let mut b = a.clone();
        b.observation_distance_m += 0.1;
        assert!(compare(&a, &b, 0, 1, vec![]).is_err());
        b = a.clone();
        b.frequencies_hz[1] += 0.1;
        assert!(compare(&a, &b, 0, 1, vec![]).is_err());
    }

    #[test]
    fn input_differences_include_nested_physical_changes() {
        let a = serde_json::json!({"product":{"ports":[{"radius_m":0.03}]},"name":"A"});
        let b = serde_json::json!({"product":{"ports":[{"radius_m":0.04}]},"name":"B"});
        let mut paths = vec![];
        changed_paths(&a, &b, "", &mut paths);
        assert_eq!(paths, vec!["/name", "/product/ports/0/radius_m"]);
    }
}

impl Default for RefinementCriterion {
    fn default() -> Self {
        Self {
            on_axis_change_db: 0.25,
            field_relative_l2_change: 0.01,
        }
    }
}

/// One exact saved frequency; ratios are absent at a zero reference field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceSample {
    /// Saved frequency, without interpolation.
    pub frequency_hz: f64,
    /// Candidate minus reference on-axis SPL in dB.
    pub on_axis_difference_db: f64,
    /// Absolute complex on-axis pressure difference in reported RMS pascals.
    pub on_axis_complex_difference_pa: f64,
    /// L2 pressure difference across the saved receiver grid, in RMS pascals.
    pub field_difference_l2_pa: f64,
    /// Difference norm divided by the candidate field norm; absent for zero norm.
    pub field_relative_l2_change: Option<f64>,
}

/// Comparison with an explicitly indexed reference case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceComparison {
    /// Index of the reference bundle.
    pub reference_case: usize,
    /// Index of the candidate bundle.
    pub candidate_case: usize,
    /// Changed canonical document paths, including mesh controls.
    pub changed_paths: Vec<String>,
    /// Differences on the exact common axes.
    pub samples: Vec<EvidenceSample>,
}

/// Recomputed comparison and the limits of its conclusion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceReport {
    /// Exact common saved frequency axis for response overlays.
    pub frequencies_hz: Vec<f64>,
    /// Saved responses in case order, in reported dB re 20 micropascals.
    pub on_axis_curves_db: Vec<Vec<f64>>,
    /// Every later case compared with the first baseline.
    pub baseline_comparisons: Vec<EvidenceComparison>,
    /// Adjacent cases in the user-supplied coarse-to-fine order.
    pub successive_comparisons: Vec<EvidenceComparison>,
    /// Actual triangle counts, in the same order as the bundles.
    pub triangle_counts: Vec<usize>,
    /// Whether three or more strictly refined cases differ only in allowed controls.
    pub controlled_refinement: bool,
    /// Explicit reasons preventing an empirical refinement conclusion.
    pub limitations: Vec<String>,
    /// True only if final changes meet both criteria and do not increase.
    pub empirical_criterion_met: bool,
    /// Fixed qualification scope retained in every export.
    pub scope: String,
}

/// Self-contained evidence archive with original inputs/results and derived differences.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceArchive {
    /// Evidence format version, currently one.
    pub schema_version: u32,
    /// Criteria supplied before evaluating the selected cases.
    pub criterion: RefinementCriterion,
    /// Immutable originals in explicit baseline/coarse-to-fine order.
    pub cases: Vec<RadiationReportBundle>,
    /// Derived report; consumers must replay validation before use.
    pub report: EvidenceReport,
}

fn changed_paths(a: &Value, b: &Value, path: &str, out: &mut Vec<String>) {
    if a == b {
        return;
    }
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
            for key in keys {
                changed_paths(
                    a.get(key).unwrap_or(&Value::Null),
                    b.get(key).unwrap_or(&Value::Null),
                    &format!("{path}/{key}"),
                    out,
                );
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                changed_paths(a, b, &format!("{path}/{i}"), out);
            }
        }
        _ => out.push(path.to_owned()),
    }
}

fn compare(
    a: &PassiveRadiationResult,
    b: &PassiveRadiationResult,
    reference_case: usize,
    candidate_case: usize,
    changed_paths: Vec<String>,
) -> Result<EvidenceComparison, String> {
    if a.model != b.model
        || a.frequencies_hz != b.frequencies_hz
        || a.observation_distance_m != b.observation_distance_m
        || a.reported_distance_m != b.reported_distance_m
        || a.axis_height_m != b.axis_height_m
        || a.angle_step_degrees != b.angle_step_degrees
    {
        return Err("Compare requires identical model, frequency/angle axes and physical/reporting receivers; no interpolation or automatic normalization".into());
    }
    let mut samples = Vec::with_capacity(a.frequencies_hz.len());
    for (i, f) in a.frequencies_hz.iter().enumerate() {
        let left = &a.pressure_rms_pa[i];
        let right = &b.pressure_rms_pa[i];
        let mut delta = 0_f64;
        let mut norm = 0_f64;
        for (p, q) in left.iter().zip(right) {
            delta = delta.hypot((p[0] - q[0]).hypot(p[1] - q[1]));
            norm = norm.hypot(q[0].hypot(q[1]));
        }
        let relative = (norm > 0.).then(|| delta / norm);
        let sample = EvidenceSample {
            frequency_hz: *f,
            on_axis_difference_db: b.spinorama.on_axis_db[i] - a.spinorama.on_axis_db[i],
            on_axis_complex_difference_pa: (left[0][0] - right[0][0])
                .hypot(left[0][1] - right[0][1]),
            field_difference_l2_pa: delta,
            field_relative_l2_change: relative,
        };
        if !sample.on_axis_difference_db.is_finite()
            || !sample.on_axis_complex_difference_pa.is_finite()
            || !delta.is_finite()
            || relative.is_some_and(|v| !v.is_finite())
        {
            return Err("Evidence differences overflow the finite numeric domain".into());
        }
        samples.push(sample);
    }
    Ok(EvidenceComparison {
        reference_case,
        candidate_case,
        changed_paths,
        samples,
    })
}

fn maxima(c: &EvidenceComparison) -> (f64, f64) {
    c.samples.iter().fold((0_f64, 0_f64), |(a, b), s| {
        (
            a.max(s.on_axis_difference_db.abs()),
            b.max(s.field_relative_l2_change.unwrap_or(f64::INFINITY)),
        )
    })
}

impl EvidenceArchive {
    /// Evaluates saved cases without running or changing a solver.
    ///
    /// # Errors
    /// Rejects oversized/invalid archives, duplicate results, mismatched axes,
    /// unequal source voltages, or invalid predeclared criteria.
    pub fn build(
        cases: Vec<RadiationReportBundle>,
        criterion: RefinementCriterion,
    ) -> Result<Self, String> {
        if !(2..=MAX_EVIDENCE_CASES).contains(&cases.len())
            || cases
                .iter()
                .map(|b| b.input_snapshot_json.len() + b.result_json.len())
                .sum::<usize>()
                > MAX_EVIDENCE_ARTIFACT_BYTES
        {
            return Err(
                "Evidence requires two to four cases within 64 MiB of original artifacts".into(),
            );
        }
        if !criterion.on_axis_change_db.is_finite()
            || criterion.on_axis_change_db <= 0.
            || !criterion.field_relative_l2_change.is_finite()
            || criterion.field_relative_l2_change <= 0.
        {
            return Err("Refinement criteria must be finite and positive".into());
        }
        let mut results = Vec::new();
        let mut documents = Vec::new();
        let mut unique = std::collections::BTreeSet::new();
        for case in &cases {
            case.validate()?;
            if !unique.insert((&case.input_sha256, &case.result_sha256)) {
                return Err(
                    "Repeated identical artifacts cannot count as independent refinement cases"
                        .into(),
                );
            }
            let result: PassiveRadiationResult =
                serde_json::from_str(&case.result_json).map_err(|e| e.to_string())?;
            let doc =
                ProjectDocument::decode(&case.input_snapshot_json).map_err(|e| e.to_string())?;
            let settings = doc
                .studies
                .iter()
                .find(|s| s.study.id == case.study_id)
                .and_then(|s| s.inputs.as_ref());
            if let Some(crate::document::StudyInputs::PassiveRadiation {
                mesh_subdivision_levels,
                mesh_frequency_hz,
                ..
            }) = settings
                && (result.mesh_subdivision_levels != *mesh_subdivision_levels
                    || mesh_frequency_hz.is_some_and(|f| f != result.mesh_frequency_hz))
            {
                return Err("Saved mesh settings disagree with the source study".into());
            }
            results.push(result);
            documents.push(serde_json::to_value(doc).map_err(|e| e.to_string())?);
        }
        // Equality of the canonical source study checks the voltage schedule,
        // switch settings and network inputs again for refinement eligibility.
        // For general A/B, reject changed drive instead of silently normalizing.
        let drives: Vec<_> = documents
            .iter()
            .zip(&cases)
            .map(|(d, c)| {
                let studies = d["studies"].as_array().ok_or("missing studies")?;
                let study = studies
                    .iter()
                    .find(|s| s["study"]["id"] == c.study_id)
                    .ok_or("missing radiation study")?;
                let system_id = &study["inputs"]["system_study_id"];
                let system = studies
                    .iter()
                    .find(|s| &s["study"]["id"] == system_id)
                    .ok_or("missing source study")?;
                Ok(system["inputs"]["drive"].clone())
            })
            .collect::<Result<Vec<_>, String>>()?;
        if drives.windows(2).any(|d| d[0] != d[1]) {
            return Err("Controlled comparisons require identical source-drive schedules".into());
        }
        let comparison = |a: usize, b: usize| {
            let mut paths = Vec::new();
            changed_paths(&documents[a], &documents[b], "", &mut paths);
            compare(&results[a], &results[b], a, b, paths)
        };
        let baseline_comparisons = (1..cases.len())
            .map(|i| comparison(0, i))
            .collect::<Result<Vec<_>, _>>()?;
        let successive_comparisons = (1..cases.len())
            .map(|i| comparison(i - 1, i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut limitations = Vec::new();
        if cases.len() < 3 {
            limitations.push(
                "At least three mesh resolutions are required; two cases are A/B evidence only"
                    .into(),
            );
        }
        for (i, pair) in cases.windows(2).enumerate() {
            let studies = documents[i]["studies"]
                .as_array()
                .ok_or("missing studies")?;
            let index = studies
                .iter()
                .position(|s| s["study"]["id"] == pair[0].study_id)
                .ok_or("missing study")?;
            let allowed = [
                "/name".to_string(),
                format!("/studies/{index}/inputs/mesh_subdivision_levels"),
                format!("/studies/{index}/inputs/max_triangles"),
            ];
            let a = &results[i];
            let b = &results[i + 1];
            let only_controls = pair[0].study_id == pair[1].study_id
                && successive_comparisons[i]
                    .changed_paths
                    .iter()
                    .all(|p| allowed.contains(p));
            let increment = b
                .mesh_subdivision_levels
                .checked_sub(a.mesh_subdivision_levels);
            let triangles_match = increment
                .filter(|v| *v > 0)
                .and_then(|v| 4usize.checked_pow(u32::from(v)))
                .and_then(|factor| a.geometry.triangles.len().checked_mul(factor))
                == Some(b.geometry.triangles.len());
            let areas_match = a.sources.iter().zip(&b.sources).all(|(a, b)| {
                a.source_id == b.source_id
                    && (a.mesh_area_m2 - b.mesh_area_m2).abs() <= 1e-10 * a.mesh_area_m2
            });
            if !only_controls
                || !triangles_match
                || !areas_match
                || a.mesh_frequency_hz != b.mesh_frequency_hz
            {
                limitations.push(format!("Cases {}→{} change physical/study inputs or do not strictly subdivide the same polygons", i+1,i+2));
            }
        }
        for (i, r) in results.iter().enumerate() {
            if r.solver_provenance["residual_gate"]["status"] != "passed" {
                limitations.push(format!("Case {} has no passed saved residual gate", i + 1));
            }
        }
        let controlled_refinement = limitations.is_empty();
        let mut empirical_criterion_met = false;
        if controlled_refinement {
            let last = maxima(&successive_comparisons[successive_comparisons.len() - 1]);
            let prior = maxima(&successive_comparisons[successive_comparisons.len() - 2]);
            empirical_criterion_met = last.0 <= criterion.on_axis_change_db
                && last.1 <= criterion.field_relative_l2_change
                && last.0 <= prior.0
                && last.1 <= prior.1;
            if !empirical_criterion_met {
                limitations.push("Final observed changes exceed a declared criterion, increase, or have undefined relative reference".into());
            }
        }
        let report = EvidenceReport {
            frequencies_hz: results[0].frequencies_hz.clone(),
            on_axis_curves_db: results
                .iter()
                .map(|r| r.spinorama.on_axis_db.clone())
                .collect(),
            baseline_comparisons,
            successive_comparisons,
            triangle_counts: results.iter().map(|r| r.geometry.triangles.len()).collect(),
            controlled_refinement,
            limitations,
            empirical_criterion_met,
            scope: SCOPE.into(),
        };
        Ok(Self {
            schema_version: 1,
            criterion,
            cases,
            report,
        })
    }

    /// Recomputes all differences and checks original artifact identities.
    ///
    /// # Errors
    /// Rejects unsupported versions, changed artifacts, criteria or derived data.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("Unsupported evidence archive version".into());
        }
        let rebuilt = Self::build(self.cases.clone(), self.criterion)?;
        if rebuilt.report != self.report {
            return Err("Evidence derived values or conclusion changed; replay failed".into());
        }
        Ok(())
    }
}
