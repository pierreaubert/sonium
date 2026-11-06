//! Frozen radius endpoint scenarios and separately grouped sampled minimax scores.

// Rust guideline compliant 2026-10-09

use crate::guide_design::{DesignPlan, SampledChoice, Scores};
use serde::{Deserialize, Serialize};

/// Absolute assumed radius tolerance, independent of a probability distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadiusTolerance {
    pub schema_version: u32,
    pub nominal_radii_m: Vec<f64>,
    pub half_width_m: f64,
}

impl RadiusTolerance {
    /// Freeze nominal/lower/upper points, reusing exact overlapping radii.
    ///
    /// Two or three nominal candidates fit the existing nine-trial budget.
    /// These endpoints are samples, not bounds on unsampled objective values.
    ///
    /// # Errors
    /// Rejects invalid schemas, budgets, duplicate nominal radii or aliased endpoints.
    pub fn radii(&self) -> Result<Vec<f64>, String> {
        if self.schema_version != 1
            || !(2..=3).contains(&self.nominal_radii_m.len())
            || !self.half_width_m.is_finite()
            || self.half_width_m <= 0.
        {
            return Err(
                "Radius tolerance needs2..3 nominal candidates and a positive finite half-width"
                    .into(),
            );
        }
        let mut radii = Vec::new();
        for (i, &r) in self.nominal_radii_m.iter().enumerate() {
            let lo = r - self.half_width_m;
            let hi = r + self.half_width_m;
            if !r.is_finite()
                || !lo.is_finite()
                || !hi.is_finite()
                || lo <= 0.
                || lo >= r
                || hi <= r
                || self.nominal_radii_m[..i].contains(&r)
            {
                return Err(
                    "Radius tolerance needs distinct positive, representable endpoints".into(),
                );
            }
            for sample in [r, lo, hi] {
                if !radii.contains(&sample) {
                    radii.push(sample);
                }
            }
        }
        Ok(radii)
    }
}

/// Prepare endpoint trials without changing targets, drive or nonradius controls.
///
/// # Errors
/// Rejects invalid nominal plans, nested tolerances or invalid endpoint geometries.
pub fn prepare(nominal: &DesignPlan, half_width_m: f64) -> Result<DesignPlan, String> {
    nominal.document()?;
    if nominal.radius_tolerance.is_some() {
        return Err("Use an original nominal design plan, not nested tolerance scenarios".into());
    }
    let recipe = RadiusTolerance {
        schema_version: 1,
        nominal_radii_m: nominal.mouth_radii_m.clone(),
        half_width_m,
    };
    let mut plan = nominal.clone();
    plan.mouth_radii_m = recipe.radii()?;
    plan.radius_tolerance = Some(recipe);
    plan.document()?;
    Ok(plan)
}

/// Nominal/lower/upper scores over the same frozen baseline and target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub nominal_study_id: String,
    pub radii_m: [f64; 3],
    pub case_study_ids: [String; 3],
    pub samples: [Scores; 3],
    pub width_error_range_degrees: Option<[f64; 2]>,
    pub sampled_constraints_met: bool,
    pub failing_study_ids: Vec<String>,
}

/// Reconstructed sampled worst-case assessment, without continuous or physical acceptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub groups: Vec<Group>,
    pub scope: String,
}
impl Report {
    /// Rank nominal candidates by their largest observed width error after constraints.
    pub fn sampled_choice(&self) -> SampledChoice {
        let mut eligible = Vec::new();
        let mut best: Option<(&str, f64)> = None;
        for group in &self.groups {
            if group.sampled_constraints_met
                && group.failing_study_ids.is_empty()
                && let Some([_, worst]) = group
                    .width_error_range_degrees
                    .filter(|r| r.iter().all(|x| x.is_finite() && *x >= 0.) && r[0] <= r[1])
            {
                eligible.push(group.nominal_study_id.clone());
                if best.is_none_or(|(_, v)| worst < v) {
                    best = Some((&group.nominal_study_id, worst));
                }
            }
        }
        SampledChoice {
            eligible_study_ids: eligible,
            lowest_width_error_study_id: best.map(|x| x.0.to_owned()),
            scope: self.scope.clone(),
        }
    }
}

/// Group verified scenario scores; each sample retains the same nominal baseline reference.
///
/// Call after original acoustic reconstruction and, for loaded scores, product verification.
/// This arithmetic cannot establish authenticity, numerical or continuous-range accuracy.
///
/// # Errors
/// Rejects invalid plans, incomplete/misordered score arrays or contradictory score fields.
pub fn assess(plan: &DesignPlan, scores: &[Scores]) -> Result<Option<Report>, String> {
    plan.document()?;
    let Some(recipe) = &plan.radius_tolerance else {
        return Ok(None);
    };
    let radii = recipe.radii()?;
    if scores.len() != radii.len() {
        return Err("Tolerance scenarios are incomplete".into());
    }
    for score in scores {
        if score
            .rms_width_error_degrees
            .is_some_and(|v| !v.is_finite() || v < 0.)
            || score
                .on_axis_ripple_db
                .is_some_and(|v| !v.is_finite() || v < 0.)
            || score
                .worst_sensitivity_loss_db
                .is_some_and(|v| !v.is_finite())
            || score.sampled_constraints_met
                && (!score.constraint_failures.is_empty()
                    || score.rms_width_error_degrees.is_none()
                    || score.on_axis_ripple_db.is_none()
                    || score.worst_sensitivity_loss_db.is_none())
        {
            return Err("Tolerance score fields are invalid or contradictory".into());
        }
    }
    let mut groups = Vec::new();
    for &nominal in &recipe.nominal_radii_m {
        let samples_radii = [
            nominal,
            nominal - recipe.half_width_m,
            nominal + recipe.half_width_m,
        ];
        let mut indices = [0; 3];
        for (i, r) in samples_radii.iter().enumerate() {
            indices[i] = radii
                .iter()
                .position(|v| v.to_bits() == r.to_bits())
                .ok_or("Tolerance scenario radius missing")?;
        }
        let ids = indices
            .map(|i| plan.case_study_id(i))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let case_study_ids: [String; 3] = ids
            .try_into()
            .map_err(|_| "Tolerance scenario count changed")?;
        let samples = indices.map(|i| scores[i].clone());
        let widths = samples
            .iter()
            .map(|s| s.rms_width_error_degrees)
            .collect::<Option<Vec<_>>>();
        let width_error_range_degrees = widths.map(|v| {
            [
                v.iter().copied().fold(f64::INFINITY, f64::min),
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ]
        });
        let failing_study_ids = samples
            .iter()
            .zip(&case_study_ids)
            .filter(|(s, _)| {
                !s.sampled_constraints_met
                    || !s.constraint_failures.is_empty()
                    || s.rms_width_error_degrees.is_none()
            })
            .map(|(_, id)| id.clone())
            .collect::<Vec<_>>();
        groups.push(Group {
            nominal_study_id: case_study_ids[0].clone(),
            radii_m: samples_radii,
            case_study_ids,
            samples,
            width_error_range_degrees,
            sampled_constraints_met: failing_study_ids.is_empty(),
            failing_study_ids,
        });
    }
    Ok(Some(Report {groups,scope:"Sampled radius tolerance only: nominal/lower/upper endpoints with fixed targets and nominal-baseline reference. Eligible nominal groups meet every sampled constraint; minimax compares the largest observed width error, with baseline-first exact ties. No probability, continuous interval bound, numerical qualification or accepted design is established.".into()}))
}
