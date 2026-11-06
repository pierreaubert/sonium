//! Same-control design frequency follow-ups and separately reported sampled score changes.

// Rust guideline compliant 2026-10-09

use crate::{
    document::StudyInputs,
    guide::{GuideRun, GuideStudy},
    guide_design::{DesignPlan, Scores},
    guide_design_archive::DesignArchive,
};
use serde::{Deserialize, Serialize};

fn source(plan: &DesignPlan) -> Result<&GuideStudy, String> {
    plan.baseline
        .studies
        .iter()
        .find(|s| s.study.id == plan.study_id)
        .and_then(|s| match s.inputs.as_ref() {
            Some(StudyInputs::ResolvedGuide { study }) => Some(study),
            _ => None,
        })
        .ok_or_else(|| "Design source guide missing".into())
}

/// Inserts one exact arithmetic midpoint per interval without changing other controls.
///
/// The same radii, targets and optional terminal drive remain frozen. The original
/// plan is unchanged; the derived baseline changes only the selected frequency grid.
///
/// # Errors
/// Rejects invalid plans, aliased midpoints or a derived grid above128 frequencies.
pub fn refine(plan: &DesignPlan) -> Result<DesignPlan, String> {
    plan.document()?;
    let grid = &source(plan)?.frequencies_hz;
    // Resolved guides permit at most128 samples; one midpoint pass fits from64.
    if !(2..=64).contains(&grid.len()) {
        return Err("Design frequency refinement needs2..64 source samples".into());
    }
    let mut frequencies = Vec::with_capacity(2 * grid.len() - 1);
    for pair in grid.windows(2) {
        let middle = pair[0] + (pair[1] - pair[0]) / 2.;
        if !middle.is_finite() || middle <= pair[0] || middle >= pair[1] {
            return Err("Design midpoint is not distinctly representable".into());
        }
        frequencies.extend([pair[0], middle]);
    }
    frequencies.push(*grid.last().ok_or("Empty design frequency grid")?);
    let mut refined = plan.clone();
    let spec = refined
        .baseline
        .studies
        .iter_mut()
        .find(|s| s.study.id == plan.study_id)
        .ok_or("Design source missing")?;
    let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
        return Err("Design guide inputs missing".into());
    };
    study.frequencies_hz = frequencies;
    refined.document()?;
    Ok(refined)
}

/// One fixed-radius score change; ranks are exploratory sampled order only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseChange {
    pub index: usize,
    pub coarse: Scores,
    pub fine: Scores,
    pub coarse_rank: Option<usize>,
    pub fine_rank: Option<usize>,
}

/// Constraints-first sampled order, separate from numerical and physical acceptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreChange {
    pub cases: Vec<CaseChange>,
    pub coarse_order: Vec<usize>,
    pub fine_order: Vec<usize>,
    pub feasibility_changed: bool,
    pub order_changed: bool,
}

/// Compare reconstructed score arrays in identical frozen radius order.
///
/// Use original-artifact reconstruction, including product reconstruction for
/// loaded voltage scores. This arithmetic does not validate a driver model.
///
/// # Errors
/// Rejects different case counts or counts outside the existing2..9 trial budget.
pub fn score_changes(coarse: &[Scores], fine: &[Scores]) -> Result<ScoreChange, String> {
    if coarse.len() != fine.len() || !(2..=9).contains(&coarse.len()) {
        return Err("Design comparison cases do not match".into());
    }
    let order = |cases: &[Scores]| {
        let mut eligible = cases
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                (c.sampled_constraints_met && c.constraint_failures.is_empty())
                    .then_some(c.rms_width_error_degrees)
                    .flatten()
                    .filter(|v| v.is_finite() && *v >= 0.)
                    .map(|score| (i, score))
            })
            .collect::<Vec<_>>();
        eligible.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        eligible.into_iter().map(|(i, _)| i).collect::<Vec<_>>()
    };
    let coarse_order = order(coarse);
    let fine_order = order(fine);
    Ok(ScoreChange {
        feasibility_changed: coarse
            .iter()
            .zip(fine)
            .any(|(a, b)| a.sampled_constraints_met != b.sampled_constraints_met),
        order_changed: coarse_order != fine_order,
        cases: coarse
            .iter()
            .zip(fine)
            .enumerate()
            .map(|(index, (a, b))| CaseChange {
                index,
                coarse: a.clone(),
                fine: b.clone(),
                coarse_rank: coarse_order.iter().position(|i| *i == index).map(|i| i + 1),
                fine_rank: fine_order.iter().position(|i| *i == index).map(|i| i + 1),
            })
            .collect(),
        coarse_order,
        fine_order,
    })
}

/// One nominal candidate's endpoint group before and after frequency refinement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupCaseChange {
    pub nominal_radius_m: f64,
    pub coarse: crate::guide_design_tolerance::Group,
    pub fine: crate::guide_design_tolerance::Group,
    pub coarse_rank: Option<usize>,
    pub fine_rank: Option<usize>,
}

/// Constraints-first minimax order over complete nominal/lower/upper groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupChange {
    pub cases: Vec<GroupCaseChange>,
    pub coarse_order: Vec<String>,
    pub fine_order: Vec<String>,
    pub feasibility_changed: bool,
    pub order_changed: bool,
}

/// Separate original-source and independently reconstructed fixed-voltage group changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToleranceChange {
    pub source: GroupChange,
    pub voltage: Option<GroupChange>,
}

/// Compare reconstructed tolerance groups on otherwise identical frozen design plans.
///
/// Original acoustic and, when applicable, product reconstruction must precede
/// this arithmetic. Eligible groups pass every endpoint constraint; ranking uses
/// the largest observed width error and retains nominal-order exact ties.
///
/// # Errors
/// Rejects incompatible recipes, missing/misordered or contradictory score arrays.
pub fn group_changes(
    coarse_plan: &DesignPlan,
    fine_plan: &DesignPlan,
    coarse: &[Scores],
    fine: &[Scores],
) -> Result<Option<GroupChange>, String> {
    if coarse_plan.radius_tolerance != fine_plan.radius_tolerance
        || coarse_plan.mouth_radii_m != fine_plan.mouth_radii_m
        || coarse_plan.target != fine_plan.target
        || coarse_plan.drive != fine_plan.drive
        || coarse_plan.study_id != fine_plan.study_id
    {
        return Err(
            "Tolerance frequency groups require identical frozen recipes and targets".into(),
        );
    }
    let old = crate::guide_design_tolerance::assess(coarse_plan, coarse)?;
    let new = crate::guide_design_tolerance::assess(fine_plan, fine)?;
    let (Some(old), Some(new)) = (old, new) else {
        return Ok(None);
    };
    if old.groups.len() != new.groups.len()
        || old.groups.iter().zip(&new.groups).any(|(a, b)| {
            a.radii_m != b.radii_m
                || a.case_study_ids != b.case_study_ids
                || a.nominal_study_id != b.nominal_study_id
        })
    {
        return Err("Tolerance frequency group identities differ".into());
    }
    let order = |report: &crate::guide_design_tolerance::Report| {
        let mut rows = report
            .groups
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                (g.sampled_constraints_met && g.failing_study_ids.is_empty())
                    .then_some(g.width_error_range_degrees)
                    .flatten()
                    .map(|range| (i, range[1]))
            })
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        rows.into_iter()
            .map(|(i, _)| report.groups[i].nominal_study_id.clone())
            .collect::<Vec<_>>()
    };
    let coarse_order = order(&old);
    let fine_order = order(&new);
    let cases = old
        .groups
        .into_iter()
        .zip(new.groups)
        .map(|(a, b)| GroupCaseChange {
            nominal_radius_m: a.radii_m[0],
            coarse_rank: coarse_order
                .iter()
                .position(|id| id == &a.nominal_study_id)
                .map(|i| i + 1),
            fine_rank: fine_order
                .iter()
                .position(|id| id == &b.nominal_study_id)
                .map(|i| i + 1),
            coarse: a,
            fine: b,
        })
        .collect::<Vec<_>>();
    Ok(Some(GroupChange {
        feasibility_changed: cases
            .iter()
            .any(|c| c.coarse.sampled_constraints_met != c.fine.sampled_constraints_met),
        order_changed: coarse_order != fine_order,
        coarse_order,
        fine_order,
        cases,
    }))
}

/// Reconstructible frequency comparison with no accepted design or accuracy claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub schema_version: u32,
    pub coarse_plan_sha256: String,
    pub fine_plan_sha256: String,
    pub coarse_input_sha256: String,
    pub fine_input_sha256: String,
    pub coarse_frequencies_hz: Vec<f64>,
    pub fine_frequencies_hz: Vec<f64>,
    pub mouth_radii_m: Vec<f64>,
    /// Full repeated point values, including pressure/aperture/power/far fields.
    pub repeated_points: Vec<usize>,
    pub unchanged_repeated_points: Vec<usize>,
    pub source: ScoreChange,
    /// Added only after full product-worker reconstruction of both loaded archives.
    pub voltage: Option<ScoreChange>,
    /// Version-two endpoint-group diagnostics; absent legacy cases retain their encoding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<ToleranceChange>,
    pub scope: String,
}

impl Comparison {
    /// Check saved diagnostics against a fully reconstructed current comparison.
    ///
    /// Version-one tolerance pairs lack group summaries. Validate every original
    /// legacy field before allowing their freshly reconstructed version-two view.
    /// Missing group data in version two never receives this migration allowance.
    ///
    /// # Errors
    /// Rejects modified diagnostics, unsupported versions and incomplete new reports.
    pub fn verify_reconstruction(&self, expected: &Self) -> Result<(), String> {
        if self == expected {
            return Ok(());
        }
        if self.schema_version == 1
            && self.tolerance.is_none()
            && expected.schema_version == 2
            && expected.tolerance.is_some()
        {
            let mut legacy = expected.clone();
            legacy.schema_version = 1;
            legacy.tolerance = None;
            if self == &legacy {
                return Ok(());
            }
        }
        Err("Design frequency comparison differs from reconstructed originals".into())
    }
}

fn source_scores(archive: &DesignArchive) -> Vec<Scores> {
    archive
        .report
        .cases
        .iter()
        .map(|c| Scores {
            rms_width_error_degrees: c.rms_width_error_degrees,
            on_axis_ripple_db: c.on_axis_ripple_db,
            worst_sensitivity_loss_db: c.worst_sensitivity_loss_db,
            sampled_constraints_met: c.sampled_constraints_met,
            constraint_failures: c.constraint_failures.clone(),
        })
        .collect()
}

/// Reconstruct acoustic originals and compare nested samples under identical executed controls.
///
/// Additional guard frequencies are allowed outside the unchanged scored band.
/// Unexecuted companion studies and project labels may differ; resolved guide
/// geometry, source, medium, discretization, quadrature, limits, radii, targets and
/// optional original drive must agree. Loaded scores require separate product verification.
///
/// # Errors
/// Rejects tampered originals, changed controls/targets/drive and non-nested grids.
pub fn assess_originals(
    coarse: &DesignArchive,
    fine: &DesignArchive,
) -> Result<Comparison, String> {
    coarse.validate_originals()?;
    fine.validate_originals()?;
    let a = source(&coarse.plan)?;
    let b = source(&fine.plan)?;
    let mut normalized = b.clone();
    normalized.frequencies_hz = a.frequencies_hz.clone();
    if *a != normalized
        || coarse.plan.mouth_radii_m != fine.plan.mouth_radii_m
        || coarse.plan.target != fine.plan.target
        || coarse.plan.radius_tolerance != fine.plan.radius_tolerance
        || coarse.plan.drive != fine.plan.drive
        || b.frequencies_hz.len() <= a.frequencies_hz.len()
        || a.frequencies_hz
            .iter()
            .any(|f| !b.frequencies_hz.contains(f))
    {
        return Err("Design frequency comparison needs identical executed controls, radii, targets and drive with a strictly denser nested grid".into());
    }
    let mut repeated_points = vec![];
    let mut unchanged_repeated_points = vec![];
    for (old, new) in coarse.cases.iter().zip(&fine.cases) {
        let old: GuideRun = serde_json::from_str(&old.result_json).map_err(|e| e.to_string())?;
        let new: GuideRun = serde_json::from_str(&new.result_json).map_err(|e| e.to_string())?;
        if old.result.mesh != new.result.mesh {
            return Err("Design pressure mesh changed between frequency sweeps".into());
        }
        let unchanged = old
            .result
            .points
            .iter()
            .filter(|p| new.result.points.iter().any(|q| *p == q))
            .count();
        repeated_points.push(old.result.points.len());
        unchanged_repeated_points.push(unchanged);
    }
    let tolerance = group_changes(
        &coarse.plan,
        &fine.plan,
        &source_scores(coarse),
        &source_scores(fine),
    )?
    .map(|source| ToleranceChange {
        source,
        voltage: None,
    });
    Ok(Comparison {
        schema_version:if tolerance.is_some(){2}else{1},coarse_plan_sha256:coarse.plan.fingerprint()?,fine_plan_sha256:fine.plan.fingerprint()?,
        coarse_input_sha256:coarse.input_sha256.clone(),fine_input_sha256:fine.input_sha256.clone(),
        coarse_frequencies_hz:a.frequencies_hz.clone(),fine_frequencies_hz:b.frequencies_hz.clone(),
        mouth_radii_m:coarse.plan.mouth_radii_m.clone(),repeated_points,unchanged_repeated_points,
        source:score_changes(&source_scores(coarse),&source_scores(fine))?,voltage:None,tolerance,
        scope:"Same executed acoustic controls and frozen radius/target/drive comparison. Source scores use prescribed velocity. Loaded scores require product-worker reconstruction. Additional guard frequencies and unexecuted project companions may differ. Sampled feasibility/order changes are diagnostics; repeated equality is consistency only. No accepted design, sampling/mesh/angle/quadrature accuracy, continuous-band ranking preservation,3D or hardware qualification.".into(),
    })
}
