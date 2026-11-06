//! Design scores and sampled limits from original distributed two-face spatial states.

// Rust guideline compliant 2026-10-09

use crate::{
    spatial_reference::{Point, Report},
    studio_whole::Settings,
};
use serde::{Deserialize, Serialize};

/// Original spatial sweep metrics and the declared physical bound directions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub minimum_impedance_real_ohm: Option<f64>,
    pub peak_axial_excursion_m: f64,
    pub impedance_margin_ohm: Option<f64>,
    pub excursion_margin_m: Option<f64>,
    pub feasible: bool,
    /// Continuous retained-field bounds when the executed source supplies them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous: Option<ContinuousLimits>,
}
pub(crate) fn summarize(
    states: &[&crate::spatial_operating::Operating],
    settings: &Settings,
) -> Limits {
    let mut minimum: Option<f64> = None;
    let mut peak = 0_f64;
    let mut impedance_available = !states.is_empty();
    for state in states {
        if let Some(z) = state.impedance_ohm {
            minimum = Some(minimum.map_or(z[0], |m| m.min(z[0])));
        } else {
            impedance_available = false;
        }
        peak = peak.max(state.peak_axial_excursion_m);
    }
    if !impedance_available {
        minimum = None;
    }
    let impedance_margin = settings
        .minimum_impedance_ohm
        .and_then(|limit| minimum.map(|m| m - limit));
    let excursion_margin = settings.maximum_excursion_m.map(|limit| limit - peak);
    let feasible = impedance_available
        && minimum.is_some()
        && impedance_margin.is_none_or(|v| v.is_finite() && v >= 0.)
        && excursion_margin.is_none_or(|v| v.is_finite() && v >= 0.);
    Limits {
        minimum_impedance_real_ohm: minimum,
        peak_axial_excursion_m: peak,
        impedance_margin_ohm: impedance_margin,
        excursion_margin_m: excursion_margin,
        feasible,
        continuous: None,
    }
}
/// Maximum continuous peak interval over all original frequency states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousLimits {
    pub lower_peak_m: f64,
    pub upper_peak_m: f64,
    /// No requested excursion limit leaves its decision unassessed.
    pub verdict: Option<crate::field_peak::Verdict>,
}

pub(crate) fn validate_source(report: &Report, settings: &Settings) -> Result<(), String> {
    let policy = settings.spatial_source;
    if report.schema_version != if policy.is_legacy() { 3 } else { 4 }
        || report.source.as_ref().map_or(!policy.is_legacy(), |s| {
            s.policy != policy || s.degree != policy.degree()
        })
    {
        return Err(
            "Spatial campaign needs schema-3 legacy or schema-4 consistent operating fields and matching degree/force policy"
                .into(),
        );
    }
    Ok(())
}

pub(crate) fn summarize_points(points: &[&Point], settings: &Settings) -> Result<Limits, String> {
    let states = points
        .iter()
        .map(|p| {
            p.operating
                .as_ref()
                .ok_or("Original spatial operating fields missing")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut result = summarize(&states, settings);
    if !settings.spatial_source.is_legacy() {
        if points.is_empty() {
            return Err("Continuous operating assessment needs original points".into());
        }
        let mut lower = 0_f64;
        let mut upper = 0_f64;
        for point in points {
            let bounds = point
                .continuous_peak
                .as_ref()
                .ok_or("Original continuous peak bounds missing")?;
            bounds.assess_limit(0.).map_err(|e| e.to_string())?;
            if bounds.degree != settings.spatial_source.degree() {
                return Err("Continuous bounds differ from the executed source degree".into());
            }
            lower = lower.max(bounds.lower_peak_m);
            upper = upper.max(bounds.upper_peak_m);
        }
        use crate::field_peak::Verdict;
        let verdict = settings.maximum_excursion_m.map(|limit| {
            if upper <= limit {
                Verdict::Within
            } else if lower > limit {
                Verdict::Exceeded
            } else {
                Verdict::Unresolved
            }
        });
        result.excursion_margin_m = settings.maximum_excursion_m.map(|limit| limit - upper);
        result.feasible &= verdict.is_none_or(|v| v == Verdict::Within);
        result.continuous = Some(ContinuousLimits {
            lower_peak_m: lower,
            upper_peak_m: upper,
            verdict,
        });
    }
    Ok(result)
}

/// Raw spatial objective and separate sampled eligibility gates; never physical qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    /// Zero or unrepresentable pressure has no logarithmic sample, never a floor.
    pub response_db: Vec<Option<f64>>,
    pub rms_error_db: Option<f64>,
    pub maximum_error_db: Option<f64>,
    pub scoring_error: Option<String>,
    pub operating: Limits,
    pub work_met: bool,
    pub radiation_met: bool,
    pub eligible: bool,
}
pub(crate) fn evaluate(
    report: &Report,
    settings: &Settings,
    target: &[f64],
) -> Result<Evaluation, String> {
    validate_source(report, settings)?;
    let points = report
        .points
        .iter()
        .filter(|p| p.motion == settings.spatial_source.motions()[0])
        .collect::<Vec<_>>();
    if points.len() != target.len()
        || points.len() != settings.frequencies_hz.len()
        || points.is_empty()
    {
        return Err("Spatial objective samples differ from the frozen frequency grid".into());
    }
    let mut response = Vec::new();
    for (point, frequency) in points.iter().zip(&settings.frequencies_hz) {
        if point.frequency_hz != *frequency {
            return Err("Spatial objective frequency differs".into());
        }
        let operating = point
            .operating
            .as_ref()
            .ok_or("Original spatial operating fields missing")?;
        operating.validate(
            settings.voltage_rms_v,
            point.current_rms_a,
            point.solid_dofs / 2,
        )?;
        let p = point.far_field_pressure_rms_pa[0].hypot(point.far_field_pressure_rms_pa[1]);
        response.push((p > 0. && p.is_finite()).then(|| 20. * (p.log10() - 0.00002_f64.log10())));
    }
    let operating = summarize_points(&points, settings)?;
    let values = response.iter().copied().collect::<Option<Vec<_>>>();
    let scores = values
        .as_ref()
        .map(|v| crate::whole_design::errors(v, target));
    let available = scores.is_some_and(|(r, m)| r.is_finite() && m.is_finite());
    // Original work/equation closures were validated by Run::bind. Retain signed
    // solid/electrical dissipation as a separate passivity condition for scoring.
    let work = points
        .iter()
        .all(|p| p.electrical_input_w >= 0. && p.electrical_loss_w >= 0. && p.solid_loss_w >= 0.);
    let radiation = points.iter().all(|p| {
        p.radiation.within_tolerance
            && p.radiation.angular_quadrature_within_tolerance
            && p.radiation.signed_powers_nonnegative
    });
    Ok(Evaluation {
        response_db:response,
        rms_error_db: if available { scores.map(|v| v.0) } else { None },
        maximum_error_db: if available { scores.map(|v| v.1) } else { None },
        scoring_error:(!available).then(||"Spatial logarithmic score unavailable: zero/unrepresentable pressure or error overflow; original phasors retained".into()),
        eligible:available && operating.feasible && work && radiation,
        operating,work_met:work,radiation_met:radiation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn original_states() -> (Report, Settings) {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../reference/speaker/validation/interface-projection-qa-v1/package");
        let report: serde_json::Value = serde_json::from_slice(
            &std::fs::read(folder.join("whole-speaker-report.json")).unwrap(),
        )
        .unwrap();
        let mut reference: Report =
            serde_json::from_value(report["spatial_reference"].clone()).unwrap();
        // Test-only reduction of actual archived original x vectors. Production
        // deliberately refuses old reports without worker-owned operating fields.
        reference.schema_version = 3;
        for point in &mut reference.points {
            let equations: serde_json::Value =
                serde_json::from_slice(&std::fs::read(folder.join(&point.equations_file)).unwrap())
                    .unwrap();
            let axial = (0..point.solid_dofs / 2)
                .map(|i| {
                    let v = &equations["x"][point.fluid_dofs + 2 * i + 1];
                    [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
                })
                .collect::<Vec<_>>();
            point.operating = Some(
                crate::spatial_operating::Operating::from_state(1., point.current_rms_a, &axial)
                    .unwrap(),
            );
        }
        let source: crate::document::ProjectDocument = crate::document::ProjectDocument::decode(
            &std::fs::read_to_string(folder.join("sonium-project.json")).unwrap(),
        )
        .unwrap();
        let Some(crate::document::StudyInputs::StudioWholeSpeaker { request }) =
            &source.studies[0].inputs
        else {
            panic!()
        };
        (reference, request.settings().unwrap())
    }
    #[test]
    fn spatial_scores_use_their_own_phasors_currents_and_nodal_excursion() {
        let (reference, settings) = original_states();
        let score = evaluate(&reference, &settings, &[28., 66., 62.]).unwrap();
        assert!(
            score.eligible && score.operating.feasible && score.work_met && score.radiation_met
        );
        assert!((score.response_db[0].unwrap() - 28.626544629474424).abs() < 1e-12);
        assert!(score.operating.minimum_impedance_real_ohm.unwrap() > 4.);
        assert!(score.operating.peak_axial_excursion_m > 0.);
        let mut limited = settings.clone();
        limited.minimum_impedance_ohm = Some(100.);
        let rejected = evaluate(&reference, &limited, &[28., 66., 62.]).unwrap();
        assert!(!rejected.eligible && rejected.operating.impedance_margin_ohm.unwrap() < 0.);
        assert_eq!(score.rms_error_db, rejected.rms_error_db);
        limited = settings;
        limited.maximum_excursion_m = Some(1e-12);
        let rejected = evaluate(&reference, &limited, &[28., 66., 62.]).unwrap();
        assert!(!rejected.eligible && rejected.operating.excursion_margin_m.unwrap() < 0.);
    }
    #[test]
    fn radiation_and_passivity_gates_do_not_discard_original_raw_scores() {
        let (mut reference, settings) = original_states();
        let score = evaluate(&reference, &settings, &[28., 66., 62.]).unwrap();
        reference.points[0].radiation.within_tolerance = false;
        let rejected = evaluate(&reference, &settings, &[28., 66., 62.]).unwrap();
        assert!(!rejected.eligible && !rejected.radiation_met);
        assert_eq!(score.rms_error_db, rejected.rms_error_db);
        reference.points[0].radiation.within_tolerance = true;
        reference.points[0].solid_loss_w = -1e-15;
        let rejected = evaluate(&reference, &settings, &[28., 66., 62.]).unwrap();
        assert!(!rejected.work_met && !rejected.eligible);
    }
    #[test]
    fn zero_pressure_or_missing_original_metrics_cannot_receive_a_fallback_score() {
        let (mut reference, settings) = original_states();
        reference.points[0].far_field_pressure_rms_pa = [0., 0.];
        let score = evaluate(&reference, &settings, &[28., 66., 62.]).unwrap();
        assert_eq!(score.response_db[0], None);
        assert!(score.rms_error_db.is_none() && score.scoring_error.is_some() && !score.eligible);
        reference.points[0].operating = None;
        assert!(evaluate(&reference, &settings, &[28., 66., 62.]).is_err());
    }
    fn consistent_states() -> (Report, Settings) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../reference/speaker/validation/canonical-quadratic-source-qa-v1");
        let document = crate::document::ProjectDocument::decode(
            &std::fs::read_to_string(root.join("projects/consistent_p2.json")).unwrap(),
        )
        .unwrap();
        let settings = match document.studies[0].inputs.as_ref().unwrap() {
            crate::document::StudyInputs::StudioWholeSpeaker { request } => {
                request.settings().unwrap()
            }
            _ => panic!("whole source missing"),
        };
        let outcomes: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("runtime-final/outcomes.json")).unwrap(),
        )
        .unwrap();
        let id = outcomes
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["policy"] == "consistent_p2")
            .unwrap()["job"]["id"]
            .as_str()
            .unwrap();
        let run: crate::studio_whole::Run = serde_json::from_slice(
            &std::fs::read(root.join("runtime-final/jobs").join(id).join("result.json")).unwrap(),
        )
        .unwrap();
        let native: serde_json::Value = serde_json::from_str(&run.report_json).unwrap();
        (
            serde_json::from_value(native["spatial_reference"].clone()).unwrap(),
            settings,
        )
    }
    #[test]
    fn continuous_limit_uncertainty_and_witnessed_exceedance_block_a_nodal_false_pass() {
        use crate::field_peak::Verdict;
        let (mut report, mut settings) = consistent_states();
        let peak = report
            .points
            .iter()
            .filter(|p| p.motion == settings.spatial_source.motions()[0])
            .map(|p| p.operating.as_ref().unwrap().peak_axial_excursion_m)
            .fold(0_f64, f64::max);
        settings.maximum_excursion_m = Some(1.2 * peak);
        // Owned test-only widening of valid intervals; publication/replay separately
        // recomputes the original field and refuses substituted certificates.
        for point in &mut report.points {
            let bound = point.continuous_peak.as_mut().unwrap();
            bound.lower_peak_m = 0.5 * peak;
            bound.upper_peak_m = 2. * peak;
        }
        let score = evaluate(&report, &settings, &[50.; 3]).unwrap();
        assert!(score.operating.peak_axial_excursion_m < settings.maximum_excursion_m.unwrap());
        assert_eq!(
            score.operating.continuous.as_ref().unwrap().verdict,
            Some(Verdict::Unresolved)
        );
        assert!(!score.operating.feasible && !score.eligible);
        for point in &mut report.points {
            point.continuous_peak.as_mut().unwrap().lower_peak_m = 1.5 * peak;
        }
        let score = evaluate(&report, &settings, &[50.; 3]).unwrap();
        assert_eq!(
            score.operating.continuous.as_ref().unwrap().verdict,
            Some(Verdict::Exceeded)
        );
        assert!(!score.operating.feasible && !score.eligible);
        settings.maximum_excursion_m = Some(3. * peak);
        let score = evaluate(&report, &settings, &[50.; 3]).unwrap();
        assert_eq!(
            score.operating.continuous.as_ref().unwrap().verdict,
            Some(Verdict::Within)
        );
        assert!(score.operating.feasible);
    }
    #[test]
    fn missing_continuous_bounds_and_changed_degree_cannot_fall_back_to_nodal_limits() {
        let (mut report, settings) = consistent_states();
        report.points[0].continuous_peak = None;
        assert!(evaluate(&report, &settings, &[50.; 3]).is_err());
        let (report, mut settings) = consistent_states();
        settings.spatial_source = crate::spatial_source::Policy::ConsistentP1;
        assert!(evaluate(&report, &settings, &[50.; 3]).is_err());
    }
}
