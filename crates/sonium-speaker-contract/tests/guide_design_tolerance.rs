//! Radius endpoint controls, sampled minimax decisions and legacy compatibility.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::StudyInputs,
    guide_design::Scores,
    guide_design_archive::DesignArchive,
    guide_design_tolerance::{RadiusTolerance, assess, prepare},
};

fn original() -> DesignArchive {
    let p=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/guide-design-campaign-service-v1/completed/speaker-guide-design.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}
fn score(width: f64) -> Scores {
    Scores {
        rms_width_error_degrees: Some(width),
        on_axis_ripple_db: Some(0.),
        worst_sensitivity_loss_db: Some(0.),
        sampled_constraints_met: true,
        constraint_failures: vec![],
    }
}

#[test]
fn original_archive_identity_survives_and_only_radii_change_in_endpoint_trials() {
    let archive = original();
    archive.validate().unwrap();
    assert!(archive.plan.radius_tolerance.is_none());
    assert_eq!(
        archive.plan.fingerprint().unwrap(),
        archive.report.plan_sha256
    );
    assert!(
        !serde_json::to_string(&archive)
            .unwrap()
            .contains("radius_tolerance")
    );
    let plan = prepare(&archive.plan, 0.0005).unwrap();
    assert_eq!(plan.baseline, archive.plan.baseline);
    assert_eq!(plan.target, archive.plan.target);
    assert_eq!(plan.drive, archive.plan.drive);
    let doc = plan.document().unwrap();
    assert_eq!(
        &doc.studies[..plan.baseline.studies.len()],
        plan.baseline.studies.as_slice()
    );
    let source = plan
        .baseline
        .studies
        .iter()
        .find(|s| s.study.id == plan.study_id)
        .unwrap();
    for (i, r) in plan.mouth_radii_m.iter().enumerate() {
        let mut expected = source.clone();
        expected.study.id = plan.case_study_id(i).unwrap();
        let Some(StudyInputs::ResolvedGuide { study }) = &mut expected.inputs else {
            panic!("source missing")
        };
        study.guide.phase_plug.as_mut().unwrap().mouth_radius_m = *r;
        assert_eq!(doc.studies[plan.baseline.studies.len() + i], expected);
    }
    let recipe = RadiusTolerance {
        schema_version: 1,
        nominal_radii_m: vec![0.015625, 0.0234375],
        half_width_m: 0.0078125,
    };
    assert_eq!(
        recipe.radii().unwrap(),
        vec![0.015625, 0.0078125, 0.0234375, 0.03125]
    );
}

#[test]
fn sampled_minimax_can_reverse_nominal_order_and_failed_endpoints_remove_eligibility() {
    let plan = prepare(&original().plan, 0.0001).unwrap();
    assert_eq!(plan.mouth_radii_m.len(), 9);
    // Manufactured scores test the decision rule only; no fake worker fields.
    let mut scores = [1., 10., 2., 3., 4., 5., 20., 21., 22.].map(score);
    let report = assess(&plan, &scores).unwrap().unwrap();
    assert_eq!(report.groups[0].width_error_range_degrees, Some([1., 10.]));
    assert_eq!(
        report.sampled_choice().lowest_width_error_study_id,
        Some(plan.case_study_id(3).unwrap())
    );
    scores[4].sampled_constraints_met = false;
    scores[4].constraint_failures = vec!["Endpoint exceeds unchanged ripple limit".into()];
    let failed = assess(&plan, &scores).unwrap().unwrap();
    assert!(!failed.groups[1].sampled_constraints_met);
    assert_eq!(
        failed.groups[1].failing_study_ids,
        vec![plan.case_study_id(4).unwrap()]
    );
    assert_eq!(
        failed.sampled_choice().lowest_width_error_study_id,
        Some(plan.case_study_id(0).unwrap())
    );
    scores[1].rms_width_error_degrees = None;
    scores[1].sampled_constraints_met = false;
    scores[1].constraint_failures = vec!["Missing width".into()];
    let missing = assess(&plan, &scores).unwrap().unwrap();
    assert!(missing.groups[0].width_error_range_degrees.is_none());
    assert!(!missing.groups[0].sampled_constraints_met);
    assert!(assess(&plan, &scores[..8]).is_err());
}

#[test]
fn invalid_or_reinterpreted_tolerances_and_contradictory_scores_are_rejected() {
    let nominal = original().plan;
    for half in [0., -0.001, f64::NAN, f64::INFINITY, 1e-30, 0.02] {
        assert!(prepare(&nominal, half).is_err());
    }
    let plan = prepare(&nominal, 0.0001).unwrap();
    assert!(prepare(&plan, 0.0001).is_err());
    let mut changed = plan.clone();
    changed.radius_tolerance.as_mut().unwrap().half_width_m *= 2.;
    assert!(changed.document().is_err());
    let mut changed = plan.clone();
    changed.mouth_radii_m.swap(1, 2);
    assert!(changed.document().is_err());
    let mut changed = plan.clone();
    changed
        .radius_tolerance
        .as_mut()
        .unwrap()
        .nominal_radii_m
        .push(0.013);
    assert!(changed.document().is_err());
    let mut scores = vec![score(1.); 9];
    scores[0].rms_width_error_degrees = None;
    assert!(assess(&plan, &scores).is_err());
    scores[0] = score(f64::NAN);
    assert!(assess(&plan, &scores).is_err());
}
