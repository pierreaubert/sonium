//! Genuine sampled-feasibility reversal, controlled follow-ups and immutable evidence checks.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::StudyInputs,
    guide_design_archive::DesignArchive,
    guide_design_frequency::{assess_originals, refine},
};

fn archive(relative: &str) -> DesignArchive {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation")
        .join(relative);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn coarse() -> DesignArchive {
    archive("guide-design-campaign-service-v1/completed/speaker-guide-design.json")
}
fn fine() -> DesignArchive {
    archive("native-guide-design-workspace-v1/speaker-guide-design.json")
}

#[test]
fn genuine_denser_sweeps_remove_the_coarse_sampled_shortlist() {
    let coarse = coarse();
    let fine = fine();
    let report = assess_originals(&coarse, &fine).unwrap();
    assert_eq!(report.source.coarse_order, [2]);
    assert!(report.source.fine_order.is_empty());
    assert!(report.source.feasibility_changed && report.source.order_changed);
    assert_eq!(report.repeated_points, [2, 2, 2]);
    assert_eq!(report.unchanged_repeated_points, report.repeated_points);
    assert!(report.voltage.is_none());
    assert!(report.scope.contains("No accepted design"));
    let encoded = serde_json::to_vec(&report).unwrap();
    assert_eq!(
        serde_json::from_slice::<sonium_speaker_contract::guide_design_frequency::Comparison>(
            &encoded
        )
        .unwrap(),
        report
    );
}

#[test]
fn midpoint_follow_up_preserves_all_nonfrequency_frozen_inputs_and_old_bits() {
    let archive = coarse();
    let before = serde_json::to_value(&archive.plan).unwrap();
    let new = refine(&archive.plan).unwrap();
    let mut restored = new.clone();
    let spec = restored
        .baseline
        .studies
        .iter_mut()
        .find(|s| s.study.id == new.study_id)
        .unwrap();
    let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
        panic!("guide");
    };
    assert_eq!(study.frequencies_hz, [20000., 21000., 22000.]);
    study.frequencies_hz = vec![20000., 22000.];
    assert_eq!(serde_json::to_value(restored).unwrap(), before);
    assert_eq!(serde_json::to_value(&archive.plan).unwrap(), before);
    assert_ne!(
        new.fingerprint().unwrap(),
        archive.plan.fingerprint().unwrap()
    );
}

#[test]
fn changed_targets_radii_original_scores_and_non_nested_direction_are_refused() {
    let a = coarse();
    let b = fine();
    assert!(assess_originals(&b, &a).is_err());
    assert!(assess_originals(&a, &a).is_err());
    let mut changed = b.clone();
    changed.plan.target.full_width_degrees += 1.;
    assert!(assess_originals(&a, &changed).is_err());
    let mut changed = b.clone();
    changed.plan.mouth_radii_m[1] += 0.0001;
    assert!(assess_originals(&a, &changed).is_err());
    let mut changed = b;
    changed.report.cases[2].sampled_constraints_met = true;
    assert!(assess_originals(&a, &changed).is_err());
}

fn grouped_plan() -> sonium_speaker_contract::guide_design::DesignPlan {
    archive("design-tolerance-runtime-v1/source/exports/speaker-guide-design.json").plan
}
fn sample(width: f64) -> sonium_speaker_contract::guide_design::Scores {
    sonium_speaker_contract::guide_design::Scores {
        rms_width_error_degrees: Some(width),
        on_axis_ripple_db: Some(0.),
        worst_sensitivity_loss_db: Some(0.),
        sampled_constraints_met: true,
        constraint_failures: vec![],
    }
}
#[test]
fn grouped_frequency_order_uses_worst_endpoint_and_all_constraints_not_nominal_rank() {
    use sonium_speaker_contract::guide_design_frequency::group_changes;
    let plan = grouped_plan();
    let fine = refine(&plan).unwrap();
    let coarse = [2., 3., 1., 4., 1.5].map(sample);
    let mut scores = coarse.clone();
    scores[3] = sample(0.5);
    scores[4].sampled_constraints_met = false;
    scores[4].constraint_failures = vec!["inserted-frequency off-axis limit".into()];
    let change = group_changes(&plan, &fine, &coarse, &scores)
        .unwrap()
        .unwrap();
    assert_eq!(
        change.coarse_order,
        [
            plan.case_study_id(2).unwrap(),
            plan.case_study_id(0).unwrap(),
            plan.case_study_id(1).unwrap()
        ]
    );
    assert_eq!(
        change.fine_order,
        [
            plan.case_study_id(0).unwrap(),
            plan.case_study_id(1).unwrap()
        ]
    );
    assert_eq!(change.cases[2].coarse_rank, Some(1));
    assert_eq!(change.cases[2].fine_rank, None);
    assert!(change.cases[2].fine.samples[0].sampled_constraints_met);
    assert_eq!(
        change.cases[2].fine.failing_study_ids,
        [plan.case_study_id(4).unwrap()]
    );
    assert_eq!(
        change.cases[0].fine.width_error_range_degrees,
        Some([1., 3.])
    );
    assert!(change.feasibility_changed && change.order_changed);
}
#[test]
fn grouped_frequency_comparison_refuses_incomplete_or_contradictory_scenarios() {
    use sonium_speaker_contract::guide_design_frequency::group_changes;
    let plan = grouped_plan();
    let fine = refine(&plan).unwrap();
    let scores = vec![sample(1.); plan.mouth_radii_m.len()];
    assert!(group_changes(&plan, &fine, &scores, &scores[..4]).is_err());
    let mut bad = scores.clone();
    bad[0].rms_width_error_degrees = None;
    assert!(group_changes(&plan, &fine, &scores, &bad).is_err());
    bad = scores.clone();
    bad[0].constraint_failures.push("failed constraint".into());
    assert!(group_changes(&plan, &fine, &scores, &bad).is_err());
    bad = scores.clone();
    bad[0].rms_width_error_degrees = Some(f64::NAN);
    assert!(group_changes(&plan, &fine, &scores, &bad).is_err());
    let mut changed = fine;
    changed.radius_tolerance.as_mut().unwrap().half_width_m *= 2.;
    assert!(group_changes(&plan, &changed, &scores, &scores).is_err());
}
#[test]
fn legacy_comparison_migration_checks_every_old_field_and_cannot_omit_v2_groups() {
    use sonium_speaker_contract::guide_design_frequency::{ToleranceChange, group_changes};
    let legacy = assess_originals(&coarse(), &fine()).unwrap();
    assert_eq!(legacy.schema_version, 1);
    assert!(legacy.tolerance.is_none());
    assert!(
        !serde_json::to_string(&legacy)
            .unwrap()
            .contains("\"tolerance\"")
    );
    let plan = grouped_plan();
    let refined = refine(&plan).unwrap();
    let scores = vec![sample(1.); plan.mouth_radii_m.len()];
    let mut reconstructed = legacy.clone();
    reconstructed.schema_version = 2;
    reconstructed.tolerance = Some(ToleranceChange {
        source: group_changes(&plan, &refined, &scores, &scores)
            .unwrap()
            .unwrap(),
        voltage: None,
    });
    legacy.verify_reconstruction(&reconstructed).unwrap();
    let mut changed = legacy.clone();
    changed.unchanged_repeated_points[0] += 1;
    assert!(changed.verify_reconstruction(&reconstructed).is_err());
    changed = reconstructed.clone();
    changed.tolerance = None;
    assert!(changed.verify_reconstruction(&reconstructed).is_err());
    changed = reconstructed.clone();
    changed.tolerance.as_mut().unwrap().source.cases[0].fine_rank = Some(99);
    assert!(changed.verify_reconstruction(&reconstructed).is_err());
}
