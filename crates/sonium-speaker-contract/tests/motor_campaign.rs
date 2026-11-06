//! Exact motor campaign inputs, physical isolation and explicit capacity refusal.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    motor_campaign::MotorCampaignPlan,
    motor_cohort::Plan,
};

fn fixture() -> MotorCampaignPlan {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-worker-v1");
    let baseline =
        ProjectDocument::decode(&std::fs::read_to_string(root.join("0.input.json")).unwrap())
            .unwrap();
    let cohort: Plan =
        serde_json::from_slice(&std::fs::read(root.join("plan.json")).unwrap()).unwrap();
    MotorCampaignPlan::prepare(
        baseline,
        "motor-bh".into(),
        cohort.variations,
        cohort.criteria,
    )
    .unwrap()
}

#[test]
fn exact_cases_preserve_every_unvaried_input_and_all_declared_limits() {
    let plan = fixture();
    let work = plan.work().unwrap();
    assert_eq!(work.len(), 5);
    for (i, estimate) in work.iter().enumerate() {
        let actual = plan.case_document(i).unwrap();
        let mut expected = plan.baseline.clone();
        let target = if i == 0 {
            &plan.cohort.adopted
        } else {
            &plan.cohort.variations[i - 1].study
        };
        expected
            .studies
            .iter_mut()
            .find(|s| s.study.id == plan.study_id)
            .unwrap()
            .inputs = Some(StudyInputs::MotorField {
            study: target.clone(),
        });
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
        assert_eq!(*estimate, target.estimate(&plan.cohort.motor).unwrap());
        assert_eq!(
            target.resolution.maximum_nodes,
            plan.cohort.adopted.resolution.maximum_nodes
        );
        assert_eq!(
            target.resolution.maximum_quadrature_states,
            plan.cohort.adopted.resolution.maximum_quadrature_states
        );
    }
    assert!(plan.case_document(5).is_err());
    assert!(plan.case_document(usize::MAX).is_err());
}

#[test]
fn source_confounds_capacity_and_unsupported_versions_refuse_before_admission() {
    let base = fixture();
    for case in [
        "source", "adopted", "confound", "capacity", "disabled", "version",
    ] {
        let mut p = base.clone();
        match case {
            "source" => p.cohort.motor.geometry.windings[0].turns += 1,
            "adopted" => p.cohort.adopted.bias_current_a[0] = 1.,
            "confound" => p.cohort.variations[0].study.bias_current_a[0] = 1.,
            "capacity" => {
                p.cohort.variations[0]
                    .study
                    .resolution
                    .subdivisions_per_strip = 100000
            }
            "disabled" => {
                p.baseline
                    .studies
                    .iter_mut()
                    .find(|s| s.study.id == p.study_id)
                    .unwrap()
                    .study
                    .enabled = false
            }
            _ => p.schema_version = 2,
        }
        assert!(p.validate().is_err(), "{case}");
        assert!(p.fingerprint().is_err(), "{case}");
    }
    let encoded = serde_json::to_vec(&base).unwrap();
    let decoded: MotorCampaignPlan = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(base.fingerprint().unwrap(), decoded.fingerprint().unwrap());
    let mut injected = serde_json::to_value(base).unwrap();
    injected["accepted"] = true.into();
    assert!(serde_json::from_value::<MotorCampaignPlan>(injected).is_err());
}

#[test]
fn every_frozen_criterion_and_unrelated_baseline_input_affects_the_plan_identity() {
    let base = fixture();
    let digest = base.fingerprint().unwrap();
    let mut changed = base.clone();
    changed.cohort.criteria.absolute[3] += 1e-12;
    assert_ne!(changed.fingerprint().unwrap(), digest);
    let mut changed = base.clone();
    changed.baseline.name.push_str(" different");
    assert_ne!(changed.fingerprint().unwrap(), digest);
    let mut changed = base;
    changed.cohort.variations.swap(0, 1);
    assert_ne!(changed.fingerprint().unwrap(), digest);
}
