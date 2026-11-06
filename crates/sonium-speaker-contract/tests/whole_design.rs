//! Controlled physical axes, exact source preservation and bounded preflight refusal.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    whole_design::{Axis, Parameter, Plan},
};
fn baseline() -> ProjectDocument {
    ProjectDocument::decode(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/whole-geometry-qa-v1/geometry-package/sonium-project.json")).unwrap()).unwrap()
}
fn axes() -> Vec<Axis> {
    vec![
        Axis {
            parameter: Parameter::CavityDepth,
            lower_m: 0.1,
            upper_m: 0.11,
            samples: 2,
        },
        Axis {
            parameter: Parameter::PortOuterRadius,
            lower_m: 0.06,
            upper_m: 0.061,
            samples: 2,
        },
    ]
}
#[test]
fn cartesian_trials_reuse_the_exact_baseline_corner_and_change_only_geometry() {
    let source = baseline();
    let plan = Plan::prepare(
        source.clone(),
        "studio-whole-speaker".into(),
        axes(),
        vec![28., 66., 62.],
    )
    .unwrap();
    assert_eq!(plan.geometries().unwrap().len(), 4);
    assert_eq!(plan.case_document(0).unwrap(), source);
    let Some(StudyInputs::StudioWholeSpeaker { request: original }) = &source.studies[0].inputs
    else {
        panic!()
    };
    for i in 0..4 {
        let mut case = plan.case_document(i).unwrap();
        plan.validate_case(&case, i).unwrap();
        let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut case.studies[0].inputs else {
            panic!()
        };
        assert_eq!(request.assets, original.assets);
        assert_eq!(request.config_source_path, original.config_source_path);
        let mut a: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
        let mut b: serde_json::Value = serde_json::from_str(&original.source_json).unwrap();
        a["whole_speaker"]
            .as_object_mut()
            .unwrap()
            .remove("resolved_geometry");
        b["whole_speaker"]
            .as_object_mut()
            .unwrap()
            .remove("resolved_geometry");
        assert_eq!(a, b);
        request.source_json = original.source_json.clone();
        assert_eq!(case, source);
    }
    let roundtrip: Plan = serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
    assert_eq!(
        roundtrip.fingerprint().unwrap(),
        plan.fingerprint().unwrap()
    );
    let mut changed = plan.clone();
    changed.target_db[0] += 1.;
    assert_ne!(changed.fingerprint().unwrap(), plan.fingerprint().unwrap());
    assert!(plan.case_document(4).is_err());
}
#[test]
fn invalid_combinations_duplicate_axes_nonfinite_targets_and_excess_budget_are_refused() {
    let source = baseline();
    let target = vec![28., 66., 62.];
    let mut a = axes();
    a[1].parameter = a[0].parameter;
    assert!(
        Plan::prepare(
            source.clone(),
            "studio-whole-speaker".into(),
            a,
            target.clone()
        )
        .is_err()
    );
    let mut a = axes();
    a[1].upper_m = 0.09;
    assert!(
        Plan::prepare(
            source.clone(),
            "studio-whole-speaker".into(),
            a,
            target.clone()
        )
        .is_err()
    );
    let mut a = axes();
    a[0].lower_m = 0.09;
    a[0].upper_m = 0.12;
    a[0].samples = 3;
    a[1].samples = 3;
    assert!(
        Plan::prepare(
            source.clone(),
            "studio-whole-speaker".into(),
            a,
            target.clone()
        )
        .is_err()
    );
    for target in [
        vec![],
        vec![0.],
        vec![f64::NAN, 66., 62.],
        vec![28., f64::INFINITY, 62.],
    ] {
        assert!(
            Plan::prepare(
                source.clone(),
                "studio-whole-speaker".into(),
                axes(),
                target
            )
            .is_err()
        );
    }
    let mut a = axes();
    a[0].lower_m = 1.;
    a[0].upper_m = f64::from_bits(1_f64.to_bits() + 1);
    a[0].samples = 3;
    assert!(a[0].values().is_err());
    let mut source = source;
    source.studies[0].study.enabled = false;
    assert!(Plan::prepare(source, "studio-whole-speaker".into(), axes(), target).is_err());
}
#[test]
fn derived_source_ordering_is_permitted_without_allowing_changed_values_or_baseline_bytes() {
    let plan = Plan::prepare(
        baseline(),
        "studio-whole-speaker".into(),
        axes(),
        vec![28., 66., 62.],
    )
    .unwrap();
    let mut case = plan.case_document(1).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut case.studies[0].inputs else {
        panic!()
    };
    request.source_json = serde_json::from_str::<serde_json::Value>(&request.source_json)
        .unwrap()
        .to_string();
    plan.validate_case(&case, 1).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut case.studies[0].inputs else {
        panic!()
    };
    let mut value: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
    value["whole_speaker"]["voltage_rms_v"] = 2.into();
    request.source_json = value.to_string();
    assert!(plan.validate_case(&case, 1).is_err());
    let mut case = plan.case_document(0).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut case.studies[0].inputs else {
        panic!()
    };
    request.source_json.push(' ');
    assert!(plan.validate_case(&case, 0).is_err());
}

#[test]
fn every_supported_axis_changes_its_named_physical_coordinate_and_nine_case_grids_are_valid() {
    let source = baseline();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &source.studies[0].inputs else {
        panic!()
    };
    let original = request.controls().unwrap().resolved_geometry;
    let raw = serde_json::to_value(&original).unwrap();
    for (parameter, key) in [
        (Parameter::CavityDepth, "cavity_depth_m"),
        (Parameter::EnclosureRadius, "enclosure_radius_m"),
        (Parameter::BaffleRadius, "baffle_radius_m"),
        (Parameter::BaffleHalfThickness, "baffle_half_thickness_m"),
        (Parameter::BottomThickness, "enclosure_bottom_thickness_m"),
        (Parameter::PortInnerRadius, "port_inner_radius_m"),
        (Parameter::PortOuterRadius, "port_outer_radius_m"),
        (Parameter::PortEndCorrection, "port_end_correction_m"),
    ] {
        let lower = raw[key].as_f64().unwrap();
        let upper = lower + 0.0001;
        let p = Plan::prepare(
            source.clone(),
            "studio-whole-speaker".into(),
            vec![Axis {
                parameter,
                lower_m: lower,
                upper_m: upper,
                samples: 2,
            }],
            vec![28., 66., 62.],
        )
        .unwrap();
        let cases = p.geometries().unwrap();
        assert_eq!(cases.len(), 2);
        let mut expected = raw.clone();
        expected[key] = upper.into();
        assert_eq!(serde_json::to_value(&cases[1]).unwrap(), expected);
    }
    let p = Plan::prepare(
        source,
        "studio-whole-speaker".into(),
        vec![
            Axis {
                parameter: Parameter::CavityDepth,
                lower_m: 0.09,
                upper_m: 0.11,
                samples: 3,
            },
            Axis {
                parameter: Parameter::PortOuterRadius,
                lower_m: 0.059,
                upper_m: 0.061,
                samples: 3,
            },
        ],
        vec![28., 66., 62.],
    )
    .unwrap();
    assert_eq!(p.geometries().unwrap().len(), 9);
}
