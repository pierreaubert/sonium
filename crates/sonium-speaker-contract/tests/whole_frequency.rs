//! Frozen whole-speaker frequency plans preserve source intent and exact baseline bytes.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    whole_frequency::Plan,
};
fn baseline() -> ProjectDocument {
    ProjectDocument::decode(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/spatial-vector-qa-v1/package/sonium-project.json")).unwrap()).unwrap()
}
#[test]
fn exact_baseline_and_nested_cases_change_only_the_selected_frequency_control() {
    let baseline = baseline();
    let original = baseline.clone();
    let plan = Plan::prepare(baseline, "studio-whole-speaker".into()).unwrap();
    assert_eq!(
        plan.grids().unwrap(),
        [
            vec![100., 250.],
            vec![100., 175., 250.],
            vec![100., 137.5, 175., 212.5, 250.]
        ]
    );
    assert_eq!(plan.case_document(0).unwrap(), original);
    for i in 1..3 {
        let document = plan.case_document(i).unwrap();
        assert_eq!(document.imports, original.imports);
        assert_eq!(document.product, original.product);
        let Some(StudyInputs::StudioWholeSpeaker { request: a }) = &original.studies[0].inputs
        else {
            panic!()
        };
        let Some(StudyInputs::StudioWholeSpeaker { request: b }) = &document.studies[0].inputs
        else {
            panic!()
        };
        assert_eq!(a.assets, b.assets);
        let mut controls = b.controls().unwrap();
        controls.frequencies_hz = a.controls().unwrap().frequencies_hz;
        assert_eq!(controls, a.controls().unwrap());
    }
    let replay: Plan = serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
    assert_eq!(replay.fingerprint().unwrap(), plan.fingerprint().unwrap());
    assert!(plan.case_document(3).is_err());
    let mut changed = plan.clone();
    changed.relative_criterion = 0.02;
    assert_ne!(changed.fingerprint().unwrap(), plan.fingerprint().unwrap());
}
#[test]
fn disabled_sources_invalid_criteria_and_non_whole_inputs_are_refused() {
    let mut source = baseline();
    source.studies[0].study.enabled = false;
    assert!(Plan::prepare(source, "studio-whole-speaker".into()).is_err());
    let plan = Plan::prepare(baseline(), "studio-whole-speaker".into()).unwrap();
    for value in [0., -1., f64::NAN, f64::INFINITY, 1.01] {
        let mut changed = plan.clone();
        changed.relative_criterion = value;
        assert!(changed.fingerprint().is_err());
    }
    assert!(Plan::prepare(baseline(), "missing".into()).is_err());
}

#[test]
fn derived_json_serialization_can_vary_but_scientific_values_and_originals_cannot() {
    let plan = Plan::prepare(baseline(), "studio-whole-speaker".into()).unwrap();
    let mut document = plan.case_document(1).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut document.studies[0].inputs else {
        panic!()
    };
    let value: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
    // Reverse top-level keys explicitly, including in builds without preserve_order.
    let parts = value
        .as_object()
        .unwrap()
        .iter()
        .rev()
        .map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), v))
        .collect::<Vec<_>>();
    request.source_json = format!("{{\n{}\n}}", parts.join(",\n"));
    plan.validate_case(&document, 1).unwrap();
    let mut changed = document.clone();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut changed.studies[0].inputs else {
        panic!()
    };
    let mut value: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
    value["whole_speaker"]["voltage_rms_v"] = 2.into();
    request.source_json = value.to_string();
    assert!(plan.validate_case(&changed, 1).is_err());
    let mut changed = document.clone();
    changed.name.push_str(" altered");
    assert!(plan.validate_case(&changed, 1).is_err());
    let mut changed = plan.case_document(0).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut changed.studies[0].inputs else {
        panic!()
    };
    request.source_json.push(' ');
    assert!(plan.validate_case(&changed, 0).is_err());
}
