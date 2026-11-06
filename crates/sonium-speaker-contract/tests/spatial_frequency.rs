//! Explicit spatial frequency intent, preserved source cases and missing-original refusal.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    whole_design::ResponseModel,
    whole_frequency::{self, Plan},
};
fn folder() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/whole-geometry-qa-v1/frequency-cohort")
}
#[test]
fn selected_model_changes_plan_identity_but_only_frequency_changes_each_source_case() {
    let folder = folder();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("cohort.json")).unwrap()).unwrap();
    let scalar: Plan = serde_json::from_value(metadata["record"]["plan"].clone()).unwrap();
    assert_eq!(scalar.response_model, ResponseModel::ScalarCondensed);
    assert!(
        !serde_json::to_value(&scalar)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("response_model")
    );
    let spatial = Plan::prepare_for_model(
        scalar.baseline.clone(),
        scalar.study_id.clone(),
        ResponseModel::SpatialP1,
    )
    .unwrap();
    assert_ne!(
        scalar.fingerprint().unwrap(),
        spatial.fingerprint().unwrap()
    );
    let documents = std::array::from_fn(|i| {
        ProjectDocument::decode(
            &std::fs::read_to_string(folder.join(format!("case-{i}/sonium-project.json"))).unwrap(),
        )
        .unwrap()
    });
    let runs = std::array::from_fn(|i| {
        serde_json::from_slice(
            &std::fs::read(folder.join(format!("case-{i}/sonium-result.json"))).unwrap(),
        )
        .unwrap()
    });
    for (i, document) in documents.iter().enumerate() {
        assert_eq!(
            scalar.case_document(i).unwrap(),
            spatial.case_document(i).unwrap()
        );
        spatial.validate_case(document, i).unwrap();
    }
    assert!(whole_frequency::assess(&scalar, &documents, &runs).is_ok());
    assert!(
        whole_frequency::assess(&spatial, &documents, &runs)
            .unwrap_err()
            .contains("schema-3")
    );
}
#[test]
fn spatial_frequency_preflight_requires_explicit_source_intent() {
    let mut document = ProjectDocument::decode(
        &std::fs::read_to_string(folder().join("case-0/sonium-project.json")).unwrap(),
    )
    .unwrap();
    let mut request = match document.studies[0].inputs.as_ref().unwrap() {
        StudyInputs::StudioWholeSpeaker { request } => (**request).clone(),
        _ => panic!(),
    };
    let mut controls = request.controls().unwrap();
    controls.spatial_reference = false;
    request = document
        .imports
        .iter()
        .find_map(|i| request.with_controls(&controls, &i.original_json).ok())
        .unwrap();
    document.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(request),
    });
    let study = document.studies[0].study.id.clone();
    assert!(Plan::prepare(document.clone(), study.clone()).is_ok());
    assert!(
        Plan::prepare_for_model(document, study, ResponseModel::SpatialP1)
            .unwrap_err()
            .contains("explicitly enabled")
    );
}

#[test]
fn design_follow_up_binds_the_original_trial_without_adopting_or_changing_its_model() {
    use sha2::{Digest, Sha256};
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/spatial-design-qa-v1/cohort");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("cohort.json")).unwrap()).unwrap();
    let design: sonium_speaker_contract::whole_design::Plan =
        serde_json::from_value(metadata["record"]["plan"].clone()).unwrap();
    let original = ProjectDocument::decode(
        &std::fs::read_to_string(folder.join("case-1/sonium-project.json")).unwrap(),
    )
    .unwrap();
    let plan = Plan::from_design(&design, &original, 1).unwrap();
    assert_eq!(plan.baseline, original);
    assert_eq!(plan.case_document(0).unwrap(), original);
    assert_eq!(plan.response_model, ResponseModel::SpatialP1);
    assert_ne!(plan.baseline, design.baseline);
    let origin = plan.design_origin.as_ref().unwrap();
    assert_eq!(origin.case_index, 1);
    assert_eq!(origin.design_plan_sha256, design.fingerprint().unwrap());
    assert_eq!(
        origin.source_document_sha256,
        format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&original).unwrap())
        )
    );
    let mut changed = plan.clone();
    changed.response_model = ResponseModel::ScalarCondensed;
    assert!(changed.fingerprint().is_err());
    let mut changed = plan.clone();
    changed.baseline.name.push_str(" changed");
    assert!(changed.fingerprint().is_err());
    assert!(Plan::from_design(&design, &design.baseline, 1).is_err());
    assert!(Plan::from_design(&design, &original, 9).is_err());
}
