//! Original finest-grid inputs stay frozen across independent fluid-mesh cases.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    whole_mesh::Plan,
};
fn original() -> (
    sonium_speaker_contract::whole_frequency::Plan,
    ProjectDocument,
    sonium_speaker_contract::studio_whole::Run,
) {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/spatial-local-frequency-qa-v2/cohort");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("cohort.json")).unwrap()).unwrap();
    let parent = serde_json::from_value(metadata["record"]["plan"].clone()).unwrap();
    let document = ProjectDocument::decode(
        &std::fs::read_to_string(folder.join("case-2/sonium-project.json")).unwrap(),
    )
    .unwrap();
    let run =
        serde_json::from_slice(&std::fs::read(folder.join("case-2/sonium-result.json")).unwrap())
            .unwrap();
    (parent, document, run)
}
#[test]
fn original_finest_frequency_case_retains_every_input_except_derived_fluid_resolution() {
    let (parent, document, run) = original();
    let plan = Plan::from_frequency(&parent, &document, [10, 14, 18]).unwrap();
    assert_eq!(plan.baseline, document);
    assert_eq!(plan.case_document(0).unwrap(), document);
    let origin = plan.origin.as_ref().unwrap();
    assert_eq!(origin.frequency_plan_sha256, parent.fingerprint().unwrap());
    assert_eq!(origin.design_origin.as_ref().unwrap().case_index, 1);
    assert_eq!(origin.source_document_sha256, run.canonical_document_sha256);
    let source = match &document.studies[0].inputs {
        Some(StudyInputs::StudioWholeSpeaker { request }) => request,
        _ => panic!(),
    };
    for i in 0..3 {
        let case = plan.case_document(i).unwrap();
        plan.validate_case(&case, i).unwrap();
        let request = match &case.studies[0].inputs {
            Some(StudyInputs::StudioWholeSpeaker { request }) => request,
            _ => panic!(),
        };
        assert_eq!(request.assets, source.assets);
        assert_eq!(case.imports, document.imports);
        assert_eq!(case.product, document.product);
        let mut actual: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
        let expected: serde_json::Value = serde_json::from_str(&source.source_json).unwrap();
        assert_eq!(request.settings().unwrap().pml_reference_hz, Some(100.));
        if i > 0 {
            assert_eq!(
                actual["whole_speaker"]["acoustic_cells_per_interval"],
                plan.cells_per_interval[i]
            );
            actual["whole_speaker"]
                .as_object_mut()
                .unwrap()
                .remove("acoustic_cells_per_interval");
        }
        assert_eq!(actual, expected);
    }
    let replay: Plan = serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
    assert_eq!(plan.fingerprint().unwrap(), replay.fingerprint().unwrap());
}
#[test]
fn invalid_levels_sources_and_changed_originals_are_refused_before_admission() {
    let (parent, document, _) = original();
    for levels in [
        [9, 14, 18],
        [10, 10, 18],
        [10, 18, 14],
        [10, 14, 33],
        [1, 14, 18],
    ] {
        assert!(Plan::from_frequency(&parent, &document, levels).is_err());
    }
    let plan = Plan::from_frequency(&parent, &document, [10, 14, 18]).unwrap();
    let mut changed = plan.clone();
    changed.baseline.name.push_str(" changed");
    assert!(changed.fingerprint().is_err());
    let mut changed = plan.clone();
    changed.origin.as_mut().unwrap().frequency_plan_sha256 = "bad".into();
    assert!(changed.fingerprint().is_err());
    let mut changed = plan.clone();
    changed
        .origin
        .as_mut()
        .unwrap()
        .design_origin
        .as_mut()
        .unwrap()
        .response_model = sonium_speaker_contract::whole_design::ResponseModel::ScalarCondensed;
    assert!(changed.fingerprint().is_err());
    let mut changed = plan.case_document(1).unwrap();
    changed.name.push_str(" changed");
    assert!(plan.validate_case(&changed, 1).is_err());
    let mut scalar = parent.clone();
    scalar.response_model = sonium_speaker_contract::whole_design::ResponseModel::ScalarCondensed;
    assert!(Plan::from_frequency(&scalar, &document, [10, 14, 18]).is_err());
    assert!(plan.case_document(3).is_err());
}
#[test]
fn mesh_controls_reject_invalid_values_and_an_echo_cannot_replace_actual_resolution() {
    use sha2::{Digest, Sha256};
    let (_, document, original) = original();
    let request = match &document.studies[0].inputs {
        Some(StudyInputs::StudioWholeSpeaker { request }) => request,
        _ => panic!(),
    };
    let mut controls = request.controls().unwrap();
    for invalid in [0, 1, 129, usize::MAX] {
        controls.acoustic_cells_per_interval = Some(invalid);
        assert!(
            request
                .with_controls(&controls, &document.imports[0].original_json)
                .is_err()
        );
    }
    controls.acoustic_cells_per_interval = Some(14);
    let edited = request
        .with_controls(&controls, &document.imports[0].original_json)
        .unwrap();
    let mut run = original;
    run.request_sha256 = edited.sha256().unwrap();
    let mut report: serde_json::Value = serde_json::from_str(&run.report_json).unwrap();
    report["configuration"]["acoustic_cells_per_interval"] = 14.into();
    // Keep the original actual ten-cell discretization: merely echoing the
    // requested value must not bind as a successful fourteen-cell execution.
    assert_eq!(
        report["resolved_discretization"]["physical_cells_per_interval"],
        10
    );
    let old_bytes = run.report_json.len() as u64;
    run.report_json = serde_json::to_string_pretty(&report).unwrap();
    let file = run.files.last_mut().unwrap();
    assert_eq!(file.name, "whole-speaker-report.json");
    file.bytes = run.report_json.len() as u64;
    file.sha256 = format!("{:x}", Sha256::digest(run.report_json.as_bytes()));
    run.object_bytes = run.object_bytes - old_bytes + file.bytes;
    assert!(
        run.validate(&edited)
            .unwrap_err()
            .contains("Actual acoustic interval resolution")
    );
}

#[test]
fn continuation_keeps_exact_finest_source_criterion_and_nonrecursive_ancestry() {
    let (frequency, document, _) = original();
    let mut parent = Plan::from_frequency(&frequency, &document, [10, 14, 18]).unwrap();
    parent.relative_criterion = 0.02;
    let finest = parent.case_document(2).unwrap();
    let next = Plan::from_mesh(&parent, &finest, [18, 22, 26]).unwrap();
    assert_eq!(next.case_document(0).unwrap(), finest);
    assert_eq!(next.relative_criterion, 0.02);
    assert!(next.origin.is_none());
    let origin = next.mesh_origin.as_ref().unwrap();
    assert_eq!(origin.mesh_plan_sha256, parent.fingerprint().unwrap());
    assert_eq!(origin.frequency_origin, parent.origin);
    let last = next.case_document(2).unwrap();
    let again = Plan::from_mesh(&next, &last, [26, 29, 32]).unwrap();
    assert_eq!(
        again.mesh_origin.as_ref().unwrap().frequency_origin,
        parent.origin
    );
    assert_eq!(
        again.mesh_origin.as_ref().unwrap().mesh_plan_sha256,
        next.fingerprint().unwrap()
    );
    assert_eq!(again.case_document(0).unwrap(), last);
    let replay: Plan = serde_json::from_slice(&serde_json::to_vec(&again).unwrap()).unwrap();
    assert_eq!(again.fingerprint().unwrap(), replay.fingerprint().unwrap());
    // Adding an absent continuation field must not change a legacy plan hash.
    let encoded = serde_json::to_value(&parent).unwrap();
    assert!(encoded.get("mesh_origin").is_none());
    let mut with_null = encoded;
    with_null["mesh_origin"] = serde_json::Value::Null;
    let decoded: Plan = serde_json::from_value(with_null).unwrap();
    assert_eq!(
        parent.fingerprint().unwrap(),
        decoded.fingerprint().unwrap()
    );
}

#[test]
fn continuation_refuses_changed_sources_limits_and_ambiguous_or_invalid_links() {
    let (frequency, document, _) = original();
    let parent = Plan::from_frequency(&frequency, &document, [10, 14, 18]).unwrap();
    let finest = parent.case_document(2).unwrap();
    assert!(Plan::from_mesh(&parent, &document, [18, 22, 26]).is_err());
    for levels in [[14, 22, 26], [18, 18, 26], [18, 26, 22], [18, 26, 33]] {
        assert!(Plan::from_mesh(&parent, &finest, levels).is_err());
    }
    let next = Plan::from_mesh(&parent, &finest, [18, 22, 26]).unwrap();
    let mut changed = next.clone();
    changed.origin = parent.origin.clone();
    assert!(changed.fingerprint().is_err());
    let mut changed = next.clone();
    changed.mesh_origin.as_mut().unwrap().source_document_sha256 = "0".repeat(64);
    assert!(changed.fingerprint().is_err());
    let mut changed = next.clone();
    changed.mesh_origin.as_mut().unwrap().mesh_plan_sha256 = "bad".into();
    assert!(changed.fingerprint().is_err());
    let mut changed = next;
    changed
        .mesh_origin
        .as_mut()
        .unwrap()
        .frequency_origin
        .as_mut()
        .unwrap()
        .design_origin
        .as_mut()
        .unwrap()
        .response_model = sonium_speaker_contract::whole_design::ResponseModel::ScalarCondensed;
    assert!(changed.fingerprint().is_err());
}
