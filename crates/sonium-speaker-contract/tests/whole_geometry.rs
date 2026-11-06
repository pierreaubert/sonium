//! Physical inputs remain frozen through edits, frequency plans and portable settings.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    whole_frequency::Plan,
    whole_geometry::Geometry,
};
fn baseline() -> ProjectDocument {
    ProjectDocument::decode(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/spatial-vector-qa-v1/package/sonium-project.json")).unwrap()).unwrap()
}
#[test]
fn invalid_geometry_is_refused_before_execution_or_nonfinite_json_can_become_null() {
    let original = Geometry::default();
    original.validate().unwrap();
    for value in [0., -1., f64::NAN, f64::INFINITY, 0.16] {
        let mut geometry = original.clone();
        geometry.cavity_depth_m = value;
        assert!(geometry.validate().is_err());
    }
    for value in [0.0525, 0.06, 0.09] {
        let mut geometry = original.clone();
        geometry.port_inner_radius_m = value;
        assert!(geometry.validate().is_err());
    }
    let mut geometry = original.clone();
    geometry.port_end_correction_m = 0.;
    geometry.validate().unwrap();
    let mut raw = serde_json::to_value(&geometry).unwrap();
    raw["unknown"] = true.into();
    assert!(serde_json::from_value::<Geometry>(raw).is_err());
    let document = baseline();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!()
    };
    let mut controls = request.controls().unwrap();
    controls.resolved_geometry.cavity_depth_m = f64::NAN;
    assert!(
        request
            .with_controls(&controls, &document.imports[0].original_json)
            .is_err()
    );
}
#[test]
fn geometry_edits_preserve_all_other_inputs_and_frequency_cases_keep_the_geometry() {
    let mut document = baseline();
    let original = document.clone();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!()
    };
    assert!(request.settings().unwrap().resolved_geometry.is_none());
    let mut controls = request.controls().unwrap();
    controls.resolved_geometry.cavity_depth_m = 0.11;
    let edited = request
        .with_controls(&controls, &document.imports[0].original_json)
        .unwrap();
    assert_eq!(edited.assets, request.assets);
    assert_eq!(
        edited.settings().unwrap().resolved_geometry,
        Some(controls.resolved_geometry.clone())
    );
    document.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited),
    });
    assert_eq!(document.imports, original.imports);
    assert_eq!(document.product, original.product);
    let plan = Plan::prepare(document, "studio-whole-speaker".into()).unwrap();
    for i in 0..3 {
        let case = plan.case_document(i).unwrap();
        let Some(StudyInputs::StudioWholeSpeaker { request }) = &case.studies[0].inputs else {
            panic!()
        };
        assert_eq!(
            request.settings().unwrap().resolved_geometry,
            Some(controls.resolved_geometry.clone())
        );
        plan.validate_case(&case, i).unwrap();
    }
}

#[test]
fn reported_geometry_must_match_implicit_defaults_as_well_as_explicit_requests() {
    use sha2::{Digest, Sha256};
    use sonium_speaker_contract::studio_whole::Run;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/studio-whole-qa-v1");
    let document =
        ProjectDocument::decode(&std::fs::read_to_string(root.join("project.json")).unwrap())
            .unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!()
    };
    let original: Run =
        serde_json::from_slice(&std::fs::read(root.join("jobs/whole-native/result.json")).unwrap())
            .unwrap();
    original.validate(request).unwrap();
    let mut report: serde_json::Value = serde_json::from_str(&original.report_json).unwrap();
    for (geometry, accepted) in [
        (Geometry::default(), true),
        (
            Geometry {
                cavity_depth_m: 0.11,
                ..Geometry::default()
            },
            false,
        ),
    ] {
        report["resolved_discretization"]["geometry"] = serde_json::to_value(geometry).unwrap();
        let mut changed = original.clone();
        let old_bytes = changed.report_json.len() as u64;
        changed.report_json = serde_json::to_string_pretty(&report).unwrap();
        let file = changed.files.last_mut().unwrap();
        assert_eq!(file.name, "whole-speaker-report.json");
        file.bytes = changed.report_json.len() as u64;
        file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
        changed.object_bytes = changed.object_bytes - old_bytes + file.bytes;
        assert_eq!(changed.validate(request).is_ok(), accepted);
    }
}
