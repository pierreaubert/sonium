//! Frozen degree and force policies survive design and refinement ancestry.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    spatial_source::Policy,
    whole_design::{Axis, Parameter, Plan as Design, ResponseModel},
    whole_frequency::Plan as Frequency,
    whole_mesh::{Plan as Mesh, StructuralAxis},
};
use std::path::Path;

fn source(policy: Policy) -> (ProjectDocument, String) {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../reference/speaker/validation/canonical-quadratic-source-qa-v1/projects/{}.json",
        policy.argument()
    ));
    let document = ProjectDocument::decode(&std::fs::read_to_string(file).unwrap()).unwrap();
    let id = document
        .studies
        .iter()
        .find(|s| matches!(s.inputs, Some(StudyInputs::StudioWholeSpeaker { .. })))
        .unwrap()
        .study
        .id
        .clone();
    (document, id)
}
fn policy(document: &ProjectDocument, study: &str) -> Policy {
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document
        .studies
        .iter()
        .find(|s| s.study.id == study)
        .unwrap()
        .inputs
    else {
        panic!("source missing")
    };
    request.settings().unwrap().spatial_source
}
fn design(document: ProjectDocument, study: String) -> Design {
    Design::prepare_for_model(
        document,
        study,
        vec![Axis {
            parameter: Parameter::CavityDepth,
            lower_m: 0.11,
            upper_m: 0.12,
            samples: 2,
        }],
        vec![50.; 3],
        ResponseModel::SpatialSource,
    )
    .unwrap()
}
#[test]
fn both_consistent_degrees_keep_original_imports_and_only_declared_controls_change() {
    for selected in [Policy::ConsistentP1, Policy::ConsistentP2] {
        let (original, study) = source(selected);
        let design = design(original.clone(), study.clone());
        assert_eq!(design.case_document(0).unwrap(), original);
        let trial = design.case_document(1).unwrap();
        let frequency = Frequency::from_design(&design, &trial, 1).unwrap();
        assert_eq!(frequency.baseline, trial);
        assert_eq!(
            frequency.design_origin.as_ref().unwrap().response_model,
            ResponseModel::SpatialSource
        );
        for i in 0..3 {
            let case = frequency.case_document(i).unwrap();
            frequency.validate_case(&case, i).unwrap();
            assert_eq!(policy(&case, &study), selected);
            assert_eq!(case.imports, original.imports);
        }
        let finest = frequency.case_document(2).unwrap();
        let fluid = Mesh::from_frequency(&frequency, &finest, [4, 6, 8]).unwrap();
        let mut relabelled = fluid.clone();
        relabelled
            .origin
            .as_mut()
            .unwrap()
            .design_origin
            .as_mut()
            .unwrap()
            .response_model = ResponseModel::SpatialP1;
        assert!(relabelled.fingerprint().is_err());
        let final_fluid = fluid.case_document(2).unwrap();
        for axis in [StructuralAxis::Radial, StructuralAxis::Axial] {
            let levels = if axis == StructuralAxis::Radial {
                [6, 12, 18]
            } else {
                [2, 4, 6]
            };
            let structural = Mesh::from_structural(&fluid, &final_fluid, axis, levels).unwrap();
            for i in 0..3 {
                let case = structural.case_document(i).unwrap();
                structural.validate_case(&case, i).unwrap();
                assert_eq!(policy(&case, &study), selected);
                assert_eq!(case.imports, original.imports);
            }
            assert_eq!(
                structural.mesh_origin.as_ref().unwrap().mesh_plan_sha256,
                fluid.fingerprint().unwrap()
            );
        }
    }
}
#[test]
fn legacy_label_and_consistent_label_cannot_reinterpret_each_others_source() {
    for selected in [Policy::ConsistentP1, Policy::ConsistentP2] {
        let (document, study) = source(selected);
        assert!(Frequency::prepare_for_model(document, study, ResponseModel::SpatialP1).is_err());
    }
    let (document, study) = source(Policy::LegacyP1);
    assert!(Frequency::prepare_for_model(document, study, ResponseModel::SpatialSource).is_err());
}
#[test]
fn changed_source_policy_or_parent_model_cannot_replace_an_original_trial() {
    let (document, study) = source(Policy::ConsistentP2);
    let plan = design(document, study.clone());
    let original = plan.case_document(1).unwrap();
    let mut changed = original.clone();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut changed
        .studies
        .iter_mut()
        .find(|s| s.study.id == study)
        .unwrap()
        .inputs
    else {
        panic!("request missing")
    };
    let mut controls = request.controls().unwrap();
    controls.spatial_source = Policy::ConsistentP1;
    let import = &changed
        .imports
        .iter()
        .find(|i| i.format == "speaker-studio-config-v1")
        .unwrap()
        .original_json;
    **request = request.with_controls(&controls, import).unwrap();
    assert!(plan.validate_case(&changed, 1).is_err());
    assert!(Frequency::from_design(&plan, &changed, 1).is_err());
    let followup = Frequency::from_design(&plan, &original, 1).unwrap();
    let mut relabelled = followup;
    relabelled.design_origin.as_mut().unwrap().response_model = ResponseModel::SpatialP1;
    assert!(relabelled.fingerprint().is_err());
}
#[test]
fn legacy_plans_keep_exact_serialization_and_consistent_degrees_have_distinct_identities() {
    let (document, study) = source(Policy::LegacyP1);
    let legacy = Frequency::prepare_for_model(document, study, ResponseModel::SpatialP1).unwrap();
    let bytes = serde_json::to_vec(&legacy).unwrap();
    let decoded: Frequency = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&decoded).unwrap());
    assert_eq!(
        legacy.fingerprint().unwrap(),
        decoded.fingerprint().unwrap()
    );
    let (p1, id) = source(Policy::ConsistentP1);
    let a = design(p1, id);
    let (p2, id) = source(Policy::ConsistentP2);
    let b = design(p2, id);
    assert_ne!(a.fingerprint().unwrap(), b.fingerprint().unwrap());
}
