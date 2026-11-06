//! Independent structural axes preserve original physics and reject echoed counts.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::Run,
    whole_mesh::{Plan, StructuralAxis},
};
fn original() -> (Plan, ProjectDocument, Run) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/spatial-mesh-continuation-qa-v1/cohort");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("cohort.json")).unwrap()).unwrap();
    (
        serde_json::from_value(metadata["record"]["plan"].clone()).unwrap(),
        ProjectDocument::decode(
            &std::fs::read_to_string(root.join("case-2/sonium-project.json")).unwrap(),
        )
        .unwrap(),
        serde_json::from_slice(&std::fs::read(root.join("case-2/sonium-result.json")).unwrap())
            .unwrap(),
    )
}
#[test]
fn independent_directions_keep_exact_source_and_every_other_control() {
    let (parent, original, _) = original();
    for (axis, levels) in [
        (StructuralAxis::Radial, [6, 12, 24]),
        (StructuralAxis::Axial, [1, 2, 4]),
    ] {
        let plan = Plan::from_structural(&parent, &original, axis, levels).unwrap();
        assert_eq!(plan.schema_version, 2);
        assert_eq!(plan.cells_per_interval, [26; 3]);
        assert_eq!(plan.levels(), levels);
        assert_eq!(plan.case_document(0).unwrap(), original);
        assert_eq!(plan.relative_criterion, parent.relative_criterion);
        let get = |d: &ProjectDocument| match &d.studies[0].inputs {
            Some(StudyInputs::StudioWholeSpeaker { request }) => {
                serde_json::from_str::<serde_json::Value>(&request.source_json).unwrap()
            }
            _ => panic!(),
        };
        for (i, level) in levels.iter().enumerate() {
            let d = plan.case_document(i).unwrap();
            plan.validate_case(&d, i).unwrap();
            assert_eq!(d.imports, original.imports);
            assert_eq!(d.product, original.product);
            let mut value = get(&d);
            let expected = get(&original);
            if i > 0 {
                assert_eq!(value["whole_speaker"][axis.field()], *level);
                value["whole_speaker"]
                    .as_object_mut()
                    .unwrap()
                    .remove(axis.field());
            }
            assert_eq!(value, expected);
        }
        let decoded: Plan = serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
        assert_eq!(decoded.fingerprint().unwrap(), plan.fingerprint().unwrap());
        let next = Plan::from_structural(
            &plan,
            &plan.case_document(2).unwrap(),
            axis,
            if axis == StructuralAxis::Radial {
                [24, 48, 96]
            } else {
                [4, 8, 16]
            },
        )
        .unwrap();
        assert_eq!(
            next.case_document(0).unwrap(),
            plan.case_document(2).unwrap()
        );
        assert_eq!(
            next.mesh_origin.as_ref().unwrap().frequency_origin,
            plan.mesh_origin.as_ref().unwrap().frequency_origin
        );
    }
}
#[test]
fn nonconforming_material_partitions_mixed_axes_and_invalid_levels_are_refused() {
    let (parent, source, _) = original();
    for (axis, levels) in [
        (StructuralAxis::Radial, [6, 13, 24]),
        (StructuralAxis::Radial, [12, 24, 48]),
        (StructuralAxis::Radial, [6, 24, 102]),
        (StructuralAxis::Axial, [1, 4, 2]),
        (StructuralAxis::Axial, [1, 2, 17]),
    ] {
        assert!(Plan::from_structural(&parent, &source, axis, levels).is_err());
    }
    let plan =
        Plan::from_structural(&parent, &source, StructuralAxis::Radial, [6, 12, 24]).unwrap();
    let mut bad = plan.clone();
    bad.schema_version = 1;
    assert!(bad.fingerprint().is_err());
    let mut bad = plan.clone();
    bad.cells_per_interval[1] = 27;
    assert!(bad.fingerprint().is_err());
    let mut bad = plan.case_document(1).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &mut bad.studies[0].inputs else {
        panic!()
    };
    let mut source: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
    source["whole_speaker"]["structural_axial_cells"] = 2.into();
    request.source_json = serde_json::to_string(&source).unwrap();
    assert!(plan.validate_case(&bad, 1).is_err());
}
#[test]
fn requested_structural_count_cannot_replace_actual_mesh_or_solid_dofs() {
    use sha2::{Digest, Sha256};
    let (_, document, original) = original();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!()
    };
    let mut controls = request.controls().unwrap();
    for n in [0, 4, 129] {
        controls.structural_radial_cells = Some(n);
        assert!(
            request
                .with_controls(&controls, &document.imports[0].original_json)
                .is_err()
        );
    }
    controls.structural_radial_cells = Some(12);
    let edited = request
        .with_controls(&controls, &document.imports[0].original_json)
        .unwrap();
    for (radial, nodes, elements) in [(6, 14, 12), (12, 26, 24)] {
        let mut run = original.clone();
        run.request_sha256 = edited.sha256().unwrap();
        let old = run.report_json.len() as u64;
        let mut value: serde_json::Value = serde_json::from_str(&run.report_json).unwrap();
        value["configuration"]["structural_radial_cells"] = 12.into();
        value["source_discretization"] = serde_json::json!({"radial_cells":radial,"axial_cells":1,"nodes":nodes,"elements":elements,"mesh_sha256":"0".repeat(64)});
        run.report_json = serde_json::to_string_pretty(&value).unwrap();
        let f = run.files.last_mut().unwrap();
        assert_eq!(f.name, "whole-speaker-report.json");
        f.bytes = run.report_json.len() as u64;
        f.sha256 = format!("{:x}", Sha256::digest(run.report_json.as_bytes()));
        run.object_bytes = run.object_bytes - old + f.bytes;
        assert!(run.validate(&edited).is_err());
    }
}
