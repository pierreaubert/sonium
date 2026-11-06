//! Original spatial frequency failures select immutable local follow-ups.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::Run,
    whole_frequency::Plan,
    whole_frequency_local::{self, Metric},
};
fn original() -> (Plan, [ProjectDocument; 3], [Run; 3]) {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/spatial-frequency-qa-v1/cohort");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("cohort.json")).unwrap()).unwrap();
    let plan = serde_json::from_value(metadata["record"]["plan"].clone()).unwrap();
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
    (plan, documents, runs)
}
#[test]
fn original_latest_pair_selects_the_actual_worst_p1_bracket_and_freezes_nonfrequency_inputs() {
    let (parent, documents, runs) = original();
    let before = serde_json::to_vec(&parent).unwrap();
    let local = whole_frequency_local::prepare(&parent, &documents, &runs).unwrap();
    let origin = local.local_origin.as_ref().unwrap();
    assert_eq!(origin.parent_plan_sha256, parent.fingerprint().unwrap());
    assert_eq!(origin.source_document.as_ref(), &documents[2]);
    assert_eq!(
        origin.source_document_sha256,
        runs[2].canonical_document_sha256
    );
    assert_eq!(origin.design_origin, parent.design_origin);
    assert!(local.design_origin.is_none());
    assert_eq!(local.response_model, parent.response_model);
    assert_eq!(local.relative_criterion, parent.relative_criterion);
    assert_eq!(origin.pml_reference_hz, Some(100.));
    assert_eq!(origin.selection.metric, Metric::Pressure);
    assert_eq!(origin.selection.frequencies_hz, [137.5, 156.25, 175.]);
    assert!((origin.selection.pressure_relative - 1.4501045738663894).abs() < 1e-14);
    assert_eq!(local.grids().unwrap()[0], origin.selection.frequencies_hz);
    assert_eq!(local.grids().unwrap().map(|g| g.len()), [3, 5, 9]);
    for i in 0..3 {
        let doc = local.case_document(i).unwrap();
        local.validate_case(&doc, i).unwrap();
        let request = |d: &ProjectDocument| match &d.studies[0].inputs {
            Some(StudyInputs::StudioWholeSpeaker { request }) => {
                serde_json::from_str::<serde_json::Value>(&request.source_json).unwrap()
            }
            _ => panic!("whole source required"),
        };
        let mut actual = request(&doc);
        let mut expected = request(&documents[2]);
        assert_eq!(actual["whole_speaker"]["pml_reference_hz"], 100.);
        actual["whole_speaker"]
            .as_object_mut()
            .unwrap()
            .remove("pml_reference_hz");
        actual["whole_speaker"]["frequencies_hz"] = serde_json::Value::Null;
        expected["whole_speaker"]["frequencies_hz"] = serde_json::Value::Null;
        assert_eq!(actual, expected);
        assert_eq!(doc.product, documents[2].product);
        assert_eq!(doc.imports, documents[2].imports);
    }
    assert_eq!(serde_json::to_vec(&parent).unwrap(), before);
    let replay: Plan = serde_json::from_slice(&serde_json::to_vec(&local).unwrap()).unwrap();
    assert_eq!(replay.fingerprint().unwrap(), local.fingerprint().unwrap());
    assert!(
        !serde_json::to_value(&parent)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("local_origin")
    );
}
#[test]
fn local_source_band_model_criterion_and_origin_edits_are_rejected() {
    let (parent, documents, runs) = original();
    let plan = whole_frequency_local::prepare(&parent, &documents, &runs).unwrap();
    for change in 0..9 {
        let mut p = plan.clone();
        match change {
            0 => {
                p.response_model =
                    sonium_speaker_contract::whole_design::ResponseModel::ScalarCondensed
            }
            1 => p.relative_criterion *= 2.,
            2 => p.baseline.name.push_str("changed"),
            3 => p.local_origin.as_mut().unwrap().source_document_sha256 = "0".repeat(64),
            4 => p.local_origin.as_mut().unwrap().selection.bracket_index = usize::MAX,
            5 => p.local_origin.as_mut().unwrap().selection.frequencies_hz[1] += 1.,
            6 => p.local_origin.as_mut().unwrap().selection.metric = Metric::Impedance,
            8 => p.local_origin.as_mut().unwrap().pml_reference_hz = Some(137.5),
            _ => p.local_origin.as_mut().unwrap().parent_plan_sha256 = "invalid".into(),
        }
        assert!(p.fingerprint().is_err(), "change {change}");
    }
    let mut scalar = parent.clone();
    scalar.response_model = sonium_speaker_contract::whole_design::ResponseModel::ScalarCondensed;
    assert!(whole_frequency_local::prepare(&scalar, &documents, &runs).is_err());
    let mut changed = documents.clone();
    changed[2].name.push_str("changed");
    assert!(whole_frequency_local::prepare(&parent, &changed, &runs).is_err());
}

#[test]
fn explicit_pml_sizing_requires_actual_stretch_binding_and_rejects_invalid_controls() {
    use sha2::{Digest, Sha256};
    let (_, documents, runs) = original();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &documents[2].studies[0].inputs else {
        panic!()
    };
    let mut controls = request.controls().unwrap();
    assert_eq!(controls.pml_reference_hz, None);
    for invalid in [0., -1., f64::NAN, f64::INFINITY] {
        controls.pml_reference_hz = Some(invalid);
        assert!(
            request
                .with_controls(&controls, &documents[2].imports[0].original_json)
                .is_err()
        );
    }
    controls.pml_reference_hz = Some(100.);
    let edited = request
        .with_controls(&controls, &documents[2].imports[0].original_json)
        .unwrap();
    assert_eq!(edited.assets, request.assets);
    assert!(runs[2].validate(&edited).is_err());
    for invalid in 0..3 {
        let mut report: serde_json::Value = serde_json::from_str(&runs[2].report_json).unwrap();
        report["configuration"]["pml_reference_hz"] = 100.0.into();
        report["resolved_discretization"]["pml_reference_hz"] = 100.0.into();
        if invalid == 1 {
            report["resolved_discretization"]["pml_sigma_max"] = 13.7125587499442.into();
        }
        if invalid == 2 {
            report["resolved_discretization"]["pml_reference_hz"] = 137.5.into();
        }
        let mut run = runs[2].clone();
        run.request_sha256 = edited.sha256().unwrap();
        let old_bytes = run.report_json.len() as u64;
        run.report_json = serde_json::to_string_pretty(&report).unwrap();
        let file = run.files.last_mut().unwrap();
        assert_eq!(file.name, "whole-speaker-report.json");
        file.bytes = run.report_json.len() as u64;
        file.sha256 = format!("{:x}", Sha256::digest(run.report_json.as_bytes()));
        run.object_bytes = run.object_bytes - old_bytes + file.bytes;
        let result = run.validate(&edited);
        assert_eq!(result.is_ok(), invalid == 0, "{result:?}");
    }
}
