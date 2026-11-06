//! Canonical driver-study persistence, exact source evidence and reconstruction gates.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker::{guide_driver, simulation::SimulationControl};
use sonium_speaker_contract::{
    FidelityLabel,
    document::{ProjectDocument, StudyInputs},
    guide_driver::{DriverOrigin, Study},
    guide_report::{GuideDisplay, GuideReportBundle},
};

fn document() -> ProjectDocument {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut source:GuideReportBundle=serde_json::from_slice(&std::fs::read(root.join("reference/speaker/validation/native-guide-export-workspace-v2/speaker-guide-bundle.json")).unwrap()).unwrap();
    source.display = GuideDisplay::default();
    source.validate().unwrap();
    let driver_json =
        std::fs::read_to_string(root.join("reference/speaker/l150/assumed-guide-driver.json"))
            .unwrap();
    let request = Study {
        schema_version: 1,
        driver_id: "assumed-piston".into(),
        driver_label: "Assumed piston; no L150 identification".into(),
        driver_origin: DriverOrigin::Assumed,
        driver_raw_sha256: format!("{:x}", Sha256::digest(driver_json.as_bytes())),
        driver_json,
        voltage_gain: 1.,
        source: sonium_speaker_contract::guide_driver::Source::new(source).unwrap(),
    };
    sonium_speaker_contract::guide_driver::project(
        "Saved driver/guide demonstration".into(),
        "driver-guide".into(),
        request,
    )
    .unwrap()
}

#[test]
fn saved_project_round_trip_and_gain_changes_preserve_complete_failed_source_cohort() {
    let doc = document();
    let snapshot = serde_json::to_string_pretty(&doc).unwrap();
    let reopened = ProjectDocument::decode(&snapshot).unwrap();
    assert_eq!(reopened, doc);
    assert_eq!(
        doc.execution_worker("driver-guide").unwrap(),
        sonium_speaker_contract::job::WorkerKind::Product
    );
    let control = SimulationControl::new(6);
    let first =
        guide_driver::execute_study(&doc, "driver-guide", &snapshot, Some(&control)).unwrap();
    assert_eq!(control.progress().completed, 6);
    let Some(StudyInputs::GuideDriver { request }) = &doc.studies[0].inputs else {
        panic!("saved driver study")
    };
    assert!(!request.source.refinement.as_ref().unwrap().criterion_met);
    assert_eq!(request.source.related_results.len(), 2);
    let mut changed = doc.clone();
    let Some(StudyInputs::GuideDriver { request: modified }) = &mut changed.studies[0].inputs
    else {
        panic!("saved driver study")
    };
    modified.voltage_gain = 2.;
    assert_eq!(modified.source, request.source);
    let second = guide_driver::execute_study(
        &changed,
        "driver-guide",
        &serde_json::to_string_pretty(&changed).unwrap(),
        None,
    )
    .unwrap();
    assert_ne!(first.input_snapshot_sha256, second.input_snapshot_sha256);
    assert_eq!(first.archive.basis_json, second.archive.basis_json);
    for (a, b) in first
        .archive
        .response
        .points
        .iter()
        .zip(&second.archive.response.points)
    {
        assert!((b.electrical_power_w / a.electrical_power_w - 4.).abs() < 1e-12);
    }
    guide_driver::verify_run(&first).unwrap();
    guide_driver::verify_run(&second).unwrap();
}

#[test]
fn structural_input_validation_does_not_promote_changed_source_qualification() {
    let mut doc = document();
    let Some(StudyInputs::GuideDriver { request }) = &mut doc.studies[0].inputs else {
        panic!("saved driver study")
    };
    let mut changed_source = (*request.source).clone();
    changed_source.refinement.as_mut().unwrap().criterion_met = true;
    request.source = sonium_speaker_contract::guide_driver::Source::new(changed_source).unwrap();
    doc.validate().unwrap(); // Portable admission is not source-cohort reconstruction.
    assert!(
        guide_driver::execute_study(
            &doc,
            "driver-guide",
            &serde_json::to_string(&doc).unwrap(),
            None
        )
        .is_err()
    );
}

#[test]
fn mismatched_snapshot_fidelity_and_cancelled_execution_are_rejected() {
    let mut doc = document();
    let snapshot = serde_json::to_string(&doc).unwrap();
    doc.name.push_str(" changed");
    assert!(guide_driver::execute_study(&doc, "driver-guide", &snapshot, None).is_err());
    doc.studies[0].study.fidelity = FidelityLabel::Distributed;
    assert!(doc.validate().is_err());
    doc.studies[0].study.fidelity = FidelityLabel::Reduced;
    let control = SimulationControl::new(6);
    control.cancel();
    assert!(
        guide_driver::execute_study(
            &doc,
            "driver-guide",
            &serde_json::to_string(&doc).unwrap(),
            Some(&control)
        )
        .is_err()
    );
    assert_eq!(control.progress().completed, 0);
}
