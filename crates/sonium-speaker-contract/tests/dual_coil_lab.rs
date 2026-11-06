//! Portable two-coil admission, provenance and legacy-catalog compatibility checks.

// Rust guideline compliant 2026-10-09
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::{FidelityLabel, WorkbenchStudyKind, driver_lab};

#[test]
fn two_coil_study_keeps_explicit_inputs_and_lumped_modeling_routing() {
    let catalog = driver_lab::workbench_catalog();
    let index = catalog
        .studies
        .iter()
        .position(|s| s.id == "dual_coil")
        .unwrap();
    let project = catalog.project(index);
    driver_lab::validate(&project).unwrap();
    let source = serde_json::to_string_pretty(&project).unwrap();
    let document = ProjectDocument::decode(&source).unwrap();
    assert_eq!(
        document.studies[0].study.kind,
        WorkbenchStudyKind::DriverLinear
    );
    assert_eq!(document.studies[0].study.fidelity, FidelityLabel::Lumped);
    assert_eq!(
        document.execution_worker("driver-lab-dual_coil").unwrap(),
        sonium_speaker_contract::job::WorkerKind::Modeling
    );
    assert_eq!(document.imports[0].format, "dual-coil-assembly-v1");
    assert_eq!(document.imports[0].original_json, source);
    assert!(document.imports[0].gaps[0].contains("prescribed"));
    assert!(document.product.drivers.is_empty());
    let Some(StudyInputs::DriverLab { project: retained }) = &document.studies[0].inputs else {
        panic!()
    };
    assert_eq!(*retained, project);
    assert_eq!(
        ProjectDocument::decode(&serde_json::to_string(&document).unwrap()).unwrap(),
        document
    );
    let legacy = driver_lab::catalog();
    assert_eq!(legacy.studies.len(), 3);
    for (before, after) in legacy.studies.iter().zip(&catalog.studies) {
        assert_eq!(
            serde_json::to_value(before).unwrap(),
            serde_json::to_value(after).unwrap()
        );
    }
}

#[test]
fn coupled_admission_rejects_nonpassive_mutual_and_invalid_hot_resistance() {
    let mut project = driver_lab::workbench_catalog().project(3);
    for (key, value, expected) in [
        ("mutual", "0.00031", "mutual"),
        ("coil2_le", "0", "mutual"),
        ("coil2_temperature", "201", "temperature"),
        ("polarity", "unknown", "polarity"),
        ("max_hz", "15", "Sweep"),
    ] {
        let original = project.clone();
        project.parameters.insert(key.into(), value.into());
        let error = driver_lab::validate(&project).unwrap_err();
        assert!(
            error.to_lowercase().contains(&expected.to_lowercase()),
            "{error}"
        );
        project = original;
    }
    project
        .parameters
        .insert("coil2_temperature".into(), "-20".into());
    project
        .parameters
        .insert("coil2_alpha".into(), "0.01".into());
    driver_lab::validate(&project).unwrap();
    project.parameters.insert("unexpected".into(), "1".into());
    assert!(driver_lab::validate(&project).is_err());
}
