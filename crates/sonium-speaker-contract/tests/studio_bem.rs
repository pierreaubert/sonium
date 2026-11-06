//! Source binding and scientific observable integrity for native Studio migration.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_bem,
};

fn baseline() -> (ProjectDocument, serde_json::Value) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/studio-bem-qa-v1");
    (
        ProjectDocument::decode(&std::fs::read_to_string(root.join("project.json")).unwrap())
            .unwrap(),
        serde_json::from_str(
            &std::fs::read_to_string(root.join("jobs/parity-native/result.json")).unwrap(),
        )
        .unwrap(),
    )
}

#[test]
fn saved_real_native_observables_bind_without_reading_original_assets() {
    let (document, value) = baseline();
    let run = studio_bem::bind(&document, "studio-product-bem", value.clone()).unwrap();
    assert_eq!(run.frequencies_hz.len(), 3);
    assert_eq!(
        run.spinorama_unavailable.as_deref(),
        Some("CEA-2034 requires exactly 72 evaluation points")
    );
    let mut changed = document.clone();
    changed.name.push_str(" changed");
    assert!(studio_bem::bind(&changed, "studio-product-bem", value.clone()).is_err());
    assert!(studio_bem::bind(&document, "other-study", value).is_err());
    let encoded = serde_json::to_string(&document).unwrap();
    assert_eq!(ProjectDocument::decode(&encoded).unwrap(), document);
}

#[test]
fn altered_physics_and_source_bindings_cannot_be_presented_as_saved_studio_results() {
    let (document, value) = baseline();
    for key in ["frequencies_hz", "response_spl_db", "phase_radians"] {
        let mut changed = value.clone();
        changed[key][0] = 999.0.into();
        assert!(
            studio_bem::bind(&document, "studio-product-bem", changed).is_err(),
            "{key}"
        );
    }
    let mut changed = value.clone();
    changed["complex_pressure_peak_pa"][0][0] = 100.0.into();
    assert!(studio_bem::bind(&document, "studio-product-bem", changed).is_err());
    let mut changed = value;
    changed["driver_impedance_ohm"][0] = serde_json::json!([]);
    assert!(studio_bem::bind(&document, "studio-product-bem", changed).is_err());
    let Some(StudyInputs::StudioProductBem { request }) = &document.studies[0].inputs else {
        panic!("frozen baseline required")
    };
    let mut changed = (**request).clone();
    changed.model_source.push('\n');
    assert!(changed.settings().is_err());
    let mut changed = (**request).clone();
    changed.model_encoding = studio_bem::Encoding::Json;
    assert!(changed.settings().is_err());
}

#[test]
fn frozen_studio_keeps_no_remote_fallback_no_physical_omission_and_no_legacy_lowering() {
    let (document, _) = baseline();
    assert!(document.legacy_study("studio-product-bem").is_err());
    assert_eq!(
        document.execution_worker("studio-product-bem").unwrap(),
        sonium_speaker_contract::job::WorkerKind::Product
    );
    let mut changed = document.clone();
    changed.studies[0].study.enabled = false;
    assert!(changed.execution_worker("studio-product-bem").is_err());
    let mut changed = document.clone();
    changed.product.cabinet = Some(sonium_speaker_contract::document::CabinetGeometry {
        outer_size_m: [1.; 3],
        wall_thickness_m: None,
    });
    assert!(changed.validate().is_err());
    let Some(StudyInputs::StudioProductBem { request }) = &document.studies[0].inputs else {
        panic!("frozen baseline required")
    };
    let mut remote = (**request).clone();
    let mut config: serde_json::Value = serde_json::from_str(&remote.source_json).unwrap();
    config["execution"] = "remote".into();
    remote.source_json = serde_json::to_string(&config).unwrap();
    assert!(remote.settings().is_err());
    assert!(studio_bem::document(remote).is_err());
}
