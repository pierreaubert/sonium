//! Canonical guide execution preserves frozen numerical results and reports real work.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker::{
    guide_workbench, simulation::SimulationControl, waveguide_acoustics::AxisymmetricGuideResult,
};
use sonium_speaker_contract::document::ProjectDocument;

#[test]
fn canonical_guide_execution_preserves_full_component_results_and_progress() {
    let document = ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-phase-plug-demo.json"
    ))
    .unwrap();
    for (study_id, folder, name) in [
        (
            "guide-local",
            "axisymmetric-phase-plug-p2-v2",
            "guide-0.json",
        ),
        (
            "ring-duct",
            "axisymmetric-phase-plug-duct-v1",
            "ring-0-uniform_rigid_duct.json",
        ),
    ] {
        let control = SimulationControl::new(6);
        let result =
            guide_workbench::execute(&document, study_id, &"a".repeat(64), Some(&control)).unwrap();
        assert_eq!(control.progress().completed, 6);
        assert_eq!(control.progress().total, 6);
        assert_eq!(control.progress().frequency_hz, Some(22000.));
        let original: AxisymmetricGuideResult =
            serde_json::from_value(serde_json::to_value(&result.result).unwrap()).unwrap();
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../reference/speaker/validation/{folder}/{name}"
        ));
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(original).unwrap(),
            frozen["result"],
            "Control/portable adapter changed numerical result"
        );
    }
}

#[test]
fn cancelled_canonical_guide_returns_no_partial_result_or_completed_frequencies() {
    let document = ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-phase-plug-demo.json"
    ))
    .unwrap();
    let control = SimulationControl::new(6);
    control.cancel();
    assert!(
        guide_workbench::execute(&document, "ring-duct", &"a".repeat(64), Some(&control)).is_err()
    );
    assert_eq!(control.progress().completed, 0);
}

#[test]
fn canonical_baffle_execution_preserves_full_aperture_and_far_field_against_frozen_component() {
    let document = ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-radiation-demo.json"
    ))
    .unwrap();
    let control = SimulationControl::new(6);
    let run = guide_workbench::execute(&document, "ring-baffle-0", &"a".repeat(64), Some(&control))
        .unwrap();
    let actual: AxisymmetricGuideResult =
        serde_json::from_value(serde_json::to_value(&run.result).unwrap()).unwrap();
    let frozen: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../reference/speaker/validation/axisymmetric-phase-plug-baffled-v1/ring-mesh-0.json"
    )).unwrap();
    assert_eq!(serde_json::to_value(actual).unwrap(), frozen["result"]);
    assert_eq!(control.progress().completed, 6);
    assert_eq!(control.progress().frequency_hz, Some(22000.));
}
