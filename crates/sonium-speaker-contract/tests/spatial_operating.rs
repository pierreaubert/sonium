//! Analytic spatial impedance, RMS/peak and frozen objective-model checks.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    spatial_operating::Operating,
    whole_design::{Plan, ResponseModel},
};

#[test]
fn original_phasors_define_impedance_and_peak_node_without_face_averaging() {
    let u = [[0., 0.], [0.003, 0.004], [-0.003, -0.004], [0.001, 0.]];
    let operating = Operating::from_state(2., [0.2, -0.4], &u).unwrap();
    let z = operating.impedance_ohm.unwrap();
    assert!((z[0] - 2.).abs() < 1e-14 && (z[1] - 4.).abs() < 1e-14);
    assert_eq!(operating.peak_axial_node, 1);
    assert_eq!(operating.peak_axial_displacement_rms_m, [0.003, 0.004]);
    assert!((operating.peak_axial_excursion_m - 0.005 * 2_f64.sqrt()).abs() < 1e-16);
    operating.validate(2., [0.2, -0.4], 4).unwrap();
    assert!(operating.validate(1., [0.2, -0.4], 4).is_err());
    let mut changed = operating.clone();
    changed.peak_axial_excursion_m /= 2_f64.sqrt();
    assert!(changed.validate(2., [0.2, -0.4], 4).is_err());
    let mut changed = operating;
    changed.peak_axial_node = 4;
    assert!(changed.validate(2., [0.2, -0.4], 4).is_err());
}
#[test]
fn zero_and_unrepresentable_current_never_become_a_finite_impedance_substitute() {
    for current in [[0., 0.], [f64::from_bits(1), 0.]] {
        let operating = Operating::from_state(1., current, &[[0., 0.]]).unwrap();
        assert_eq!(operating.impedance_ohm, None);
        operating.validate(1., current, 1).unwrap();
    }
    let value = Operating::from_state(1., [1e300, 1e300], &[[0., 0.]])
        .unwrap()
        .impedance_ohm
        .unwrap();
    assert!((value[0] / 5e-301 - 1.).abs() < 1e-14);
    assert!((value[1] / -5e-301 - 1.).abs() < 1e-14);
}
#[test]
fn malformed_original_states_and_peak_overflow_are_refused() {
    assert!(Operating::from_state(0., [1., 0.], &[[0., 0.]]).is_err());
    assert!(Operating::from_state(1., [f64::NAN, 0.], &[[0., 0.]]).is_err());
    assert!(Operating::from_state(1., [1., 0.], &[]).is_err());
    assert!(Operating::from_state(1., [1., 0.], &[[f64::MAX, f64::MAX]]).is_err());
}
fn old_cohort() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/whole-design-qa-v1/cohort")
}
#[test]
fn explicit_model_choice_changes_identity_preserves_case_sources_and_refuses_missing_metrics() {
    let folder = old_cohort();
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
    let mut spatial = scalar.clone();
    spatial.response_model = ResponseModel::SpatialP1;
    assert_ne!(
        scalar.fingerprint().unwrap(),
        spatial.fingerprint().unwrap()
    );
    let mut documents = Vec::new();
    let mut runs = Vec::new();
    for i in 0..4 {
        assert_eq!(
            scalar.case_document(i).unwrap(),
            spatial.case_document(i).unwrap()
        );
        let d = sonium_speaker_contract::document::ProjectDocument::decode(
            &std::fs::read_to_string(folder.join(format!("case-{i}/sonium-project.json"))).unwrap(),
        )
        .unwrap();
        documents.push(d);
        runs.push(
            serde_json::from_slice(
                &std::fs::read(folder.join(format!("case-{i}/sonium-result.json"))).unwrap(),
            )
            .unwrap(),
        );
    }
    assert!(sonium_speaker_contract::whole_design::assess(&scalar, &documents, &runs).is_ok());
    assert!(
        sonium_speaker_contract::whole_design::assess(&spatial, &documents, &runs)
            .unwrap_err()
            .contains("schema-3")
    );
}
