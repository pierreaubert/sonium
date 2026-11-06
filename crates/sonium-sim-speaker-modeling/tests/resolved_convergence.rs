//! Refinement admission and falsification checks over retained native evidence.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::resolved_convergence::{Axis, Case, Criteria, assess};

fn evidence() -> (Vec<Case>, Criteria) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/resolved-convergence-qa-v1/eight-gib");
    let receipt: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("execution.json")).unwrap()).unwrap();
    let mut cases = Vec::new();
    for line in std::fs::read_to_string(root.join("cases.jsonl"))
        .unwrap()
        .lines()
    {
        let event: serde_json::Value = serde_json::from_str(line).unwrap();
        if event["type"] == "case-completed" {
            let mut value = event["case"].clone();
            // This initial diagnostic predates the inline producer field. Bind
            // its unchanged original case to the actual retained execution
            // receipt; never infer identity from a template/version string.
            value["producer_sha256"] = receipt["binary_sha256"].clone();
            let case: Case = serde_json::from_value(value).unwrap();
            if ["pml-24", "pml-40", "pml-64"].contains(&case.controls.id.as_str()) {
                cases.push(case);
            }
        }
    }
    assert_eq!(cases.len(), 3);
    let spec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("specification.json")).unwrap()).unwrap();
    (
        cases,
        serde_json::from_value(spec["criteria"].clone()).unwrap(),
    )
}

#[test]
fn native_ladder_retains_work_failure_even_when_adjacent_observables_stabilize() {
    let (cases, criteria) = evidence();
    let report = assess(Axis::PmlLayers, &cases, criteria).unwrap();
    assert_eq!(report.changes.len(), 4);
    assert!(report.changes.iter().all(|change| change.within_criteria));
    assert_eq!(
        report.failed_native_cases,
        vec!["pml-24", "pml-40", "pml-64"]
    );
    assert!(!report.within_requested_criteria);
}

#[test]
fn phase_changes_cannot_be_hidden_by_equal_spl_or_scalar_load() {
    let (mut cases, criteria) = evidence();
    let before = cases[2].points[0].far_field_pressure_rms_pa;
    cases[2].points[0].far_field_pressure_rms_pa = [-before[1], before[0]];
    assert_eq!(
        before[0].hypot(before[1]),
        cases[2].points[0].far_field_pressure_rms_pa[0]
            .hypot(cases[2].points[0].far_field_pressure_rms_pa[1])
    );
    let report = assess(Axis::PmlLayers, &cases, criteria).unwrap();
    assert!(!report.changes[2].within_criteria);
    assert!(
        report.changes[2].complex_pressure_difference_pa
            > report.changes[2].complex_pressure_tolerance_pa
    );
}

#[test]
fn source_producer_mesh_grid_and_control_changes_are_rejected_before_assessment() {
    let (original, criteria) = evidence();
    for mutation in [
        "source",
        "producer",
        "mesh",
        "frequency",
        "drive",
        "extent",
        "other-axis",
        "duplicate",
        "reverse",
    ] {
        let mut cases = original.clone();
        match mutation {
            "source" => cases[1].source_sha256 = "0".repeat(64),
            "producer" => cases[1].producer_sha256 = "0".repeat(64),
            "mesh" => {
                cases[1].mesh_sha256 = cases[0].mesh_sha256.clone();
                cases[1].nodes = cases[0].nodes;
            }
            "frequency" => cases[1].points[0].frequency_hz += 1.,
            "drive" => cases[1].drive_velocity_rms_m_per_s[0] *= 2.,
            "extent" => cases[1].controls.pml_start_m += 0.1,
            "other-axis" => cases[1].controls.physical_cells_per_interval += 1,
            "duplicate" => cases[1].controls.id = cases[0].controls.id.clone(),
            "reverse" => cases.reverse(),
            _ => unreachable!(),
        }
        assert!(
            assess(Axis::PmlLayers, &cases, criteria.clone()).is_err(),
            "{mutation}"
        );
    }
    assert!(assess(Axis::PmlLayers, &original[..2], criteria).is_err());
}

#[test]
fn nonfinite_and_overflowing_comparisons_cannot_publish_a_passing_assessment() {
    let (original, criteria) = evidence();
    let mut changed = original.clone();
    changed[1].drive_velocity_rms_m_per_s = [f64::MAX, f64::MAX];
    assert!(changed[1].validate().is_err());
    let mut changed = original.clone();
    changed[0].points[0].load_n_s_per_m = [f64::MAX, f64::MAX];
    assert!(assess(Axis::PmlLayers, &changed, criteria.clone()).is_err());
    let mut invalid = criteria;
    invalid.relative_power = f64::NAN;
    assert!(assess(Axis::PmlLayers, &original, invalid).is_err());
}
