//! Isolated motor cohort controls, missing evidence and source binding.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{motor_cohort::*, motor_field::ResultData};

fn fixture() -> ResultData {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-bh/result.json",
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn plan(result: &ResultData) -> Plan {
    let variations = [Axis::Spatial, Axis::Domain, Axis::Quadrature, Axis::Grading].map(|axis| {
        let mut study = result.study.clone();
        match axis {
            Axis::Spatial => study.resolution.subdivisions_per_strip += 1,
            Axis::Domain => study.domain.outer_radius_m += 0.01,
            Axis::Quadrature => study.resolution.quadrature_order = 6,
            Axis::Grading => study.config.exterior_grading_length_m = Some(0.02),
        }
        Variation { axis, study }
    });
    Plan {
        motor: result.motor.clone(),
        adopted: result.study.clone(),
        variations,
        criteria: Criteria {
            relative: 0.01,
            absolute: [0.; 6],
        },
    }
}

#[test]
fn comparisons_are_bound_to_one_adopted_setting_and_isolated_control_family() {
    let result = fixture();
    let original = plan(&result);
    original.validate().unwrap();
    for case in [
        "duplicate",
        "same",
        "confounded",
        "operating-point",
        "criteria",
    ] {
        let mut altered = original.clone();
        match case {
            "duplicate" => altered.variations[1].axis = Axis::Spatial,
            "same" => altered.variations[0].study = result.study.clone(),
            "confounded" => altered.variations[1].study.resolution.quadrature_order = 6,
            "operating-point" => altered.variations[2].study.bias_current_a[0] = 0.1,
            _ => altered.criteria.absolute[3] = -1.,
        }
        assert!(altered.validate().is_err(), "{case}");
    }
    let mut altered = original.clone();
    altered.criteria.relative = 0.02;
    assert_ne!(original.sha256().unwrap(), altered.sha256().unwrap());
    let encoded = serde_json::to_string(&original).unwrap();
    assert_eq!(serde_json::from_str::<Plan>(&encoded).unwrap(), original);
}

#[test]
fn absent_companions_never_inherit_a_pass_or_accept_the_adopted_result_as_evidence() {
    let result = fixture();
    let plan = plan(&result);
    let report = assess(&plan, &result, &[]).unwrap();
    assert_eq!(report.status, Status::Unassessed);
    assert!(
        report
            .comparisons
            .iter()
            .all(|c| c.status == Status::Unassessed && c.changes.is_none() && c.binding.is_none())
    );
    assert_eq!(report.adopted.field_sha256, result.field_sha256);
    assert!(assess(&plan, &result, &[&result]).is_err());
    let mut wrong = result.clone();
    wrong.study.domain.outer_radius_m += 0.01;
    assert!(assess(&plan, &wrong, &[]).is_err());
    let mut corrupt = result.clone();
    corrupt.field_json.push(' ');
    assert!(assess(&plan, &corrupt, &[]).is_err());
}

#[test]
fn spatial_control_edits_that_do_not_change_admitted_size_are_refused() {
    let result = fixture();
    let mut plan = plan(&result);
    let nodes = plan.adopted.estimate(&plan.motor).unwrap().nodes;
    let unchanged = [1.00000001, 1.0000001, 0.99999999]
        .into_iter()
        .find_map(|factor| {
            let mut study = plan.adopted.clone();
            study.resolution.maximum_cell_size_m *= factor;
            (study.estimate(&plan.motor).unwrap().nodes == nodes).then_some(study)
        })
        .expect("nearby mesh-size control with unchanged integer admission");
    plan.variations[0].study = unchanged;
    assert!(plan.validate().unwrap_err().contains("node count"));
}
