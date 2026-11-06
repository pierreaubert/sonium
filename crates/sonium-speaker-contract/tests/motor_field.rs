//! Canonical physical motor ownership, explicit numerical settings and fidelity checks.

// Rust guideline compliant 2026-10-09
use sonium_speaker_contract::document::{ProjectDocument, SpeakerProduct, StudyInputs, StudySpec};
use sonium_speaker_contract::motor_field as motor;
use sonium_speaker_contract::{FidelityLabel, WorkbenchStudy, WorkbenchStudyKind};

fn fixture() -> (motor::Definition, motor::Study) {
    let input: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/motor-field-input.json")).unwrap();
    let mut geometry = input["geometry"].clone();
    let outer_radius_m = geometry
        .as_object_mut()
        .unwrap()
        .remove("outer_radius_m")
        .unwrap()
        .as_f64()
        .unwrap();
    let axial_domain_m = serde_json::from_value(
        geometry
            .as_object_mut()
            .unwrap()
            .remove("axial_domain_m")
            .unwrap(),
    )
    .unwrap();
    let source = motor::Definition {
        id: "woofer-motor".into(),
        driver_id: None,
        provenance: "Assumed component fixture; no measured identification".into(),
        geometry: serde_json::from_value(geometry).unwrap(),
        materials: serde_json::from_value(input["materials"].clone()).unwrap(),
    };
    let study = motor::Study {
        motor_id: source.id.clone(),
        material_model: motor::MaterialModel::DeclaredBhCurves,
        bias_current_a: [0.0; 2],
        domain: motor::Domain {
            outer_radius_m,
            axial_domain_m,
        },
        resolution: serde_json::from_value(input["resolution"].clone()).unwrap(),
        config: serde_json::from_value(input["config"].clone()).unwrap(),
    };
    (source, study)
}
fn document() -> ProjectDocument {
    let (source, study) = fixture();
    ProjectDocument {
        schema_version: 2,
        name: "Declared motor component".into(),
        product: SpeakerProduct {
            motors: vec![source],
            passive_circuit: None,
            cabinet: None,
            drivers: vec![],
            chambers: vec![],
            ports: vec![],
        },
        studies: vec![StudySpec {
            study: WorkbenchStudy {
                id: "motor-bh".into(),
                kind: WorkbenchStudyKind::Motor,
                fidelity: FidelityLabel::Distributed,
                enabled: true,
            },
            inputs: Some(StudyInputs::MotorField { study }),
        }],
        imports: vec![],
    }
}
#[test]
fn isolated_component_keeps_physics_in_the_product_and_numerics_in_studies() {
    let mut doc = document();
    doc.validate().unwrap();
    let mut linear = doc.studies[0].clone();
    linear.study.id = "motor-linear".into();
    let Some(StudyInputs::MotorField { study }) = &mut linear.inputs else {
        panic!()
    };
    study.material_model = motor::MaterialModel::RegionPermeability;
    doc.studies.push(linear);
    doc.validate().unwrap();
    assert_eq!(doc.product.motors.len(), 1);
    assert_eq!(
        doc.execution_worker("motor-bh").unwrap(),
        sonium_speaker_contract::job::WorkerKind::Modeling
    );
    assert!(doc.legacy_study("motor-bh").is_err());
    let raw = serde_json::to_string(&doc).unwrap();
    assert_eq!(ProjectDocument::decode(&raw).unwrap(), doc);
    assert!(doc.product.drivers.is_empty() && doc.product.chambers.is_empty());
}
#[test]
fn motor_component_can_coexist_with_three_drivers_and_explicit_rear_chambers() {
    use sonium_speaker_contract::document::{Chamber, Driver};
    use sonium_speaker_contract::legacy::UiDriver;
    let mut doc = document();
    for (i, id) in ["woofer", "midrange", "tweeter"].iter().enumerate() {
        doc.product.chambers.push(Chamber {
            id: format!("rear-{id}"),
            volume_m3: 0.02,
            geometry: None,
        });
        doc.product.drivers.push(Driver {
            id: (*id).into(),
            position_m: Some([0.0, 0.2 * (i + 1) as f64, 0.0]),
            rear_interface_position_m: None,
            normal: [0.0, 0.0, 1.0],
            rear_chamber_id: format!("rear-{id}"),
            lumped: UiDriver {
                re_ohm: 6.0,
                le_h: 0.0005,
                bl_t_m: 6.0,
                mms_kg: 0.014,
                cms_m_per_n: 0.0005,
                rms_n_s_per_m: 1.0,
                sd_m2: 0.01,
                xmax_m: 0.005,
            },
        });
    }
    doc.product.motors[0].driver_id = Some("woofer".into());
    doc.validate().unwrap();
    assert_eq!(doc.product.drivers.len(), 3);
    assert_eq!(doc.product.motors[0].driver_id.as_deref(), Some("woofer"));
    doc.product.motors[0].driver_id = Some("unknown".into());
    assert!(doc.validate().is_err());
    doc.product.motors[0].driver_id = Some("woofer".into());
    let mut duplicate = doc.product.motors[0].clone();
    duplicate.id = "conflicting-motor".into();
    doc.product.motors.push(duplicate);
    assert!(doc.validate().is_err());
}
#[test]
fn missing_identity_fidelity_geometry_curve_and_budget_are_never_substituted() {
    let mut doc = document();
    doc.studies[0].study.fidelity = FidelityLabel::Lumped;
    assert!(doc.validate().is_err());
    let mut doc = document();
    let Some(StudyInputs::MotorField { study }) = &mut doc.studies[0].inputs else {
        panic!()
    };
    study.motor_id = "missing".into();
    assert!(doc.validate().is_err());
    let (mut source, mut study) = fixture();
    source.geometry.windings[0] = source.geometry.windings[1].clone();
    assert!(study.validate(&source).is_err());
    let (mut source, _) = fixture();
    source.materials[0].bh_points_t_a_per_m[1].1 = 0.0;
    assert!(study.validate(&source).is_err());
    let (source, _) = fixture();
    study.config.bias_initialization_subdivisions = Some(study.resolution.subdivisions_per_strip);
    assert!(study.validate(&source).is_err());
    let (_, mut study) = fixture();
    study.domain.outer_radius_m = 0.03;
    assert!(study.validate(&source).is_err());
    let (_, mut study) = fixture();
    study.config.exterior_grading_length_m = Some(f64::NAN);
    assert!(study.validate(&source).is_err());
}
#[test]
fn legacy_project_bytes_do_not_gain_empty_motors_or_silently_ignore_physical_sources() {
    let lab = sonium_speaker_contract::driver_lab::catalog().project(0);
    let mut doc = ProjectDocument::decode(&serde_json::to_string(&lab).unwrap()).unwrap();
    assert!(
        serde_json::to_value(&doc).unwrap()["product"]
            .get("motors")
            .is_none()
    );
    doc.product.motors.push(fixture().0);
    assert!(doc.validate().is_err());
}
#[test]
fn explicit_material_or_operating_point_changes_change_the_source_identity() {
    let (source, mut study) = fixture();
    let before = motor::source_sha256(&source, &study).unwrap();
    study.material_model = motor::MaterialModel::RegionPermeability;
    assert_ne!(motor::source_sha256(&source, &study).unwrap(), before);
    let before = motor::source_sha256(&source, &study).unwrap();
    study.bias_current_a[1] = 0.5;
    assert_ne!(motor::source_sha256(&source, &study).unwrap(), before);
}

#[test]
fn actual_grid_budget_is_checked_without_allocating_or_linking_fem() {
    let (source, mut study) = fixture();
    let estimate = study.estimate(&source).unwrap();
    // Frozen original P1 grid; the worker adapter independently checks actual counts.
    assert_eq!(estimate.nodes, 759);
    assert!(estimate.initialization.is_none());
    study.resolution.maximum_nodes = 16;
    assert!(study.validate(&source).is_err());
    let (_, mut study) = fixture();
    study.resolution.maximum_quadrature_states = 4;
    assert!(study.validate(&source).is_err());
    let (_, mut study) = fixture();
    study.resolution.maximum_cell_size_m = 1e-20;
    assert!(study.validate(&source).is_err());
}

#[test]
fn physical_definitions_retain_other_winding_counts_without_fabricating_executor_inputs() {
    let (mut source, study) = fixture();
    source.geometry.windings.truncate(1);
    source.validate().unwrap();
    assert!(study.validate(&source).is_err());
    assert_eq!(
        serde_json::to_value(&source).unwrap()["geometry"]["windings"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn extension_boundary_is_explicit_optional_and_bound_to_a_supplied_segment() {
    let (source, study) = fixture();
    let legacy = serde_json::to_string(&source).unwrap();
    assert!(!legacy.contains("assumed_extension_from_b_t"));
    let material = &source.materials[0];
    let boundary = material.bh_points_t_a_per_m[material.bh_points_t_a_per_m.len() - 2].0;
    let endpoint = material.bh_points_t_a_per_m.last().unwrap().0;
    let old_hash = motor::source_sha256(&source, &study).unwrap();
    let mut annotated = source.clone();
    annotated.materials[0].assumed_extension_from_b_t = Some(boundary);
    annotated.validate().unwrap();
    assert_ne!(motor::source_sha256(&annotated, &study).unwrap(), old_hash);
    for invalid in [
        f64::NAN,
        f64::INFINITY,
        -1.,
        endpoint,
        endpoint + 1.,
        boundary + (endpoint - boundary) / 2.,
    ] {
        annotated.materials[0].assumed_extension_from_b_t = Some(invalid);
        assert!(annotated.validate().is_err(), "{invalid}");
    }
    annotated.materials[0].assumed_extension_from_b_t = Some(0.);
    annotated.validate().unwrap(); // An entirely assumed extension is explicit too.
    annotated.materials[0].assumed_extension_from_b_t = None;
    assert_eq!(serde_json::to_string(&annotated).unwrap(), legacy);
}

#[test]
fn source_extension_annotations_preserve_original_constitutive_binding() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-bh/result.json",
    );
    let mut result: motor::ResultData =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let original = result.field_json.clone();
    result.motor.materials[0].assumed_extension_from_b_t = Some(2.2);
    assert!(result.validate_binding().is_err()); // A changed annotation changes source identity.
    result.source_sha256 = motor::source_sha256(&result.motor, &result.study).unwrap();
    result.validate_binding().unwrap();
    assert_eq!(result.field_json, original);
    result.motor.materials[0].provenance.push_str(" changed");
    result.source_sha256 = motor::source_sha256(&result.motor, &result.study).unwrap();
    assert!(result.validate_binding().is_err()); // Constitutive provenance is still bound.
}
