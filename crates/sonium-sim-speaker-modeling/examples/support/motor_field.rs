//! One assumed product motor shared by constant-permeability and B–H studies.

// Rust guideline compliant 2026-10-09
use sonium_sim_speaker_modeling::{dual_gap_motor, nonlinear_bias};
use sonium_speaker_contract::document::{ProjectDocument, SpeakerProduct, StudyInputs, StudySpec};
use sonium_speaker_contract::motor_field as wire;
use sonium_speaker_contract::{FidelityLabel, WorkbenchStudy, WorkbenchStudyKind};

/// Build two assumed field studies sharing one product-owned physical motor.
///
/// # Errors
/// Rejects malformed fixture conversion or invalid canonical geometry/study settings.
pub fn document() -> Result<ProjectDocument, Box<dyn std::error::Error>> {
    let geometry = dual_gap_motor::Geometry::assumed_symmetric_dual_gap();
    let mut points = nonlinear_bias::default_low_carbon_steel_bh_curve()
        .points()
        .to_vec();
    // Explicit assumed vacuum-slope extension; no measured identification is claimed.
    points.push((8.0, 220000.0 + (8.0 - 2.2) / (4e-7 * std::f64::consts::PI)));
    let materials=geometry.regions.iter().filter(|r|r.relative_permeability>10.0).map(|r|wire::Material {
        region:r.name.clone(),bh_points_t_a_per_m:points.clone(),
        provenance:"Assumed low-carbon-steel fixture; explicit mu0-slope tail from2.2 to8T. No measured JBL material identification.".into(),
        assumed_extension_from_b_t:Some(2.2),
    }).collect();
    let physical = serde_json::from_value(
        serde_json::json!({"regions":geometry.regions,"windings":geometry.windings}),
    )?;
    let source=wire::Definition {id:"assumed-dual-gap".into(),driver_id:None,provenance:"Assumed two-magnet/two-coil component; no JBL geometry or measured material identification.".into(),geometry:physical,materials};
    let mut studies = Vec::new();
    for (id, material_model) in [
        ("motor-linear", wire::MaterialModel::RegionPermeability),
        ("motor-bh", wire::MaterialModel::DeclaredBhCurves),
    ] {
        studies.push(StudySpec {
            study: WorkbenchStudy {
                id: id.into(),
                kind: WorkbenchStudyKind::Motor,
                fidelity: FidelityLabel::Distributed,
                enabled: true,
            },
            inputs: Some(StudyInputs::MotorField {
                study: wire::Study {
                    motor_id: source.id.clone(),
                    material_model,
                    bias_current_a: [0.0; 2],
                    domain: wire::Domain {
                        outer_radius_m: geometry.outer_radius_m,
                        axial_domain_m: geometry.axial_domain_m,
                    },
                    resolution: wire::Resolution {
                        maximum_cell_size_m: 0.004,
                        subdivisions_per_strip: 4,
                        maximum_nodes: 100000,
                        quadrature_order: 4,
                        maximum_quadrature_states: 4000000,
                    },
                    config: wire::SolverConfig {
                        continuation_steps: 8,
                        maximum_iterations: 60,
                        maximum_backtracks: 20,
                        exterior_grading_length_m: Some(0.01),
                        bias_initialization_subdivisions: Some(2),
                    },
                },
            }),
        });
    }
    let document = ProjectDocument {
        schema_version: 2,
        name: "Shared motor: linear and declared B-H".into(),
        product: SpeakerProduct {
            motors: vec![source],
            passive_circuit: None,
            cabinet: None,
            drivers: vec![],
            chambers: vec![],
            ports: vec![],
        },
        studies,
        imports: vec![],
    };
    document.validate()?;
    Ok(document)
}
