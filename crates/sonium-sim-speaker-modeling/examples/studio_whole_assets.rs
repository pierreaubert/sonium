//! Reproducible synthetic inputs for exercising every Studio whole-speaker asset role.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::calibration::MeasuredImpedancePoint;
use sonium_sim_speaker_modeling::motor_extraction::{
    ExtractionConfig, MotorCompletionInput, MotorGeometry,
};
use sonium_sim_speaker_modeling::port_flow::coupled::PortFlowFieldSnapshot;
use sonium_sim_speaker_modeling::{
    AcousticMedium, CalibrationTolerances, DriverCalibrationData, DriverModel, SpeakerDriverStudy,
};
use sonium_sim_speaker_modeling::{PortNoiseInput, PortNoiseMethod, PortNoiseSpec};
use std::{error::Error, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let output = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("usage: studio_whole_assets OUTPUT_DIRECTORY")?,
    );
    std::fs::create_dir(&output)?;
    let write = |name: &str, value: &serde_json::Value| {
        std::fs::write(output.join(name), serde_json::to_vec_pretty(value)?)
    };
    let model = DriverModel::from_study(&SpeakerDriverStudy::detailed_frequency_domain_driver())?;
    let data = DriverCalibrationData {
        impedance: model
            .electrical_impedance
            .iter()
            .map(|p| MeasuredImpedancePoint {
                frequency_hz: p.frequency_hz,
                real_ohm: p.real,
                imaginary_ohm: p.imaginary,
            })
            .collect(),
        ..Default::default()
    };
    write("driver.json", &serde_json::to_value(model)?)?;
    write("fixture.json", &serde_json::to_value(data)?)?;
    write(
        "tolerances.json",
        &serde_json::to_value(CalibrationTolerances::default())?,
    )?;
    let motor = MotorCompletionInput {
        schema_version: 1,
        geometry: serde_json::from_str::<MotorGeometry>(include_str!(
            "motor_extraction_reference.json"
        ))?,
        extraction: ExtractionConfig {
            // A deliberately small illustrative motor grid, not mesh qualification.
            n_displacement_steps: 1,
            mesh_resolution: 2,
            x_max: 0.001,
            le_frequencies: vec![100., 250.],
            max_current_refinement_levels: 0,
            ..Default::default()
        },
    };
    write("motor.json", &serde_json::to_value(motor)?)?;
    let mesh = sonium_fem::mesh::unit_cube_tetrahedra(1);
    let snapshots = (0..64)
        .map(|i| {
            // Synthetic uniform field used by the original M4 handoff test. It is
            // neither a resolved port-flow trajectory nor measured port noise.
            let v = (std::f64::consts::TAU * 100. * i as f64 / 6400.).cos();
            PortFlowFieldSnapshot {
                time_s: (i + 1) as f64 / 6400.,
                velocity_dofs_m_per_s: (0..mesh.num_nodes()).flat_map(|_| [v, 0., 0.]).collect(),
                pressure_dofs_pa: vec![0.; mesh.num_nodes()],
            }
        })
        .collect();
    let noise = PortNoiseInput {
        schema_version: 1,
        mesh,
        snapshots,
        velocity_polynomial_degree: 1,
        pressure_polynomial_degree: 1,
        medium: AcousticMedium::standard_air(),
        specification: PortNoiseSpec {
            method: PortNoiseMethod::CompactLighthill,
            frequencies_hz: vec![200.],
            characteristic_source_length_m: 0.01,
            ..Default::default()
        },
    };
    write("noise.json", &serde_json::to_value(noise)?)?;
    write(
        "provenance.json",
        &serde_json::json!({"origin":"synthetic migration fixtures","calibration":"model-self-correlation; not independent measurement","motor":"original example geometry; unqualified small extraction grid","port_noise":"original synthetic M4 uniform-field handoff; not measured or resolved port flow"}),
    )?;
    Ok(())
}
