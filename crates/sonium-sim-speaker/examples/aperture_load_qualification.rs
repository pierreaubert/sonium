//! Diagnose exterior load accuracy independently of field or network residuals.
//!
//! This illustrative two-aperture box is not an L150 geometry or measurement.
//! The JSON explicitly distinguishes algebraic checks from physical load gates.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_sim_speaker::{
    SolverConfig,
    aperture_exterior::ApertureExteriorOperator,
    mesh_gen::{refine_planar_surface_mesh, try_generate_loudspeaker_mesh},
    model::{
        CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
        SpeakerMaterialAssignment,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let diagnostic_beta = arguments.first().map(|s| s.parse::<f64>()).transpose()?;
    let maximum_level = arguments
        .get(1)
        .map(|s| s.parse::<u8>())
        .transpose()?
        .unwrap_or(2);
    if arguments.len() > 2 || maximum_level > 3 {
        return Err(
            "usage: aperture_load_qualification [positive_beta_scale [maximum_level_0_to_3]]"
                .into(),
        );
    }
    let model = LoudspeakerModel {
        cabinet: CabinetDimensions {
            width: 0.22,
            height: 0.40,
            depth: 0.28,
        },
        woofer: DriverConfig {
            radius: 0.065,
            x_offset: 0.0,
            y_offset: -0.08,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        tweeter: DriverConfig {
            radius: 0.013,
            x_offset: 0.0,
            y_offset: 0.10,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        additional_drivers: Vec::new(),
        product_design: None,
        separator: SeparatorConfig {
            y_position: 0.02,
            thickness: 0.018,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment::default(),
        simulation: SimulationConfig {
            freq_start: 120.0,
            freq_end: 120.0,
            freq_points: 1,
            speed_of_sound: 343.0,
            air_density: 1.21,
            max_mesh_frequency: Some(300.0),
        },
    };
    let base = try_generate_loudspeaker_mesh(&model)?;
    let mut records = Vec::new();
    // Fixed geometry separates panel discretization from aperture faceting.
    // The three beta values diagnose stabilization sensitivity without
    // changing any production default or accepting an active load.
    for beta in diagnostic_beta.map_or_else(|| vec![0.2, 1.0, 4.0], |b| vec![b]) {
        for level in 0..=maximum_level {
            let mesh = refine_planar_surface_mesh(&base, level, 20_000)?;
            let config = SolverConfig {
                beta_scale: beta,
                restart: 200,
                ..SolverConfig::default()
            };
            let operator = ApertureExteriorOperator::build(&model, &mesh, 120.0, &config, None)?;
            let load = operator.load();
            let values: Vec<Vec<_>> = load
                .impedance_pa_s_per_m3
                .iter()
                .map(|row| row.iter().map(|v| Complex64::new(v[0], v[1])).collect())
                .collect();
            let scale = values
                .iter()
                .flatten()
                .map(|z| z.norm())
                .fold(0.0_f64, f64::max);
            let defect = (values[0][1] - values[1][0]).norm() / scale;
            let hermitian_off = (values[0][1] + values[1][0].conj()) * 0.5;
            let a = values[0][0].re;
            let d = values[1][1].re;
            // Exact two-by-two Hermitian eigenvalue; detects dark active modes
            // even if one chosen drive happens to deliver positive work.
            let minimum_resistance_eigenvalue =
                0.5 * (a + d - ((a - d).powi(2) + 4.0 * hermitian_off.norm_sqr()).sqrt());
            let resistance_scale = a.abs().max(d.abs()).max(hermitian_off.norm());
            let reciprocal = defect <= 1e-6;
            let passive = minimum_resistance_eigenvalue >= -1e-10 * resistance_scale.max(1e-30);
            let passed = reciprocal && passive;
            records.push(json!({
                "beta_scale": beta, "mesh_subdivision_levels": level,
                "triangles": mesh.triangles.len(), "load": load,
                "reciprocity_relative_defect": defect,
                "minimum_hermitian_resistance_eigenvalue_pa_s_per_m3": minimum_resistance_eigenvalue,
                "reciprocity_gate": 1e-6,
                "strict_load_gate_passed": passed,
                "reciprocity_gate_passed": reciprocal,
                "resistance_passivity_gate_passed": passive,
                "resistance_passivity_relative_tolerance": 1e-10,
                "exact_residual_evaluations": operator.exact_residual_evaluations(),
            }));
        }
    }
    let qualified = records
        .iter()
        .any(|row| row["strict_load_gate_passed"] == true);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "fixture": "illustrative 0.22 x 0.40 x 0.28 m box, two planar apertures; not an L150",
            "frequency_hz": 120.0,
            "model": model,
            "amplitude_and_phase_convention": "RMS exp(+i omega t), impedance p_average / Q_outward",
            "physical_load_gate_passed_any_sample": qualified,
            "scope": "Boundary-load discretization diagnostic; no mesh convergence, angular or measured-speaker qualification",
            "records": records,
        }))?
    );
    Ok(())
}
