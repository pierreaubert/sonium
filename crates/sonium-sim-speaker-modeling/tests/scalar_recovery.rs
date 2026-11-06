//! Bounded recovery preserves strict original equations after deliberately insufficient Krylov work.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::CoupledIterativeConfig;
use sonium_sim_speaker_modeling::axisymmetric_linear::{
    AxisymmetricLinearConfig, AxisymmetricLinearModel,
};

fn model(tolerance: f64) -> AxisymmetricLinearModel {
    AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        structural_radial_cells: 6,
        structural_axial_cells: 2,
        iterative_solver: CoupledIterativeConfig {
            max_restarts: 1,
            restart: 1,
            relative_tolerance: tolerance,
            ..CoupledIterativeConfig::default()
        },
        ..AxisymmetricLinearConfig::default()
    })
    .unwrap()
}
#[test]
fn insufficient_krylov_work_recovers_original_state_without_loosening_tolerance() {
    let model = model(1e-8);
    let voltage = Complex64::new(1., 0.);
    let solution = model.solve_frequency(175., voltage).unwrap();
    let original = solution
        .recovery
        .as_ref()
        .expect("deliberately insufficient Krylov work must be retained");
    assert_eq!(original["acceptance_tolerance"], 1e-8);
    assert!(original["accepted_relative_residual"].as_f64().unwrap() <= 1e-8);
    assert_eq!(
        original["matrix"]["rows"].as_u64().unwrap() as usize,
        original["x"].as_array().unwrap().len()
    );
    assert!(solution.solver.converged);
    let reference = model
        .solve_frequency_direct_reference(175., voltage)
        .unwrap();
    assert!(
        (solution.current_rms_a - reference.current_rms_a).norm() / reference.current_rms_a.norm()
            < 1e-7
    );
}
#[test]
fn an_unattainable_original_gate_remains_a_failure() {
    assert!(
        model(1e-30)
            .solve_frequency(175., Complex64::new(1., 0.))
            .is_err()
    );
}
