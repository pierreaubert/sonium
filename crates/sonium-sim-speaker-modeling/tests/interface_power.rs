//! Independent boundary-quadrature check of RMS load work and power closure.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::{
    CoupledFrequencyContinuation, CoupledIterativeConfig, CoupledPreconditioner,
};
use sonium_sim_speaker_modeling::axisymmetric_linear::{
    AxisymmetricLinearConfig, AxisymmetricLinearModel, STRUCTURAL_ACOUSTIC_INTERFACE,
};

#[test]
fn signed_interface_work_matches_independent_surface_quadrature_and_closes_the_loaded_state() {
    let config = AxisymmetricLinearConfig {
        magnetic_radial_cells: 8,
        magnetic_axial_cells: 8,
        structural_radial_cells: 6,
        structural_axial_cells: 1,
        acoustic_axial_cells: 3,
        iterative_solver: CoupledIterativeConfig {
            preconditioner: CoupledPreconditioner::Monolithic,
            relative_tolerance: 1e-8,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut model = AxisymmetricLinearModel::build(config).unwrap();
    model.install_interface_load().unwrap();
    for load in [
        Complex64::new(0.02, 0.01),
        Complex64::new(-0.01, 0.01),
        Complex64::new(0., 0.01),
    ] {
        let mut solver = CoupledFrequencyContinuation::new(
            &model.coupled_system,
            model.config.iterative_solver.clone(),
        )
        .unwrap();
        let solution = model
            .solve_with_continuation_and_load(100., Complex64::new(1., 0.), &mut solver, load)
            .unwrap();
        let mut integral = Complex64::default();
        let mut area = 0.;
        // Two-point Gauss integration is exact for r(s)v_z(s) on a P1 edge.
        // This evaluates geometry and solved nodal fields, not the assembled matrix.
        for edge in model
            .structural_mesh
            .boundaries
            .iter()
            .filter(|b| b.marker == STRUCTURAL_ACOUSTIC_INTERFACE)
        {
            let a = &model.structural_mesh.nodes[edge.nodes[0]];
            let b = &model.structural_mesh.nodes[edge.nodes[1]];
            let jacobian = (b.x - a.x).hypot(b.y - a.y) / 2.;
            for xi in [-1. / 3_f64.sqrt(), 1. / 3_f64.sqrt()] {
                let n = [(1. - xi) / 2., (1. + xi) / 2.];
                let radius = n[0] * a.x + n[1] * b.x;
                let velocity = n[0] * solution.velocity_rz_m_per_s[edge.nodes[0]][1]
                    + n[1] * solution.velocity_rz_m_per_s[edge.nodes[1]][1];
                let weight = std::f64::consts::TAU * radius * jacobian;
                area += weight;
                integral += weight * velocity;
            }
        }
        let expected = load.re * (integral / area).norm_sqr();
        assert!(
            (solution.power.interface_load_work_w - expected).abs()
                < 1e-12 * expected.abs().max(1e-15)
        );
        // Reconstruct compact force-work directly from the original COO coupling
        // entries; this catches conjugation, sign and velocity-projection errors.
        let coupling = &model.coupled_system.coupling;
        let mut complex_work = Complex64::default();
        for k in 0..coupling.nnz() {
            let dof = coupling.cols[k];
            let pressure = solution.pressure_rms_pa[coupling.rows[k]];
            let velocity = solution.velocity_rz_m_per_s[dof / 2][dof % 2];
            complex_work -= coupling.values[k] * pressure * velocity.conj();
        }
        let observed = model.compact_fluid_complex_work_w(&solution);
        assert!((observed - complex_work).norm() < 1e-12 * complex_work.norm().max(1e-12));
        assert!((observed.re - solution.power.acoustic_loss_w).abs() < 1e-14);
        let independent_residual = solution.power.input_w
            - solution.power.copper_loss_w
            - solution.power.mechanical_loss_w
            - solution.power.acoustic_loss_w
            - expected;
        assert!((independent_residual - solution.power.residual_w).abs() < 1e-14);
        assert!(independent_residual.abs() < 1e-8 + 1e-6 * solution.power.input_w.abs());
        let qa = model.audit_sweep(&[solution]).unwrap();
        assert!(qa.passes(1e-7, 1e-6));
    }
}
