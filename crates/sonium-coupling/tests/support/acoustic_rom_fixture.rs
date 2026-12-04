use num_complex::Complex64;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::boundary::generic::{FemSystem, apply_neumann_complex};
use sonium_fem::mesh::Mesh;
use sonium_fem::physics::acoustics::pressure::{
    AcousticsAssemblerExt, build_acoustics_assembler_with_boundaries,
};
use sonium_solvers::sparse::TripletMatrix;
use sonium_solvers::{LinearSolveConfig, LinearSolverType, solve_complex};
use std::collections::HashMap;
pub(crate) const C0: f64 = 343.0;
pub(crate) const RHO: f64 = 1.204;
pub(crate) const DRIVE_VELOCITY: f64 = 1.0e-2;

#[derive(Debug, Default)]
pub(crate) struct RomQaMetrics {
    pub(crate) sealed_band_max_error: f64,
    pub(crate) sealed_adaptive_max_error: f64,
    pub(crate) quasi_static_error: f64,
    pub(crate) quasi_static_analytic_error: f64,
    pub(crate) coupled_peak_error: f64,
    pub(crate) coupled_curve_error: f64,
    pub(crate) coupled_off_peak_residual: f64,
    pub(crate) coupled_peak_residual: f64,
    pub(crate) damped_max_error: f64,
    pub(crate) benchmark_max_residual: f64,
    pub(crate) benchmark_speedup: f64,
}

pub(crate) fn solver_config() -> LinearSolveConfig {
    LinearSolveConfig {
        solver: LinearSolverType::GmresIlu,
        max_iterations: 2000,
        tolerance: 1e-9,
        restart: 100,
        exact_residual_check_interval: 0,
        verbosity: 0,
    }
}

/// Smooth tilted-cosine piston pattern (unit amplitude, ω-independent); the
/// Neumann RHS is `iωρ·v × pattern`.
pub(crate) fn drive_pattern(mesh: &Mesh, marker: i32) -> Vec<Complex64> {
    let n = mesh.num_nodes();
    let mut system = FemSystem::new(
        TripletMatrix::<Complex64>::new(n, n),
        vec![Complex64::new(0.0, 0.0); n],
    );
    apply_neumann_complex(&mut system, mesh, marker, &move |x, y, _| {
        let shape = (0.6 + 0.4 * (std::f64::consts::PI * x / 0.34).cos())
            * (0.6 + 0.4 * (std::f64::consts::PI * y / 0.22).cos());
        Complex64::new(shape, 0.0)
    });
    system.rhs
}

pub(crate) fn full_solve(
    mesh: &Mesh,
    boundary_tags: &[i32],
    k: Complex64,
    boundary_coeffs: &HashMap<usize, Complex64>,
    rhs: &[Complex64],
) -> Result<Vec<Complex64>, String> {
    let assembler =
        build_acoustics_assembler_with_boundaries(mesh, PolynomialDegree::P1, boundary_tags);
    let matrix = assembler.assemble_helmholtz(k, boundary_coeffs);
    let result =
        solve_complex(&matrix, rhs, &solver_config()).map_err(|e| format!("full solve: {e}"))?;
    if !result.converged {
        return Err(format!(
            "full solve did not converge (residual {:.3e})",
            result.residual
        ));
    }
    Ok(result.x)
}

pub(crate) fn relative_error(a: &[Complex64], b: &[Complex64]) -> f64 {
    let diff: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let denom: f64 = b.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    diff / denom
}

/// Vertex of the parabola through the three largest consecutive samples.
pub(crate) fn parabolic_peak(curve: &[(f64, f64)]) -> Option<f64> {
    let (idx, _) = curve
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.partial_cmp(&b.1.1).unwrap())?;
    if idx == 0 || idx + 1 >= curve.len() {
        return Some(curve[idx].0);
    }
    let (x0, y0) = curve[idx - 1];
    let (x1, y1) = curve[idx];
    let (x2, y2) = curve[idx + 1];
    let denom = (x0 - x1) * (x0 - x2) * (x1 - x2);
    if denom.abs() < 1e-30 {
        return Some(x1);
    }
    let a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom;
    let b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom;
    if a.abs() < 1e-30 {
        return Some(x1);
    }
    Some(-b / (2.0 * a))
}
