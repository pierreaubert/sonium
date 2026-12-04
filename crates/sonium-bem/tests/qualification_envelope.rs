//! Phase C1 BEM qualification envelope (muse-20261031.md, P0-3).
//!
//! Executable form of the qualification campaign published in this
//! crate's README ("Qualified regime"). Every bound below was set
//! from measurements produced by
//! `examples/bem_qualification_probe.rs` on 2026-10-31 and is
//! stated with its measured worst case; the probe prints the same
//! quantities so the envelope can be regenerated. Covered:
//!
//! * Dense Burton--Miller sweep *through* the four sphere interior
//!   eigenfrequencies below `ka = 5` (bracketing samples, not only
//!   the eigenvalues pinned in `fictitious_frequency_sweep.rs`):
//!   the surface error at each eigenfrequency stays within the
//!   envelope of its bracketing neighbours -- no spike.
//! * Matrix conditioning vs `ka`: the plain formulation's smallest
//!   singular value collapses near the (mesh-shifted) interior
//!   Dirichlet eigenfrequencies `ka = pi` and `ka = 4.4934`, while
//!   Burton--Miller stays flat; at low `ka` the production
//!   coupling caps `|beta|` at the characteristic length, so
//!   Burton--Miller cond2 stays at 7.2 at `ka = 0.01` (679 for
//!   the unbounded textbook `i/k` coupling), with `sigma_min`
//!   bounded away from zero.
//! * A non-spherical body (cube) swept through its interior
//!   Dirichlet eigenfrequencies: Burton--Miller QoI error against
//!   a refined-mesh Burton--Miller reference is flat, while the
//!   plain formulation shows the demonstrated fictitious-frequency
//!   spike (asserted here, on the geometry where it is visible in
//!   the solution rather than only in the conditioning).
//! * Thin-gap near-singular quadrature: production pair integrals
//!   against composite overkill quadrature down to `gap/h = 0.02`,
//!   and near-surface field evaluation against an
//!   element-subdivided reference down to `distance/h = 0.01`
//!   (the evaluator regression this campaign found and fixed in
//!   `postprocess/pressure.rs`), plus the two-sphere gap-midpoint
//!   pressure that the defect corrupted.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_bem::build_transmission_tbem_system_from_xem;
use sonium_bem::core::assembly::build_tbem_system_with_beta;
use sonium_bem::core::bem_solver::BemPreconditioner;
use sonium_bem::core::integration::regular::{
    regular_integration, regular_integration_fixed_order,
};
use sonium_bem::core::mesh::{
    compute_element_area, compute_element_center, compute_element_normal, generate_icosphere_mesh,
};
use sonium_bem::core::postprocess::compute_single_layer_field;
use sonium_bem::core::solver::solve_incident_transmission;
use sonium_bem::core::types::{
    BasisOrder, BoundaryCondition, Element, ElementProperty, ElementType, IntegrationResult, Mesh,
};
use sonium_bem::core::{
    AssemblyMethod, AxisymmetricRigidSphere, BemProblem, BemSolution, BemSolver,
    BoundaryConditionType, IncidentField, PhysicsParams, SolverMethod,
};
use sonium_solvers::dense::DenseMatrix;
use sonium_wave::analytical::{
    FluidSphereTransmission3d, impedance_sphere_scattering_3d, soft_sphere_scattering_3d,
    sphere_scattering_3d,
};
use sonium_xem::AcousticMedium;
use std::f64::consts::PI;

const RADIUS_M: f64 = 0.2;
const SPEED_M_PER_S: f64 = 343.0;
const DENSITY_KG_PER_M3: f64 = 1.21;
const SPHERE_EIGEN_KA: [f64; 4] = [2.0816, PI, 3.342, 4.4934];

fn frequency_for_ka(ka: f64) -> f64 {
    ka * SPEED_M_PER_S / (2.0 * PI * RADIUS_M)
}

fn sphere_problem(ka: f64, subdivisions: usize, use_burton_miller: bool) -> BemProblem {
    let mut problem = BemProblem::try_rigid_sphere_scattering(
        RADIUS_M,
        frequency_for_ka(ka),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
    )
    .expect("sphere admission")
    .with_incident_field(IncidentField::plane_wave([0.0, 0.0, 1.0], 1.0))
    .with_burton_miller(use_burton_miller);
    problem.mesh = generate_icosphere_mesh(RADIUS_M, subdivisions);
    problem
}

fn solve(problem: &BemProblem) -> BemSolution {
    BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_solver_method(SolverMethod::Direct)
        .with_max_iterations(500)
        .with_tolerance(1.0e-10)
        .solve(problem)
        .expect("production solve")
}

fn surface_mie_error(solution: &BemSolution) -> f64 {
    let thetas: Vec<f64> = solution
        .elements
        .iter()
        .map(|element| {
            let center = element.center;
            let r = (center[0] * center[0] + center[1] * center[1] + center[2] * center[2])
                .sqrt()
                .max(1.0e-12);
            (center[2] / r).clamp(-1.0, 1.0).acos()
        })
        .collect();
    let mie = sphere_scattering_3d(
        solution.physics.wave_number,
        RADIUS_M,
        60,
        vec![RADIUS_M],
        thetas,
    );
    let mut error_sq = 0.0;
    let mut reference_sq = 0.0;
    for (index, pressure) in solution.surface_pressure.iter().enumerate() {
        let reference = mie.pressure[index];
        error_sq += (pressure - reference).norm_sqr();
        reference_sq += reference.norm_sqr();
    }
    (error_sq / reference_sq.max(1.0e-24)).sqrt()
}

/// Dense sweep through each eigenfrequency on one fixed mesh.
///
/// Measured (probe `sphere-sweep`, subdiv-3): Burton--Miller
/// surface error varies smoothly from 4.7e-3 at `ka = 1.98` to
/// 1.15e-2 at `ka = 4.59`; at every eigenfrequency it sits between
/// its bracketing neighbours (ratio <= 1.02). The asserted
/// contract: error at the eigenfrequency <= 1.6x the worse
/// bracketing sample and <= 2.0e-2 absolute.
#[test]
fn burton_miller_surface_error_has_no_spike_through_eigenfrequencies() {
    for eigen in SPHERE_EIGEN_KA {
        let mut errors = Vec::new();
        for offset in [-0.1_f64, 0.0, 0.1] {
            let solution = solve(&sphere_problem(eigen + offset, 3, true));
            errors.push(surface_mie_error(&solution));
        }
        let (below, at, above) = (errors[0], errors[1], errors[2]);
        assert!(
            at <= 2.0e-2,
            "ka={eigen:.4}: Burton-Miller surface error {at:.3e} exceeds envelope 2.0e-2"
        );
        assert!(
            at <= 1.6 * below.max(above),
            "ka={eigen:.4}: Burton-Miller surface error {at:.3e} spikes over \
             bracketing samples {below:.3e}/{above:.3e}"
        );
    }
}

/// LU factorization with partial pivoting (test-local, for the
/// conditioning estimates below).
struct Lu {
    factors: Vec<Complex64>,
    pivot: Vec<usize>,
    n: usize,
}

impl Lu {
    fn factor(matrix: &DenseMatrix<Complex64>) -> Self {
        let n = matrix.nrows();
        let mut factors = vec![Complex64::new(0.0, 0.0); n * n];
        for i in 0..n {
            for j in 0..n {
                factors[i * n + j] = matrix[[i, j]];
            }
        }
        let mut pivot: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut best = col;
            let mut best_norm = factors[pivot[col] * n + col].norm();
            for row in (col + 1)..n {
                let candidate = factors[pivot[row] * n + col].norm();
                if candidate > best_norm {
                    best_norm = candidate;
                    best = row;
                }
            }
            pivot.swap(col, best);
            let pivot_row = pivot[col];
            let diag = factors[pivot_row * n + col];
            for &target_row in pivot.iter().skip(col + 1) {
                let factor = factors[target_row * n + col] / diag;
                factors[target_row * n + col] = factor;
                for k in (col + 1)..n {
                    let value = factors[pivot_row * n + k] * factor;
                    factors[target_row * n + k] -= value;
                }
            }
        }
        Self { factors, pivot, n }
    }

    fn solve(&self, rhs: &[Complex64]) -> Vec<Complex64> {
        let n = self.n;
        let mut y = vec![Complex64::new(0.0, 0.0); n];
        for i in 0..n {
            let mut sum = rhs[self.pivot[i]];
            for (j, yj) in y.iter().enumerate().take(i) {
                sum -= self.factors[self.pivot[i] * n + j] * yj;
            }
            y[i] = sum;
        }
        let mut x = vec![Complex64::new(0.0, 0.0); n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                sum -= self.factors[self.pivot[i] * n + j] * xj;
            }
            x[i] = sum / self.factors[self.pivot[i] * n + i];
        }
        x
    }
}

fn norm2(vector: &[Complex64]) -> f64 {
    vector.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// Estimate (sigma_max, sigma_min) by power / inverse iteration.
fn singular_value_extremes(matrix: &DenseMatrix<Complex64>) -> (f64, f64) {
    let n = matrix.nrows();
    let start: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(1.0 + 0.01 * (i as f64), 0.3 - 0.001 * (i as f64)))
        .collect();
    let scale = norm2(&start);
    let mut x: Vec<Complex64> = start.iter().map(|v| v / scale).collect();
    let mut sigma_max = 0.0;
    for _ in 0..30 {
        let y: Vec<Complex64> = (0..n)
            .map(|i| (0..n).map(|j| matrix[[i, j]] * x[j]).sum())
            .collect();
        sigma_max = norm2(&y);
        let z: Vec<Complex64> = (0..n)
            .map(|j| (0..n).map(|i| matrix[[i, j]].conj() * y[i]).sum())
            .collect();
        let nz = norm2(&z);
        x = z.iter().map(|v| v / nz).collect();
    }
    let lu = Lu::factor(matrix);
    let mut adjoint = DenseMatrix::<Complex64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            adjoint[[i, j]] = matrix[[j, i]].conj();
        }
    }
    let lu_adjoint = Lu::factor(&adjoint);
    let mut x: Vec<Complex64> = start.iter().map(|v| v / scale).collect();
    let mut lambda = 0.0;
    for _ in 0..30 {
        let y = lu_adjoint.solve(&x);
        let z = lu.solve(&y);
        lambda = x.iter().zip(z.iter()).map(|(a, b)| (a.conj() * b).re).sum();
        let nz = norm2(&z);
        x = z.iter().map(|v| v / nz).collect();
    }
    let sigma_min = if lambda > 0.0 {
        1.0 / lambda.sqrt()
    } else {
        0.0
    };
    (sigma_max, sigma_min)
}

fn sigma_min_at(mesh: &Mesh, ka: f64, use_burton_miller: bool) -> f64 {
    let physics = PhysicsParams::new(
        frequency_for_ka(ka),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
        false,
    );
    let beta = if use_burton_miller {
        // Production coupling: validated scale (capped at low ka).
        PhysicsParams::optimal_beta_scale(ka) * physics.burton_miller_beta()
    } else {
        Complex64::new(0.0, 0.0)
    };
    let system = build_tbem_system_with_beta(&mesh.elements, &mesh.nodes, &physics, beta);
    singular_value_extremes(&system.matrix).1
}

/// Conditioning signature of the fictitious frequencies.
///
/// Measured (probe `sphere-cond`, subdiv-2, production coupling
/// `optimal_beta_scale(ka) * i/k`): plain-formulation `sigma_min`
/// is 0.483 at `ka = 1.5` (baseline) but dips to 0.030 near
/// `ka = pi` and 0.010 near `ka = 4.4934` (discrete dips are
/// shifted slightly above the analytic eigenvalues, hence the
/// sampled windows), while Burton--Miller `sigma_min` stays in
/// [0.20, 0.25] through both windows. At low `ka` the capped
/// coupling keeps `sigma_min` at 0.94 and cond2 at 7.2 at
/// `ka = 0.01` (the unbounded textbook coupling measured
/// cond2 = 679 there before the cap).
#[test]
fn plain_formulation_loses_singular_value_at_dirichlet_eigenfrequencies() {
    let mesh = generate_icosphere_mesh(RADIUS_M, 2);

    let baseline = sigma_min_at(&mesh, 1.5, false);
    assert!(
        baseline >= 0.35,
        "plain sigma_min baseline at ka=1.5 unexpectedly low: {baseline:.3e}"
    );

    for (label, window) in [
        ("pi", [3.0616_f64, 3.1616, 3.2216]),
        ("4.4934", [4.4134_f64, 4.5734, 4.4934]),
    ] {
        let plain_min = window
            .iter()
            .map(|&ka| sigma_min_at(&mesh, ka, false))
            .fold(f64::INFINITY, f64::min);
        let bm_min = window
            .iter()
            .map(|&ka| sigma_min_at(&mesh, ka, true))
            .fold(f64::INFINITY, f64::min);
        assert!(
            plain_min <= 0.08,
            "ka~{label}: expected plain-formulation sigma_min collapse, got min {plain_min:.3e}"
        );
        assert!(
            bm_min >= 0.15,
            "ka~{label}: Burton-Miller sigma_min {bm_min:.3e} must stay clear of the dip"
        );
    }

    // Low-ka end: coupling growth must not become a near-nullspace.
    for ka in [0.01_f64, 0.1] {
        let bm = sigma_min_at(&mesh, ka, true);
        assert!(
            bm >= 0.5,
            "ka={ka}: Burton-Miller sigma_min {bm:.3e} degrades at low ka"
        );
    }
}

/// Project an icosphere onto a cube of side `side_m` (max-norm scaling).
fn cube_mesh(side_m: f64, subdivisions: usize) -> Mesh {
    let mut mesh = generate_icosphere_mesh(1.0, subdivisions);
    for node in &mut mesh.nodes {
        let max_coord = node.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
        for coord in node.iter_mut() {
            *coord *= (side_m / 2.0) / max_coord;
        }
    }
    let nodes = mesh.nodes.clone();
    for element in &mut mesh.elements {
        element.area = compute_element_area(&nodes, &element.connectivity, element.element_type);
        element.center = compute_element_center(&nodes, &element.connectivity);
        element.normal =
            compute_element_normal(&nodes, &element.connectivity, element.element_type);
        element.node_normals = vec![element.normal; element.connectivity.len()];
    }
    mesh
}

fn cube_qoi(solution: &BemSolution) -> Vec<Complex64> {
    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
    let directions = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [inv_sqrt3, inv_sqrt3, inv_sqrt3],
        [inv_sqrt2, -inv_sqrt2, 0.0],
    ];
    let mut values = Vec::new();
    for radius in [0.55_f64, 2.0] {
        for direction in directions {
            values.push(solution.evaluate_pressure(&[
                radius * direction[0],
                radius * direction[1],
                radius * direction[2],
            ]));
        }
    }
    values
}

fn qoi_relative_error(values: &[Complex64], reference: &[Complex64]) -> f64 {
    let mut err = 0.0;
    let mut ref_sq = 0.0;
    for (value, reference) in values.iter().zip(reference.iter()) {
        err += (value - reference).norm_sqr();
        ref_sq += reference.norm_sqr();
    }
    (err / ref_sq.max(1.0e-24)).sqrt()
}

/// Non-spherical body through its interior eigenfrequencies.
///
/// Interior Dirichlet eigenvalues of a cube: `kL/pi = sqrt(m)`,
/// `m = nx^2+ny^2+nz^2`, `ni >= 1`. At `sqrt(3)` the measured
/// (probe `cube-sweep`) plain-formulation QoI error against the
/// refined Burton--Miller reference spikes to 1.29e-1, against
/// 2.0e-2/2.4e-2 at `+-0.08` offsets and 1.4e-2 for
/// Burton--Miller at the eigenfrequency itself; at `sqrt(6)` the
/// same pattern measures 1.62e-1 vs 3.2e-2. Burton--Miller stays
/// within [1.2e-2, 3.4e-2] across the whole sweep (constant-panel
/// discretization error on a non-smooth body).
fn cube_sweep_rows(targets: &[f64]) -> Vec<(f64, bool, f64)> {
    let side_m = 0.4_f64;
    let mut rows = Vec::new();
    for &target in targets {
        for offset in [-0.08_f64, -0.02, 0.0, 0.02, 0.08] {
            let kl_over_pi = target + offset;
            let k = kl_over_pi * PI / side_m;
            let frequency_hz = k * SPEED_M_PER_S / (2.0 * PI);
            let problem = |mesh: Mesh, use_bm: bool| BemProblem {
                mesh,
                physics: PhysicsParams::new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3, false),
                incident_field: IncidentField::plane_wave([0.0, 0.0, 1.0], 1.0),
                bc_type: BoundaryConditionType::Rigid,
                use_burton_miller: use_bm,
            };
            let reference_qoi = cube_qoi(&solve(&problem(cube_mesh(side_m, 3), true)));
            for use_bm in [true, false] {
                let coarse = solve(&problem(cube_mesh(side_m, 2), use_bm));
                rows.push((
                    kl_over_pi,
                    use_bm,
                    qoi_relative_error(&cube_qoi(&coarse), &reference_qoi),
                ));
            }
        }
    }
    rows
}

fn assert_cube_envelope(rows: &[(f64, bool, f64)], target: f64, expect_plain_spike: bool) {
    let at = |kl: f64, bm: bool| -> f64 {
        rows.iter()
            .find(|(value, is_bm, _)| (*value - kl).abs() < 1e-9 && *is_bm == bm)
            .map(|(_, _, err)| *err)
            .expect("sweep row")
    };
    for offset in [-0.08_f64, -0.02, 0.0, 0.02, 0.08] {
        let bm_err = at(target + offset, true);
        assert!(
            bm_err <= 5.0e-2,
            "kL/pi={:.4}: Burton-Miller cube QoI error {bm_err:.3e} exceeds envelope 5.0e-2",
            target + offset
        );
    }
    let bm_eigen = at(target, true);
    let bm_bracket = at(target - 0.08, true).max(at(target + 0.08, true));
    assert!(
        bm_eigen <= 1.6 * bm_bracket,
        "kL/pi={target:.4}: Burton-Miller QoI error {bm_eigen:.3e} spikes over bracket {bm_bracket:.3e}"
    );
    // The plain formulation's fictitious-frequency failure mode is
    // asserted as a measured fact on this geometry, so a future
    // change that accidentally "fixes" it by changing the
    // formulation (or breaks Burton--Miller to match) is visible.
    let plain_eigen = at(target, false);
    let plain_bracket = at(target - 0.08, false).max(at(target + 0.08, false));
    if expect_plain_spike {
        assert!(
            plain_eigen >= 2.5 * plain_bracket && plain_eigen >= 2.5 * bm_eigen,
            "kL/pi={target:.4}: expected plain-formulation spike (eigen {plain_eigen:.3e}, \
             bracket {plain_bracket:.3e}, Burton-Miller {bm_eigen:.3e})"
        );
    } else {
        // The (2,2,1) mode at kL/pi = 3 is benign for this incident
        // direction/mesh in the measured sweep: plain tracks
        // Burton--Miller within the same discretization envelope.
        assert!(
            plain_eigen <= 5.0e-2 && plain_eigen <= 1.6 * plain_bracket,
            "kL/pi={target:.4}: expected benign plain behaviour (eigen {plain_eigen:.3e}, \
             bracket {plain_bracket:.3e}, Burton-Miller {bm_eigen:.3e})"
        );
    }
}

#[test]
fn cube_sweeps_through_three_interior_eigenfrequencies() {
    let rows = cube_sweep_rows(&[3.0_f64.sqrt(), 6.0_f64.sqrt(), 3.0]);
    assert_cube_envelope(&rows, 3.0_f64.sqrt(), true);
    assert_cube_envelope(&rows, 6.0_f64.sqrt(), true);
    assert_cube_envelope(&rows, 3.0, false);
}

fn triangle_coords(nodes: &[[f64; 3]; 3]) -> DenseMatrix<f64> {
    DenseMatrix::from_row_major_vec(
        3,
        3,
        nodes.iter().flat_map(|node| node.iter().copied()).collect(),
    )
}

/// Composite overkill quadrature: fixed-order kernel evaluations
/// summed over 4^depth subtriangles of the field element.
fn overkill_pair_integration(
    source_point: &[f64; 3],
    source_normal: &[f64; 3],
    triangle: &[[f64; 3]; 3],
    physics: &PhysicsParams,
    depth: usize,
) -> IntegrationResult {
    let mut total = IntegrationResult::default();
    let mut stack: Vec<([[f64; 3]; 3], usize)> = vec![(*triangle, depth)];
    while let Some((tri, remaining)) = stack.pop() {
        if remaining == 0 {
            let part = regular_integration_fixed_order(
                source_point,
                source_normal,
                &triangle_coords(&tri),
                ElementType::Tri3,
                physics,
                4,
            );
            total.g_integral += part.g_integral;
            total.dg_dn_integral += part.dg_dn_integral;
            total.dg_dnx_integral += part.dg_dnx_integral;
            total.d2g_dnxdny_integral += part.d2g_dnxdny_integral;
            continue;
        }
        let mid = |a: [f64; 3], b: [f64; 3]| {
            [
                0.5 * (a[0] + b[0]),
                0.5 * (a[1] + b[1]),
                0.5 * (a[2] + b[2]),
            ]
        };
        let m01 = mid(tri[0], tri[1]);
        let m12 = mid(tri[1], tri[2]);
        let m20 = mid(tri[2], tri[0]);
        stack.push(([tri[0], m01, m20], remaining - 1));
        stack.push(([m01, tri[1], m12], remaining - 1));
        stack.push(([m20, m12, tri[2]], remaining - 1));
        stack.push(([m01, m12, m20], remaining - 1));
    }
    total
}

/// Thin-gap pair quadrature vs overkill composite quadrature.
///
/// Measured (probe `thin-gap-pair`, `kh = 0.1` and `1.0`, aligned
/// and laterally offset facing panels): production
/// `regular_integration` relative error <= 8.4e-7 in every kernel
/// channel (single/double/adjoint/hypersingular) for all
/// `gap/h` down to 0.01. Assembly pair quadrature is not the
/// thin-gap bottleneck; near-surface *field evaluation* was (see
/// the next test).
#[test]
fn thin_gap_pair_quadrature_matches_overkill_composite() {
    let h = 0.04_f64;
    let triangle = [[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
    let coords = triangle_coords(&triangle);
    let area = 0.5 * h * h;
    let k = 1.0 / h; // kh = 1
    let physics = PhysicsParams::new(
        k * SPEED_M_PER_S / (2.0 * PI),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
        false,
    );
    let rel = |value: Complex64, reference: Complex64| {
        (value - reference).norm() / reference.norm().max(1.0e-14)
    };
    for gap_over_h in [1.0_f64, 0.25, 0.1, 0.02] {
        let gap = gap_over_h * h;
        for lateral in [0.0_f64, 0.5 * h] {
            let source_point = [h / 3.0 + lateral, h / 3.0, gap];
            let source_normal = [0.0, 0.0, -1.0];
            let depth = ((h / gap).log2().ceil() as i64 + 2).clamp(3, 8) as usize;
            let reference = overkill_pair_integration(
                &source_point,
                &source_normal,
                &triangle,
                &physics,
                depth,
            );
            // Reference self-convergence: one coarser composite
            // level must already agree, so the reference itself is
            // not the error source.
            let coarser = overkill_pair_integration(
                &source_point,
                &source_normal,
                &triangle,
                &physics,
                depth - 1,
            );
            let self_convergence = rel(coarser.d2g_dnxdny_integral, reference.d2g_dnxdny_integral);
            assert!(
                self_convergence <= 5.0e-6,
                "gap/h={gap_over_h}: overkill reference not self-converged ({self_convergence:.3e})"
            );
            let production = regular_integration(
                &source_point,
                &source_normal,
                &coords,
                ElementType::Tri3,
                area,
                &physics,
                None,
                0,
                false,
            );
            for (channel, value, reference) in [
                ("g", production.g_integral, reference.g_integral),
                ("dgdn", production.dg_dn_integral, reference.dg_dn_integral),
                (
                    "dgdnx",
                    production.dg_dnx_integral,
                    reference.dg_dnx_integral,
                ),
                (
                    "d2g",
                    production.d2g_dnxdny_integral,
                    reference.d2g_dnxdny_integral,
                ),
            ] {
                let error = rel(value, reference);
                assert!(
                    error <= 1.0e-5,
                    "gap/h={gap_over_h} lateral={lateral:.3} channel {channel}: \
                     pair quadrature error {error:.3e} exceeds 1.0e-5"
                );
            }
        }
    }
}

fn flat_triangle_element(nodes: &[[f64; 3]], connectivity: Vec<usize>, dof: usize) -> Element {
    let mut element = Element {
        connectivity,
        element_type: ElementType::Tri3,
        property: ElementProperty::Surface,
        normal: [0.0; 3],
        node_normals: vec![[0.0; 3]; 3],
        center: [0.0; 3],
        area: 0.0,
        boundary_condition: BoundaryCondition::Velocity(vec![Complex64::new(0.0, 0.0)]),
        group: 0,
        dof_addresses: vec![dof],
    };
    element.area = compute_element_area(nodes, &element.connectivity, ElementType::Tri3);
    element.center = compute_element_center(nodes, &element.connectivity);
    element.normal = compute_element_normal(nodes, &element.connectivity, ElementType::Tri3);
    element.node_normals = vec![element.normal; 3];
    element
}

fn subdivided_single_triangle(depth: usize) -> (Vec<Element>, Vec<[f64; 3]>) {
    let h = 0.04_f64;
    let root = [[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut elements: Vec<Element> = Vec::new();
    let mut stack: Vec<([[f64; 3]; 3], usize)> = vec![(root, depth)];
    while let Some((tri, remaining)) = stack.pop() {
        if remaining == 0 {
            let base = nodes.len();
            nodes.extend_from_slice(&tri);
            elements.push(flat_triangle_element(
                &nodes,
                vec![base, base + 1, base + 2],
                elements.len(),
            ));
            continue;
        }
        let mid = |a: [f64; 3], b: [f64; 3]| {
            [
                0.5 * (a[0] + b[0]),
                0.5 * (a[1] + b[1]),
                0.5 * (a[2] + b[2]),
            ]
        };
        let m01 = mid(tri[0], tri[1]);
        let m12 = mid(tri[1], tri[2]);
        let m20 = mid(tri[2], tri[0]);
        stack.push(([tri[0], m01, m20], remaining - 1));
        stack.push(([m01, tri[1], m12], remaining - 1));
        stack.push(([m20, m12, tri[2]], remaining - 1));
        stack.push(([m01, m12, m20], remaining - 1));
    }
    (elements, nodes)
}

/// Near-surface field-evaluation quadrature regression.
///
/// Before the Phase C1 fix, field evaluation used a fixed 7-point
/// rule per panel with no near-singular subdivision; measured
/// evaluator-only relative error (single triangle, unit density)
/// was 3.0e-2 at distance/h = 0.25, 2.1e-1 at 0.1 and 4.3 at
/// 0.01, which silently corrupted every near-surface/gap field
/// value. With reference-element subdivision the measured error
/// is <= 3.6e-7 at all distances. This test pins <= 1.0e-5.
#[test]
fn near_surface_field_evaluation_matches_subdivided_reference() {
    let h = 0.04_f64;
    let nodes = vec![[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
    let element = flat_triangle_element(&nodes, vec![0, 1, 2], 0);
    let (sub_elements, sub_nodes) = subdivided_single_triangle(6);
    let physics = PhysicsParams::new(
        5.0 * SPEED_M_PER_S / (2.0 * PI),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
        false,
    );
    for distance_over_h in [0.25_f64, 0.1, 0.01] {
        for lateral in [0.0_f64, 0.5 * h] {
            let point = [h / 3.0 + lateral, h / 3.0, distance_over_h * h];
            let production = compute_single_layer_field(
                &[point],
                std::slice::from_ref(&element),
                &nodes,
                &[Complex64::new(1.0, 0.0)],
                &physics,
                BasisOrder::Constant,
            )[0];
            let density = vec![Complex64::new(1.0, 0.0); sub_elements.len()];
            let reference = compute_single_layer_field(
                &[point],
                &sub_elements,
                &sub_nodes,
                &density,
                &physics,
                BasisOrder::Constant,
            )[0];
            let error = (production - reference).norm() / reference.norm().max(1.0e-14);
            assert!(
                error <= 1.0e-5,
                "distance/h={distance_over_h} lateral={lateral:.3}: near-surface \
                 field evaluation error {error:.3e} exceeds 1.0e-5"
            );
        }
    }
}

/// On-surface total-field evaluation returns the exterior trace.
///
/// The exterior limit of the total pressure on a boundary panel is
/// the solved surface trace itself, not a singular-integral
/// extrapolation. Element centres are exactly on the discrete
/// surface, and a shared node is the average of its adjacent
/// constant-panel traces.
#[test]
fn on_surface_total_field_returns_exterior_trace() {
    let solution = solve(&sphere_problem(1.0, 2, true));
    for (index, element) in solution.elements.iter().enumerate().take(16) {
        let evaluated = solution.evaluate_pressure(&element.center);
        let expected = solution.surface_pressure[index];
        assert!(
            (evaluated - expected).norm() <= 1.0e-10,
            "element {index}: on-surface evaluation {evaluated:?} != trace {expected:?}"
        );
        let checked = solution
            .evaluate_pressure_field_checked(std::slice::from_ref(&element.center))
            .expect("checked on-surface evaluation");
        assert!((checked[0].p_total - expected).norm() <= 1.0e-10);
    }

    let node = solution.nodes[0];
    let adjacent: Vec<Complex64> = solution
        .elements
        .iter()
        .enumerate()
        .filter(|(_, element)| element.connectivity.contains(&0))
        .map(|(index, _)| solution.surface_pressure[index])
        .collect();
    assert!(!adjacent.is_empty());
    let expected = adjacent.iter().sum::<Complex64>() / adjacent.len() as f64;
    let evaluated = solution.evaluate_pressure(&node);
    assert!(
        (evaluated - expected).norm() <= 1.0e-10,
        "shared node: on-surface evaluation {evaluated:?} != averaged trace {expected:?}"
    );
}

/// Two close rigid spheres: gap-midpoint pressure regression.
///
/// With the pre-fix evaluator the subdiv-2 solution's midpoint
/// pressure read 0.73 (gap/h = 0.1) and 0.50 (gap/h = 0.05)
/// against the composite-evaluation values 1.42/1.43 from the
/// *same* surface solution. The full two-sphere QoI error against
/// a subdiv-3 reference after the fix measures <= 3.2e-3 for
/// gap/h in [0.05, 1] (probe `thin-gap-system`), i.e. the gap
/// pressure concentration (~1.41-1.45x incident) is a property of
/// the solve, and this test pins its evaluated value.
#[test]
fn thin_gap_midpoint_pressure_is_not_evaluator_corrupted() {
    let base = generate_icosphere_mesh(RADIUS_M, 2);
    let mean_area = base.elements.iter().map(|e| e.area).sum::<f64>() / base.elements.len() as f64;
    let h = mean_area.sqrt();
    let translated = |shift: f64| -> Mesh {
        let mut mesh = base.clone();
        for node in &mut mesh.nodes {
            node[0] += shift;
        }
        for element in &mut mesh.elements {
            element.center[0] += shift;
        }
        mesh
    };
    for gap_over_h in [0.25_f64, 0.05] {
        let half_distance = RADIUS_M + gap_over_h * h / 2.0;
        let mut mesh = translated(-half_distance);
        let mut second = translated(half_distance);
        let node_offset = mesh.nodes.len();
        let dof_offset = mesh.elements.len();
        mesh.nodes.append(&mut second.nodes);
        for element in &mut second.elements {
            for index in &mut element.connectivity {
                *index += node_offset;
            }
            for dof in &mut element.dof_addresses {
                *dof += dof_offset;
            }
        }
        mesh.elements.append(&mut second.elements);
        mesh.num_boundary_nodes = mesh.nodes.len();
        mesh.num_boundary_elements = mesh.elements.len();
        mesh.external_node_numbers = (0..mesh.nodes.len() as i32).collect();
        mesh.external_element_numbers = (0..mesh.elements.len() as i32).collect();
        mesh.node_to_elements = Vec::new();

        let problem = BemProblem {
            mesh,
            physics: PhysicsParams::new(
                frequency_for_ka(1.0),
                SPEED_M_PER_S,
                DENSITY_KG_PER_M3,
                false,
            ),
            incident_field: IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0),
            bc_type: BoundaryConditionType::Rigid,
            use_burton_miller: true,
        };
        let solution = solve(&problem);
        let midpoint = solution.evaluate_pressure(&[0.0, 0.0, 0.0]);
        assert!(
            (midpoint.norm() - 1.42).abs() <= 0.08,
            "gap/h={gap_over_h}: midpoint |p| = {:.4} outside [1.34, 1.50] \
             (composite-evaluation reference 1.41-1.43)",
            midpoint.norm()
        );
    }
}

/// Compare the production Burton–Miller solve with the independent P1 Galerkin
/// reference on the archived cube pair, holding every facet and receiver fixed.
#[test]
fn fixed_gap_cube_pair_matches_independent_field_under_refinement() {
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Case {
        nodes: Vec<[f64; 3]>,
        connectivity: Vec<[usize; 3]>,
        eval_points: Vec<[f64; 3]>,
        frequency_hz: f64,
        incident_direction: [f64; 3],
    }
    let qualification = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("qualification");
    let read_case = |file: &str, key: &str| {
        let mut data: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(qualification.join(file)).unwrap())
                .unwrap();
        let row = data[key]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|r| r["name"] == "two_cubes_gap_h_0.10")
            .unwrap();
        row.take()
    };
    let case: Case = serde_json::from_value(read_case("rigid_cases.json", "cases")).unwrap();
    let row = read_case("bempp_rigid_cases_results.json", "rows");
    let pairs: Vec<[f64; 2]> =
        serde_json::from_value(row["bempp_refined_eval_total_pressure"].clone()).unwrap();
    let reference: Vec<_> = pairs
        .into_iter()
        .map(|[re, im]| Complex64::new(re, im))
        .collect();

    assert_eq!(case.eval_points.len(), 5);
    assert_eq!(reference.len(), case.eval_points.len());
    assert_eq!(case.eval_points[0], [0.0; 3]);
    let mut nodes = case.nodes;
    let mut triangles = case.connectivity;
    for level in 0..2 {
        if level == 1 {
            let mut midpoints = std::collections::HashMap::new();
            let mut midpoint = |a: usize, b: usize| {
                *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let point = std::array::from_fn(|i| (nodes[a][i] + nodes[b][i]) * 0.5);
                    nodes.push(point);
                    nodes.len() - 1
                })
            };
            triangles = triangles
                .iter()
                .flat_map(|&[a, b, c]| {
                    let (ab, bc, ca) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                    [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
                })
                .collect();
        }
        let elements = triangles
            .iter()
            .enumerate()
            .map(|(i, tri)| flat_triangle_element(&nodes, tri.to_vec(), i))
            .collect();
        let mesh = Mesh {
            elements,
            nodes: nodes.clone(),
            num_boundary_elements: triangles.len(),
            num_boundary_nodes: nodes.len(),
            external_element_numbers: (0..triangles.len() as i32).collect(),
            external_node_numbers: (0..nodes.len() as i32).collect(),
            num_evaluation_nodes: 0,
            num_evaluation_elements: 0,
            symmetry_planes: [0; 3],
            symmetry_coordinates: [0.0; 3],
            num_reflections: 0,
            node_to_elements: Vec::new(),
        };
        let problem = BemProblem {
            mesh,
            physics: PhysicsParams::new(case.frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3, false),
            incident_field: IncidentField::plane_wave(case.incident_direction, 1.0),
            bc_type: BoundaryConditionType::Rigid,
            use_burton_miller: true,
        };
        let solution = solve(&problem);
        let fields: Vec<_> = case
            .eval_points
            .iter()
            .map(|p| solution.evaluate_pressure(p))
            .collect();
        let error = qoi_relative_error(&fields, &reference);
        let midpoint_error = (fields[0] - reference[0]).norm() / reference[0].norm();
        // Coarse/fine observed errors against refined Galerkin: 3.4% / 1.0%
        // over all receivers, 5.8% / 1.7% at the midpoint alone.
        assert!(
            error < [0.045, 0.015][level],
            "level {level}: receiver L2 {error}"
        );
        assert!(
            midpoint_error < [0.07, 0.025][level],
            "level {level}: midpoint {midpoint_error}"
        );
    }
}

/// Standalone interior cavity: centre point source in a rigid
/// sphere. The analytic solution is radial,
/// `p(r) = (i k / 4 pi) [h0(k r) - h0'(k a)/j0'(k a) j0(k r)]`
/// under sonium's point-source normalization. Measured
/// (subdiv-3): surface error 3.7e-3–8.3e-3 and interior error
/// 7.6e-3–1.1e-2 across `ka = 0.8, 1.7, 2.6`, each roughly 4x
/// below subdiv-2.
#[test]
fn interior_rigid_cavity_matches_radial_solution() {
    fn j0(x: f64) -> Complex64 {
        Complex64::new(x.sin() / x, 0.0)
    }
    fn j0_prime(x: f64) -> Complex64 {
        Complex64::new((x * x.cos() - x.sin()) / (x * x), 0.0)
    }
    fn h0(x: f64) -> Complex64 {
        j0(x) + Complex64::new(0.0, -x.cos() / x)
    }
    fn h0_prime(x: f64) -> Complex64 {
        j0_prime(x) + Complex64::new(0.0, (x * x.sin() + x.cos()) / (x * x))
    }

    for ka in [0.8_f64, 1.7, 2.6] {
        let k = ka / RADIUS_M;
        let analytic = |r: f64| -> Complex64 {
            Complex64::new(0.0, k / (4.0 * PI))
                * (h0(k * r) - h0_prime(ka) / j0_prime(ka) * j0(k * r))
        };
        let problem = BemProblem {
            mesh: generate_icosphere_mesh(RADIUS_M, 3),
            physics: PhysicsParams::new(
                frequency_for_ka(ka),
                SPEED_M_PER_S,
                DENSITY_KG_PER_M3,
                true,
            ),
            incident_field: IncidentField::point_source([0.0, 0.0, 0.0], 1.0),
            bc_type: BoundaryConditionType::Rigid,
            use_burton_miller: false,
        };
        let solution = solve(&problem);
        let surface_ref = analytic(RADIUS_M);
        let surface_error = (solution
            .surface_pressure
            .iter()
            .map(|p| (p - surface_ref).norm_sqr())
            .sum::<f64>()
            / (solution.surface_pressure.len() as f64 * surface_ref.norm_sqr()))
        .sqrt();
        assert!(
            surface_error <= 1.2e-2,
            "interior ka={ka}: surface error {surface_error:.3e} exceeds 1.2e-2"
        );
        let mut err = 0.0;
        let mut ref_sq = 0.0;
        for r in [0.05_f64, 0.1, 0.15, 0.19] {
            for point in [[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r]] {
                let reference = analytic(r);
                err += (solution.evaluate_pressure(&point) - reference).norm_sqr();
                ref_sq += reference.norm_sqr();
            }
        }
        let interior_error = (err / ref_sq.max(1.0e-24)).sqrt();
        assert!(
            interior_error <= 1.6e-2,
            "interior ka={ka}: field error {interior_error:.3e} exceeds 1.6e-2"
        );
    }
}

/// Reduced axisymmetric path above the original `ka <= 5`
/// envelope. At `ka = 6` with 40 meridional points the measured
/// far-field L2 error against Mie is 9.6e-9 (spectral in angle).
/// The same auxiliary-source formulation is *not* qualified at
/// `ka = 8+`: measured far error 8.2e-2 at `ka = 8` and 8.6e-1 at
/// `ka = 10`, invariant to meridional count, source radius ratio
/// and azimuthal samples (probe `high-ka-axisymmetric`).
#[test]
fn axisymmetric_rigid_sphere_matches_mie_at_ka6() {
    let ka = 6.0_f64;
    let physics = PhysicsParams::try_new(
        frequency_for_ka(ka),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
        false,
    )
    .expect("checked physics");
    let problem =
        AxisymmetricRigidSphere::try_new(RADIUS_M, 40, 0.65, 64, physics).expect("axisymmetric");
    let solution = problem
        .solve(Complex64::new(1.0, 0.0), 1.0e-10)
        .expect("axisymmetric solve");
    let angles: Vec<f64> = (0..24)
        .map(|index| PI * (index as f64 + 0.5) / 24.0)
        .collect();
    let points: Vec<[f64; 2]> = angles
        .iter()
        .map(|theta| [2.4 * theta.sin(), 2.4 * theta.cos()])
        .collect();
    let actual = solution
        .evaluate_total_pressure(&points)
        .expect("axisymmetric evaluation");
    let reference = sphere_scattering_3d(ka / RADIUS_M, RADIUS_M, 100, vec![2.4], angles).pressure;
    let err: f64 = actual
        .iter()
        .zip(reference.iter())
        .map(|(a, r)| (a - r).norm_sqr())
        .sum();
    let ref_sq: f64 = reference.iter().map(|r| r.norm_sqr()).sum();
    let error = (err / ref_sq.max(1.0e-24)).sqrt();
    assert!(
        error <= 1.0e-6,
        "axisymmetric ka=6 far L2 Mie error {error:.3e} exceeds 1.0e-6"
    );
}

#[derive(Clone, Copy)]
enum SphereBc {
    Rigid,
    Soft,
    Impedance,
}

fn far_l2_mie_error(solution: &BemSolution, bc: SphereBc) -> f64 {
    let angles = [0.25_f64, 0.7, 1.15, 1.6, 2.05, 2.5, 2.9];
    let radius = 2.4_f64;
    let k = solution.physics.wave_number;
    let reference = match bc {
        SphereBc::Rigid => {
            sphere_scattering_3d(k, RADIUS_M, 80, vec![radius], angles.to_vec()).pressure
        }
        SphereBc::Soft => {
            soft_sphere_scattering_3d(k, RADIUS_M, 80, vec![radius], angles.to_vec()).pressure
        }
        SphereBc::Impedance => {
            impedance_sphere_scattering_3d(
                k,
                RADIUS_M,
                80,
                Complex64::new(1.0, 0.0),
                vec![radius],
                angles.to_vec(),
            )
            .pressure
        }
    };
    let mut err = 0.0;
    let mut ref_sq = 0.0;
    for (theta, reference) in angles.iter().zip(reference.iter()) {
        let actual = solution.evaluate_pressure(&[radius * theta.sin(), 0.0, radius * theta.cos()]);
        err += (actual - reference).norm_sqr();
        ref_sq += reference.norm_sqr();
    }
    (err / ref_sq.max(1.0e-24)).sqrt()
}

/// Compressed constant-panel backends at an interior
/// eigenfrequency and above the original `ka <= 5` envelope.
///
/// Measured (probe `extended-envelope`, subdiv-3): far L2 error
/// 5.7e-4 for every backend at `ka = pi`, 1.21e-2 at `ka = 6`
/// (mesh-resolution growth, again shared by all backends).
#[test]
fn compressed_backends_match_mie_at_pi_and_ka6() {
    for (ka, bound) in [(PI, 2.0e-3), (6.0_f64, 3.0e-2)] {
        let problem = sphere_problem(ka, 3, true);
        for method in [
            AssemblyMethod::Hmatrix,
            AssemblyMethod::Slfmm,
            AssemblyMethod::Mlfmm,
            AssemblyMethod::Auto,
        ] {
            let solution = BemSolver::new()
                .with_assembly_method(method)
                .with_solver_method(SolverMethod::Gmres)
                .with_preconditioner(BemPreconditioner::Jacobi)
                .with_max_iterations(500)
                .with_tolerance(1.0e-9)
                .solve(&problem)
                .unwrap_or_else(|error| panic!("{method:?} ka={ka}: {error}"));
            let error = far_l2_mie_error(&solution, SphereBc::Rigid);
            assert!(
                error <= bound,
                "{method:?} ka={ka:.4}: far L2 Mie error {error:.3e} exceeds {bound:.3e}"
            );
        }
    }
}

/// Continuous higher-order bases across and above the original
/// envelope. Measured far L2 errors (latitude 12x24 mesh):
/// quadratic 2.7e-3 at `ka = pi`, 1.6e-2 at `ka = 6`; linear
/// 3.8e-2 at `ka = pi` (266 DOFs). The same mesh is *not*
/// qualified at `ka = 10` for either basis (measured far error
/// > 1), which the README states explicitly.
#[test]
fn continuous_bases_match_mie_at_pi_and_ka6() {
    for (ka, linear_bound, quadratic_bound) in [(PI, 6.0e-2, 6.0e-3), (6.0_f64, 1.0e-1, 3.0e-2)] {
        let problem = BemProblem::try_rigid_sphere_scattering_custom(
            RADIUS_M,
            frequency_for_ka(ka),
            SPEED_M_PER_S,
            DENSITY_KG_PER_M3,
            12,
            24,
        )
        .expect("latitude sphere admission")
        .with_incident_field(IncidentField::plane_wave([0.0, 0.0, 1.0], 1.0));
        let linear = BemSolver::new()
            .with_continuous_linear()
            .solve(&problem)
            .expect("continuous-linear solve");
        let linear_error = far_l2_mie_error(&linear, SphereBc::Rigid);
        assert!(
            linear_error <= linear_bound,
            "linear ka={ka:.4}: far L2 Mie error {linear_error:.3e} exceeds {linear_bound:.3e}"
        );
        let quadratic = BemSolver::new()
            .with_continuous_quadratic()
            .solve(&problem)
            .expect("continuous-quadratic solve");
        let quadratic_error = far_l2_mie_error(&quadratic, SphereBc::Rigid);
        assert!(
            quadratic_error <= quadratic_bound,
            "quadratic ka={ka:.4}: far L2 Mie error {quadratic_error:.3e} exceeds {quadratic_bound:.3e}"
        );
    }
}

/// Soft and matched-impedance spheres (subdiv-2). Measured far L2
/// errors: soft 1.6e-3 (ka=1), 3.3e-3 (pi); impedance 1.1e-3,
/// 1.1e-2. `ka = 2.0816` is an interior Neumann eigenfrequency,
/// the irregular family for the soft (Dirichlet) problem.
#[test]
fn soft_and_impedance_spheres_match_mie() {
    for ka in [1.0_f64, 2.0816, PI] {
        let mut soft = sphere_problem(ka, 2, false);
        soft.bc_type = BoundaryConditionType::Soft;
        let soft_solution = BemSolver::new()
            .with_tolerance(1.0e-10)
            .solve(&soft)
            .expect("soft sphere solve");
        let soft_error = far_l2_mie_error(&soft_solution, SphereBc::Soft);
        assert!(
            soft_error <= 8.0e-3,
            "soft ka={ka:.4}: far L2 Mie error {soft_error:.3e} exceeds 8.0e-3"
        );

        let mut impedance = sphere_problem(ka, 2, true);
        impedance.bc_type = BoundaryConditionType::Impedance;
        let impedance_solution = BemSolver::new()
            .with_tolerance(1.0e-10)
            .solve(&impedance)
            .expect("impedance sphere solve");
        let impedance_error = far_l2_mie_error(&impedance_solution, SphereBc::Impedance);
        assert!(
            impedance_error <= 2.5e-2,
            "impedance ka={ka:.4}: far L2 Mie error {impedance_error:.3e} exceeds 2.5e-2"
        );
    }
}

/// Penetrable (transmission) sphere: interface traces and exterior
/// field against the fluid-sphere Mie series at two frequencies.
/// The existing `penetrable_sphere_mie_convergence` gate pins
/// `ka = 1` under refinement; this pins the trace-level envelope
/// at subdiv-2 for `ka = 0.75` and `ka = 2`. Measured trace
/// errors: pressure/velocity 9.0e-3/2.3e-2 at `ka = 0.75` and
/// 6.7e-2/6.7e-2 at `ka = 2` (constant-panel centroid traces).
#[test]
fn transmission_sphere_traces_and_exterior_match_mie() {
    for (exterior_ka, trace_bound) in [(0.75_f64, 3.0e-2), (2.0_f64, 8.0e-2)] {
        let frequency_hz = frequency_for_ka(exterior_ka);
        let mesh = generate_icosphere_mesh(RADIUS_M, 2);
        let exterior = AcousticMedium::try_new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3)
            .expect("exterior medium");
        let interior = AcousticMedium::try_new(frequency_hz, 240.0, 2.4).expect("interior medium");
        let system = build_transmission_tbem_system_from_xem(
            &mesh.elements,
            &mesh.nodes,
            exterior,
            interior,
        )
        .expect("transmission assembly");
        let incident = IncidentField::plane_wave_z();
        let solution =
            solve_incident_transmission(&system, &incident, 1.0e-9).expect("transmission solve");
        assert!(solution.relative_residual <= 1.0e-9);

        let mie = FluidSphereTransmission3d::try_new(
            RADIUS_M,
            exterior_ka / RADIUS_M,
            2.0 * PI * frequency_hz / 240.0,
            DENSITY_KG_PER_M3,
            2.4,
            48,
        )
        .expect("fluid-sphere Mie reference");

        let theta_of = |element: &Element| {
            let radius =
                (element.center[0].powi(2) + element.center[1].powi(2) + element.center[2].powi(2))
                    .sqrt();
            (element.center[2] / radius).clamp(-1.0, 1.0).acos()
        };
        let trace_error = |actual: &[Complex64], reference: Vec<Complex64>| -> f64 {
            let err: f64 = actual
                .iter()
                .zip(reference.iter())
                .map(|(a, r)| (a - r).norm_sqr())
                .sum();
            let ref_sq: f64 = reference.iter().map(|r| r.norm_sqr()).sum();
            (err / ref_sq.max(1.0e-24)).sqrt()
        };
        let pressure_reference: Vec<Complex64> = mesh
            .elements
            .iter()
            .map(|element| {
                mie.interface_pressure(theta_of(element))
                    .expect("Mie pressure")
            })
            .collect();
        let omega = 2.0 * PI * frequency_hz;
        let velocity_reference: Vec<Complex64> = mesh
            .elements
            .iter()
            .map(|element| {
                mie.interface_normal_velocity(theta_of(element), omega)
                    .expect("Mie velocity")
            })
            .collect();
        let pressure_error = trace_error(solution.first_trace(), pressure_reference);
        let velocity_error = trace_error(solution.second_trace(), velocity_reference);
        eprintln!(
            "transmission ka={exterior_ka}: pressure trace {pressure_error:.3e}, velocity trace {velocity_error:.3e}"
        );
        assert!(
            pressure_error <= trace_bound,
            "ka={exterior_ka}: interface pressure trace error {pressure_error:.3e} exceeds {trace_bound:.3e}"
        );
        assert!(
            velocity_error <= trace_bound,
            "ka={exterior_ka}: interface velocity trace error {velocity_error:.3e} exceeds {trace_bound:.3e}"
        );

        let angles = [0.2_f64, 0.9, 1.6, 2.4, 2.8];
        let points: Vec<[f64; 3]> = angles
            .iter()
            .map(|theta| [theta.sin(), 0.0, theta.cos()])
            .collect();
        let fields = solution
            .evaluate_exterior_field_checked(&system, &points, &incident)
            .expect("transmission exterior field");
        let mut err = 0.0;
        let mut ref_sq = 0.0;
        for (field, theta) in fields.iter().zip(angles.iter()) {
            let reference = mie.exterior_pressure(1.0, *theta).expect("Mie exterior");
            err += (field.p_total - reference).norm_sqr();
            ref_sq += reference.norm_sqr();
        }
        let exterior_error = (err / ref_sq.max(1.0e-24)).sqrt();
        eprintln!("transmission ka={exterior_ka}: exterior field {exterior_error:.3e}");
        assert!(
            exterior_error <= 2.0e-2,
            "ka={exterior_ka}: exterior field error {exterior_error:.3e} exceeds 2.0e-2"
        );
    }
}
