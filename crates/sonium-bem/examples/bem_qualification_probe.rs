//! BEM qualification-campaign probe (Phase C1 of muse-20261031.md).
//!
//! Prints CSV measurement sections used to (a) pin the bounds in
//! `tests/qualification_envelope.rs` and `tests/fictitious_frequency_sweep.rs`
//! and (b) fill the qualified-regime envelope in this crate's README.
//! This is measurement tooling, not a gate: it reports numbers and
//! never asserts. Run one section at a time:
//!
//! ```text
//! cargo run --release -p sonium-bem --example bem_qualification_probe -- <section>
//! ```
//!
//! Sections: `sphere-sweep`, `sphere-cond`, `low-ka`, `cube-sweep`,
//! `thin-gap-pair`, `thin-gap-system`, `export-crosscheck`.
//!
//! `export-crosscheck` writes the identical mesh/BC case consumed by
//! the independent Bempp-cl script in `qualification/` and prints the
//! sonium QoIs that script compares against.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_bem::build_transmission_tbem_system_from_xem;
use sonium_bem::core::assembly::{
    TbemQuadraturePolicy, build_tbem_system_with_beta, validate_tbem_quadrature,
};
use sonium_bem::core::bem_solver::BemPreconditioner;
use sonium_bem::core::integration::regular::{
    regular_integration, regular_integration_fixed_order,
};
use sonium_bem::core::integration::singular::{
    QuadratureParams, singular_integration_error_estimate,
};
use sonium_bem::core::mesh::{
    compute_element_area, compute_element_center, compute_element_normal, generate_icosphere_mesh,
};
use sonium_bem::core::postprocess::{compute_single_layer_field, compute_total_field};
use sonium_bem::core::solver::solve_incident_transmission;
use sonium_bem::core::types::{
    BasisOrder, BoundaryCondition, Element, ElementProperty, ElementType, Mesh,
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

/// Interior eigenfrequencies of the sphere in `ka` (Dirichlet value
/// zeros pi, 4.4934; Neumann derivative zeros 2.0816, 3.342).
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

fn max_far_mie_error(solution: &BemSolution) -> f64 {
    let eval_radius = (12.0 * RADIUS_M).max(RADIUS_M + 1.0);
    let angles = [0.3_f64, 1.0, 2.0, 2.8];
    let mie = sphere_scattering_3d(
        solution.physics.wave_number,
        RADIUS_M,
        60,
        vec![eval_radius],
        angles.to_vec(),
    );
    let mut worst = 0.0_f64;
    for (index, &theta) in angles.iter().enumerate() {
        let point = [eval_radius * theta.sin(), 0.0, eval_radius * theta.cos()];
        let pressure: Complex64 = solution.evaluate_pressure(&point);
        let reference = mie.pressure[index];
        worst = worst.max((pressure - reference).norm() / reference.norm().max(1.0e-12));
    }
    worst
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

fn solution_rms(solution: &BemSolution) -> f64 {
    let sum: f64 = solution.surface_pressure.iter().map(|p| p.norm_sqr()).sum();
    (sum / solution.surface_pressure.len().max(1) as f64).sqrt()
}

fn section_sphere_sweep() {
    println!("ka,formulation,far_mie_err,surface_mie_err,solution_rms");
    let offsets = [-0.1_f64, -0.03, -0.01, 0.0, 0.01, 0.03, 0.1];
    for eigen in SPHERE_EIGEN_KA {
        for offset in offsets {
            let ka = eigen + offset;
            let bm = solve(&sphere_problem(ka, 3, true));
            println!(
                "{ka:.4},burton-miller,{:.4e},{:.4e},{:.4e}",
                max_far_mie_error(&bm),
                surface_mie_error(&bm),
                solution_rms(&bm)
            );
            if offset.abs() <= 0.03 {
                let regular = solve(&sphere_problem(ka, 3, false));
                println!(
                    "{ka:.4},regular,{:.4e},{:.4e},{:.4e}",
                    max_far_mie_error(&regular),
                    surface_mie_error(&regular),
                    solution_rms(&regular)
                );
            }
        }
    }
}

fn section_low_ka() {
    println!("ka,formulation,far_mie_err,surface_mie_err,solution_rms");
    for ka in [0.01_f64, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0] {
        for use_bm in [true, false] {
            let solution = solve(&sphere_problem(ka, 2, use_bm));
            println!(
                "{ka:.2},{},{:.4e},{:.4e},{:.4e}",
                if use_bm { "burton-miller" } else { "regular" },
                max_far_mie_error(&solution),
                surface_mie_error(&solution),
                solution_rms(&solution)
            );
        }
    }
}

/// LU factorization with partial pivoting for the conditioning probe.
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

fn matvec(matrix: &DenseMatrix<Complex64>, vector: &[Complex64]) -> Vec<Complex64> {
    let n = matrix.nrows();
    (0..n)
        .map(|i| (0..n).map(|j| matrix[[i, j]] * vector[j]).sum())
        .collect()
}

fn matvec_adjoint(matrix: &DenseMatrix<Complex64>, vector: &[Complex64]) -> Vec<Complex64> {
    let n = matrix.nrows();
    (0..n)
        .map(|j| (0..n).map(|i| matrix[[i, j]].conj() * vector[i]).sum())
        .collect()
}

fn norm2(vector: &[Complex64]) -> f64 {
    vector.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// Estimate (sigma_max, sigma_min, cond2) by power/inverse iteration.
fn condition_estimate(matrix: &DenseMatrix<Complex64>) -> (f64, f64, f64) {
    let n = matrix.nrows();
    let start: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(1.0 + 0.01 * (i as f64), 0.3 - 0.001 * (i as f64)))
        .collect();
    let scale = norm2(&start);
    let mut x: Vec<Complex64> = start.iter().map(|v| v / scale).collect();
    let mut sigma_max = 0.0;
    for _ in 0..30 {
        let y = matvec(matrix, &x);
        sigma_max = norm2(&y);
        let z = matvec_adjoint(matrix, &y);
        let nz = norm2(&z);
        x = z.iter().map(|v| v / nz).collect();
    }
    let lu = Lu::factor(matrix);
    // Adjoint solves reuse a second factorization of A^H.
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
        lambda = x
            .iter()
            .zip(z.iter())
            .map(|(a, b)| (a.conj() * b).re)
            .sum::<f64>();
        let nz = norm2(&z);
        x = z.iter().map(|v| v / nz).collect();
    }
    let sigma_min = if lambda > 0.0 {
        1.0 / lambda.sqrt()
    } else {
        0.0
    };
    (sigma_max, sigma_min, sigma_max / sigma_min.max(1.0e-300))
}

fn section_sphere_cond() {
    println!("ka,formulation,sigma_max,sigma_min,cond2_estimate");
    let mesh = generate_icosphere_mesh(RADIUS_M, 2);
    let mut ka_values: Vec<f64> = vec![0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5];
    for eigen in SPHERE_EIGEN_KA {
        for offset in [-0.08_f64, -0.02, -0.005, 0.0, 0.005, 0.02, 0.08] {
            ka_values.push(eigen + offset);
        }
    }
    ka_values.push(5.0);
    for ka in ka_values {
        let physics = PhysicsParams::new(
            frequency_for_ka(ka),
            SPEED_M_PER_S,
            DENSITY_KG_PER_M3,
            false,
        );
        for (label, beta) in [
            (
                "burton-miller",
                PhysicsParams::optimal_beta_scale(ka) * physics.burton_miller_beta(),
            ),
            ("regular", Complex64::new(0.0, 0.0)),
        ] {
            let system = build_tbem_system_with_beta(&mesh.elements, &mesh.nodes, &physics, beta);
            let (sigma_max, sigma_min, cond) = condition_estimate(&system.matrix);
            println!("{ka:.4},{label},{sigma_max:.4e},{sigma_min:.4e},{cond:.4e}");
        }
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
    refresh_element_geometry(&mut mesh);
    mesh
}

fn refresh_element_geometry(mesh: &mut Mesh) {
    let nodes = mesh.nodes.clone();
    for element in &mut mesh.elements {
        element.area = compute_element_area(&nodes, &element.connectivity, element.element_type);
        element.center = compute_element_center(&nodes, &element.connectivity);
        element.normal =
            compute_element_normal(&nodes, &element.connectivity, element.element_type);
        element.node_normals = vec![element.normal; element.connectivity.len()];
    }
}

fn scattering_problem(mesh: Mesh, frequency_hz: f64, use_burton_miller: bool) -> BemProblem {
    BemProblem {
        mesh,
        physics: PhysicsParams::new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3, false),
        incident_field: IncidentField::plane_wave([0.0, 0.0, 1.0], 1.0),
        bc_type: BoundaryConditionType::Rigid,
        use_burton_miller,
    }
}

fn qoi_pressures(solution: &BemSolution) -> Vec<Complex64> {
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
            let point = [
                radius * direction[0],
                radius * direction[1],
                radius * direction[2],
            ];
            values.push(solution.evaluate_pressure(&point));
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

fn section_cube_sweep() {
    // Interior Dirichlet eigenvalues of a cube: kL/pi = sqrt(nx^2+ny^2+nz^2),
    // ni >= 1 -> sqrt(3), sqrt(6), sqrt(9)=3. The exterior rigid (Neumann)
    // CBIE loses uniqueness at this family.
    println!("kL_over_pi,formulation,qoi_err_vs_fine_bm,solution_rms");
    let side_m = 0.4_f64;
    let targets = [3.0_f64.sqrt(), 6.0_f64.sqrt(), 3.0];
    for target in targets {
        for offset in [-0.08_f64, -0.02, 0.0, 0.02, 0.08] {
            let kl_over_pi = target + offset;
            let k = kl_over_pi * PI / side_m;
            let frequency_hz = k * SPEED_M_PER_S / (2.0 * PI);
            let reference = solve(&scattering_problem(
                cube_mesh(side_m, 3),
                frequency_hz,
                true,
            ));
            let reference_qoi = qoi_pressures(&reference);
            for use_bm in [true, false] {
                let coarse = solve(&scattering_problem(
                    cube_mesh(side_m, 2),
                    frequency_hz,
                    use_bm,
                ));
                println!(
                    "{kl_over_pi:.4},{},{:.4e},{:.4e}",
                    if use_bm { "burton-miller" } else { "regular" },
                    qoi_relative_error(&qoi_pressures(&coarse), &reference_qoi),
                    solution_rms(&coarse)
                );
            }
        }
    }
}

fn triangle_coords(nodes: &[[f64; 3]; 3]) -> DenseMatrix<f64> {
    DenseMatrix::from_row_major_vec(
        3,
        3,
        nodes.iter().flat_map(|node| node.iter().copied()).collect(),
    )
}

/// Composite-quadrature reference: split the field triangle uniformly
/// (4^depth subtriangles) and sum fixed-order production kernel
/// evaluations over the subtriangles. With subtriangle size well
/// below the source distance this converges to the exact integral.
fn overkill_pair_integration(
    source_point: &[f64; 3],
    source_normal: &[f64; 3],
    triangle: &[[f64; 3]; 3],
    physics: &PhysicsParams,
    depth: usize,
) -> sonium_bem::core::types::IntegrationResult {
    let mut total = sonium_bem::core::types::IntegrationResult::default();
    let mut stack: Vec<([[f64; 3]; 3], usize)> = vec![(*triangle, depth)];
    while let Some((tri, remaining)) = stack.pop() {
        if remaining == 0 {
            let coords = triangle_coords(&tri);
            let part = regular_integration_fixed_order(
                source_point,
                source_normal,
                &coords,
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

fn section_thin_gap_pair() {
    // Two facing panels: field triangle in z=0 (normal +z), source
    // collocation point at height `gap` with normal -z, as for two
    // rigid bodies separated by `gap`. h is the triangle leg length.
    println!(
        "kh,gap_over_h,config,g_rel_err,dgdn_rel_err,dgdnx_rel_err,d2g_rel_err,overkill_depth"
    );
    let h = 0.04_f64;
    let triangle = [[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
    let coords = triangle_coords(&triangle);
    let area = 0.5 * h * h;
    for kh in [0.1_f64, 1.0] {
        let k = kh / h;
        let physics = PhysicsParams::new(
            k * SPEED_M_PER_S / (2.0 * PI),
            SPEED_M_PER_S,
            DENSITY_KG_PER_M3,
            false,
        );
        for gap_over_h in [3.0_f64, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01] {
            let gap = gap_over_h * h;
            for (config, lateral) in [("aligned", 0.0_f64), ("offset", 0.5 * h)] {
                let source_point = [h / 3.0 + lateral, h / 3.0, gap];
                let source_normal = [0.0, 0.0, -1.0];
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
                // Subtriangle size h/2^depth <= gap/4, bounded for cost.
                let depth = ((h / gap).log2().ceil() as i64 + 2).clamp(3, 9) as usize;
                let reference = overkill_pair_integration(
                    &source_point,
                    &source_normal,
                    &triangle,
                    &physics,
                    depth,
                );
                let rel = |value: Complex64, reference: Complex64| {
                    (value - reference).norm() / reference.norm().max(1.0e-14)
                };
                println!(
                    "{kh:.1},{gap_over_h:.2},{config},{:.4e},{:.4e},{:.4e},{:.4e},{depth}",
                    rel(production.g_integral, reference.g_integral),
                    rel(production.dg_dn_integral, reference.dg_dn_integral),
                    rel(production.dg_dnx_integral, reference.dg_dnx_integral),
                    rel(
                        production.d2g_dnxdny_integral,
                        reference.d2g_dnxdny_integral
                    ),
                );
            }
        }
    }
}

/// Merge two boundary meshes, offsetting the second body's indices.
fn merge_meshes(mut first: Mesh, mut second: Mesh) -> Mesh {
    let node_offset = first.nodes.len();
    let dof_offset = first.elements.len();
    first.nodes.append(&mut second.nodes);
    for element in &mut second.elements {
        for index in &mut element.connectivity {
            *index += node_offset;
        }
        for dof in &mut element.dof_addresses {
            *dof += dof_offset;
        }
    }
    first.elements.append(&mut second.elements);
    let n_nodes = first.nodes.len();
    let n_elements = first.elements.len();
    first.external_node_numbers = (0..n_nodes as i32).collect();
    first.external_element_numbers = (0..n_elements as i32).collect();
    first.num_boundary_nodes = n_nodes;
    first.num_boundary_elements = n_elements;
    first.num_evaluation_nodes = 0;
    first.num_evaluation_elements = 0;
    first.node_to_elements = Vec::new();
    first
}

fn translated(mesh: &Mesh, shift: [f64; 3]) -> Mesh {
    let mut mesh = mesh.clone();
    for node in &mut mesh.nodes {
        for (coord, delta) in node.iter_mut().zip(shift.iter()) {
            *coord += delta;
        }
    }
    for element in &mut mesh.elements {
        for (coord, delta) in element.center.iter_mut().zip(shift.iter()) {
            *coord += delta;
        }
    }
    mesh
}

fn section_thin_gap_system() {
    // Two rigid spheres on the x-axis, plane wave along +x, ka = 1.
    // QoI error of the production (subdiv-2) mesh against a subdiv-3
    // reference at the same physical gap, plus the default-policy
    // adjacent-order quadrature validation verdict per gap.
    println!("gap_over_h,qoi_err_vs_fine,gap_midpoint_abs_err,policy_validation");
    let ka = 1.0_f64;
    let frequency_hz = frequency_for_ka(ka);
    let base_coarse = generate_icosphere_mesh(RADIUS_M, 2);
    let mean_area = base_coarse.elements.iter().map(|e| e.area).sum::<f64>()
        / base_coarse.elements.len() as f64;
    let h = mean_area.sqrt();
    let base_fine = generate_icosphere_mesh(RADIUS_M, 3);
    for gap_over_h in [1.0_f64, 0.5, 0.25, 0.1, 0.05] {
        let gap = gap_over_h * h;
        let half_distance = RADIUS_M + gap / 2.0;
        let build = |base: &Mesh| {
            merge_meshes(
                translated(base, [-half_distance, 0.0, 0.0]),
                translated(base, [half_distance, 0.0, 0.0]),
            )
        };
        let coarse_mesh = build(&base_coarse);
        let physics = PhysicsParams::new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3, false);
        let validation = match validate_tbem_quadrature(
            &coarse_mesh.elements,
            &coarse_mesh.nodes,
            &physics,
            &TbemQuadraturePolicy::default(),
        ) {
            Ok(()) => "pass".to_string(),
            Err(error) => format!(
                "fail(source={},field={})",
                error.source_element, error.field_element
            ),
        };
        let problem = |mesh: Mesh| {
            let mut problem = scattering_problem(mesh, frequency_hz, true);
            problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
            problem
        };
        let coarse = solve(&problem(coarse_mesh));
        let fine = solve(&problem(build(&base_fine)));
        let qoi_points: Vec<[f64; 3]> = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.35, 0.0],
            [2.4, 0.0, 0.0],
            [-2.4, 0.0, 0.0],
            [0.0, 0.0, 2.4],
            [1.7, 1.7, 0.0],
        ];
        let coarse_qoi: Vec<Complex64> = qoi_points
            .iter()
            .map(|point| coarse.evaluate_pressure(point))
            .collect();
        let fine_qoi: Vec<Complex64> = qoi_points
            .iter()
            .map(|point| fine.evaluate_pressure(point))
            .collect();
        println!(
            "{gap_over_h:.2},{:.4e},{:.4e},{validation}",
            qoi_relative_error(&coarse_qoi, &fine_qoi),
            (coarse_qoi[0] - fine_qoi[0]).norm()
        );
    }
}

fn section_export_crosscheck(output_path: &str) {
    // Identical mesh + BCs for the independent Bempp-cl cross-check
    // (qualification/bempp_crosscheck.py). Rigid sphere, subdiv-2
    // icosphere (320 constant panels), unit plane wave along +z.
    let mesh = generate_icosphere_mesh(RADIUS_M, 2);
    let eval_radius = 2.4_f64;
    let eval_angles = [0.3_f64, 1.0, 2.0, 2.8];
    let eval_points: Vec<[f64; 3]> = eval_angles
        .iter()
        .map(|theta| [eval_radius * theta.sin(), 0.0, eval_radius * theta.cos()])
        .collect();
    let mut cases = Vec::new();
    for ka in [0.5_f64, 1.0, PI, 4.4934] {
        let solution = solve(&sphere_problem(ka, 2, true));
        let qoi: Vec<[f64; 2]> = eval_points
            .iter()
            .map(|point| {
                let p = solution.evaluate_pressure(point);
                [p.re, p.im]
            })
            .collect();
        cases.push(serde_json::json!({
            "ka": ka,
            "frequency_hz": frequency_for_ka(ka),
            "sonium_surface_pressure": solution.surface_pressure.iter().map(|p| [p.re, p.im]).collect::<Vec<_>>(),
            "sonium_total_pressure_at_eval_points": qoi,
            "sonium_far_mie_error": max_far_mie_error(&solution),
            "sonium_surface_mie_error": surface_mie_error(&solution),
        }));
    }
    let payload = serde_json::json!({
        "case": "rigid sphere scattering, Burton-Miller, constant panels",
        "convention": "exp(-i w t) time dependence, G = exp(i k r)/(4 pi r), outward normals",
        "radius_m": RADIUS_M,
        "speed_of_sound_m_per_s": SPEED_M_PER_S,
        "density_kg_per_m3": DENSITY_KG_PER_M3,
        "incident": {"type": "plane_wave", "direction": [0.0, 0.0, 1.0], "amplitude": 1.0},
        "boundary_condition": "rigid (zero normal velocity)",
        "nodes": mesh.nodes,
        "connectivity": mesh.elements.iter().map(|e| e.connectivity.clone()).collect::<Vec<_>>(),
        "element_centers": mesh.elements.iter().map(|e| e.center).collect::<Vec<_>>(),
        "eval_points": eval_points,
        "eval_angles_rad": eval_angles,
        "cases": cases,
    });
    std::fs::write(output_path, serde_json::to_vec_pretty(&payload).unwrap())
        .expect("write cross-check case");
    println!("wrote {output_path}");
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

/// Subdivide every element into 4^depth children (fresh nodes),
/// expanding per-element data by repetition.
fn subdivided_elements(
    elements: &[Element],
    nodes: &[[f64; 3]],
    depth: usize,
) -> (Vec<Element>, Vec<[f64; 3]>, Vec<usize>) {
    let mut new_nodes: Vec<[f64; 3]> = Vec::new();
    let mut new_elements: Vec<Element> = Vec::new();
    let mut parent_of: Vec<usize> = Vec::new();
    for (parent_index, element) in elements.iter().enumerate() {
        let tri = [
            nodes[element.connectivity[0]],
            nodes[element.connectivity[1]],
            nodes[element.connectivity[2]],
        ];
        let mut stack: Vec<([[f64; 3]; 3], usize)> = vec![(tri, depth)];
        while let Some((current, remaining)) = stack.pop() {
            if remaining == 0 {
                let base = new_nodes.len();
                new_nodes.extend_from_slice(&current);
                let mut child = flat_triangle_element(
                    &new_nodes,
                    vec![base, base + 1, base + 2],
                    new_elements.len(),
                );
                child.boundary_condition = element.boundary_condition.clone();
                child.normal = element.normal;
                child.node_normals = vec![element.normal; 3];
                new_elements.push(child);
                parent_of.push(parent_index);
                continue;
            }
            let mid = |a: [f64; 3], b: [f64; 3]| {
                [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                ]
            };
            let m01 = mid(current[0], current[1]);
            let m12 = mid(current[1], current[2]);
            let m20 = mid(current[2], current[0]);
            stack.push(([current[0], m01, m20], remaining - 1));
            stack.push(([m01, current[1], m12], remaining - 1));
            stack.push(([m20, m12, current[2]], remaining - 1));
            stack.push(([m01, m12, m20], remaining - 1));
        }
    }
    (new_elements, new_nodes, parent_of)
}

fn section_thin_gap_eval() {
    // Evaluator-only near-singular error: one triangle, unit
    // single-layer density, field on the centroid normal line.
    // Production path = compute_single_layer_field on the single
    // element; reference = same path on a 4^6 subdivision.
    println!("distance_over_h,config,field_rel_err");
    let h = 0.04_f64;
    let nodes = vec![[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
    let element = flat_triangle_element(&nodes, vec![0, 1, 2], 0);
    let (sub_elements, sub_nodes, _parents) =
        subdivided_elements(std::slice::from_ref(&element), &nodes, 6);
    let k = 5.0_f64;
    let physics = PhysicsParams::new(
        k * SPEED_M_PER_S / (2.0 * PI),
        SPEED_M_PER_S,
        DENSITY_KG_PER_M3,
        false,
    );
    let centroid = [h / 3.0, h / 3.0, 0.0];
    for distance_over_h in [3.0_f64, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01] {
        for (config, lateral) in [("aligned", 0.0_f64), ("offset", 0.5 * h)] {
            let point = [centroid[0] + lateral, centroid[1], distance_over_h * h];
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
            println!(
                "{distance_over_h:.2},{config},{:.4e}",
                (production - reference).norm() / reference.norm().max(1.0e-14)
            );
        }
    }
}

fn section_thin_gap_attribution() {
    // Same coarse (subdiv-2) two-sphere solutions as thin-gap-system,
    // but QoIs evaluated two ways from the *same* surface solution:
    // production fixed-order field evaluation vs composite
    // (element-subdivided) evaluation. Any difference is pure
    // evaluator quadrature error, separating it from solve error.
    println!("gap_over_h,point,production_re,production_im,overkill_re,overkill_im,abs_delta");
    let frequency_hz = frequency_for_ka(1.0);
    let base_coarse = generate_icosphere_mesh(RADIUS_M, 2);
    let mean_area = base_coarse.elements.iter().map(|e| e.area).sum::<f64>()
        / base_coarse.elements.len() as f64;
    let h = mean_area.sqrt();
    let qoi_points: Vec<(&str, [f64; 3])> = vec![
        ("gap_midpoint", [0.0, 0.0, 0.0]),
        ("side", [0.0, 0.35, 0.0]),
        ("far_x", [2.4, 0.0, 0.0]),
        ("far_z", [0.0, 0.0, 2.4]),
    ];
    for gap_over_h in [0.5_f64, 0.25, 0.1, 0.05] {
        let gap = gap_over_h * h;
        let half_distance = RADIUS_M + gap / 2.0;
        let mesh = merge_meshes(
            translated(&base_coarse, [-half_distance, 0.0, 0.0]),
            translated(&base_coarse, [half_distance, 0.0, 0.0]),
        );
        let mut problem = scattering_problem(mesh, frequency_hz, true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = solve(&problem);
        // Overkill evaluation: subdivide only elements within 6h of a
        // QoI point (depth 4); expand surface pressure by parent.
        let points: Vec<[f64; 3]> = qoi_points.iter().map(|(_, p)| *p).collect();
        let mut near_elements: Vec<Element> = Vec::new();
        let mut near_parent: Vec<usize> = Vec::new();
        let mut far_elements: Vec<Element> = Vec::new();
        let mut far_parent: Vec<usize> = Vec::new();
        for (index, element) in solution.elements.iter().enumerate() {
            let near = points.iter().any(|point| {
                let dx = element.center[0] - point[0];
                let dy = element.center[1] - point[1];
                let dz = element.center[2] - point[2];
                (dx * dx + dy * dy + dz * dz).sqrt() < 6.0 * h
            });
            if near {
                near_elements.push(element.clone());
                near_parent.push(index);
            } else {
                far_elements.push(element.clone());
                far_parent.push(index);
            }
        }
        let (sub_elements, sub_nodes, sub_local_parent) =
            subdivided_elements(&near_elements, &solution.nodes, 4);
        // Combined element list: far originals first (original nodes),
        // then subdivided near elements (offset nodes appended).
        let mut combined_nodes = solution.nodes.clone();
        let node_offset = combined_nodes.len();
        combined_nodes.extend(sub_nodes.iter().copied());
        let mut combined_elements = far_elements;
        let mut combined_pressure: Vec<Complex64> = far_parent
            .iter()
            .map(|&index| solution.surface_pressure[index])
            .collect();
        for (child, &local_parent) in sub_elements.into_iter().zip(sub_local_parent.iter()) {
            let mut child = child;
            for index in &mut child.connectivity {
                *index += node_offset;
            }
            child.dof_addresses = vec![combined_elements.len()];
            combined_elements.push(child);
            combined_pressure.push(solution.surface_pressure[near_parent[local_parent]]);
        }
        let overkill = compute_total_field(
            &points,
            &combined_elements,
            &combined_nodes,
            &combined_pressure,
            None,
            &solution.incident_field,
            &solution.physics,
            BasisOrder::Constant,
        );
        for (index, (label, point)) in qoi_points.iter().enumerate() {
            let production = solution.evaluate_pressure(point);
            let reference = overkill[index].p_total;
            println!(
                "{gap_over_h:.2},{label},{:.6e},{:.6e},{:.6e},{:.6e},{:.4e}",
                production.re,
                production.im,
                reference.re,
                reference.im,
                (production - reference).norm()
            );
        }
    }
}

fn section_policy_check() {
    // Does the default adjacent-order quadrature policy already
    // reject a plain single-sphere mesh (no thin gap)? Reported
    // here so the thin-gap-system validation column can be read
    // correctly.
    for subdivisions in [1usize, 2, 3] {
        let mesh = generate_icosphere_mesh(RADIUS_M, subdivisions);
        for ka in [0.5_f64, 1.0, PI] {
            let physics = PhysicsParams::new(
                frequency_for_ka(ka),
                SPEED_M_PER_S,
                DENSITY_KG_PER_M3,
                false,
            );
            let verdict = validate_tbem_quadrature(
                &mesh.elements,
                &mesh.nodes,
                &physics,
                &TbemQuadraturePolicy::default(),
            );
            match verdict {
                Ok(()) => println!("subdiv={subdivisions} ka={ka:.2} default-policy: pass"),
                Err(error) => println!(
                    "subdiv={subdivisions} ka={ka:.2} default-policy: fail(source={},field={}) {}",
                    error.source_element, error.field_element, error.error
                ),
            }
        }
    }
}

fn section_policy_calibration() {
    println!(
        "subdiv,ka,coarse_params,channel,coarse_abs,fine_abs,abs_diff,rel_diff,required_rel_at_abs_1e-6"
    );
    let candidates: [(&str, QuadratureParams); 4] = [
        ("default(3,4,4,2)", QuadratureParams::default()),
        (
            "medium(5,6,8,3)",
            QuadratureParams {
                edge_gauss_order: 5,
                subelement_gauss_order: 6,
                edge_sections: 8,
                subtriangles_per_section: 3,
            },
        ),
        (
            "fine-adjacent(7,7,10,4)",
            QuadratureParams {
                edge_gauss_order: 7,
                subelement_gauss_order: 7,
                edge_sections: 10,
                subtriangles_per_section: 4,
            },
        ),
        (
            "near-high(8,8,12,3)",
            QuadratureParams {
                edge_gauss_order: 8,
                subelement_gauss_order: 8,
                edge_sections: 12,
                subtriangles_per_section: 3,
            },
        ),
    ];
    for subdivisions in [1usize, 2, 3] {
        let mesh = generate_icosphere_mesh(RADIUS_M, subdivisions);
        let element = &mesh.elements[0];
        let coords = triangle_coords(&[
            mesh.nodes[element.connectivity[0]],
            mesh.nodes[element.connectivity[1]],
            mesh.nodes[element.connectivity[2]],
        ]);
        for ka in [0.5_f64, 1.0, PI, 5.0, 10.0] {
            let physics = PhysicsParams::new(
                frequency_for_ka(ka),
                SPEED_M_PER_S,
                DENSITY_KG_PER_M3,
                false,
            );
            for (label, coarse) in candidates {
                let estimate = singular_integration_error_estimate(
                    &element.center,
                    &element.normal,
                    &coords,
                    element.element_type,
                    &physics,
                    None,
                    0,
                    false,
                    &coarse,
                    &QuadratureParams::high_accuracy(),
                    Some(&element.node_normals),
                )
                .expect("singular estimate");
                for (channel, coarse_value, fine_value) in [
                    ("g", estimate.coarse.g_integral, estimate.fine.g_integral),
                    (
                        "dgdn",
                        estimate.coarse.dg_dn_integral,
                        estimate.fine.dg_dn_integral,
                    ),
                    (
                        "dgdnx",
                        estimate.coarse.dg_dnx_integral,
                        estimate.fine.dg_dnx_integral,
                    ),
                    (
                        "d2g",
                        estimate.coarse.d2g_dnxdny_integral,
                        estimate.fine.d2g_dnxdny_integral,
                    ),
                ] {
                    let abs_diff = (fine_value - coarse_value).norm();
                    let scale = coarse_value.norm().max(fine_value.norm());
                    let required_rel = ((abs_diff - 1.0e-6).max(0.0)) / scale.max(1.0e-300);
                    println!(
                        "{subdivisions},{ka:.2},{label},{channel},{:.4e},{:.4e},{abs_diff:.4e},{:.4e},{required_rel:.4e}",
                        coarse_value.norm(),
                        fine_value.norm(),
                        abs_diff / fine_value.norm().max(1.0e-300),
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum SphereBc {
    Rigid,
    Soft,
    Impedance,
}

fn sphere_reference(bc: SphereBc, k: f64, radius: f64, angles: &[f64]) -> Vec<Complex64> {
    match bc {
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
    }
}

fn extended_field_errors(solution: &BemSolution, bc: SphereBc) -> (f64, f64) {
    let angles = [0.25_f64, 0.7, 1.15, 1.6, 2.05, 2.5, 2.9];
    let mut errors = Vec::new();
    for radius in [1.05 * RADIUS_M, 2.4] {
        let reference = sphere_reference(bc, solution.physics.wave_number, radius, &angles);
        let mut err = 0.0;
        let mut ref_sq = 0.0;
        for (theta, reference) in angles.iter().zip(reference.iter()) {
            let point = [radius * theta.sin(), 0.0, radius * theta.cos()];
            let actual: Complex64 = solution.evaluate_pressure(&point);
            err += (actual - reference).norm_sqr();
            ref_sq += reference.norm_sqr();
        }
        errors.push((err / ref_sq.max(1.0e-24)).sqrt());
    }
    (errors[0], errors[1])
}

fn report_extended(label: &str, ka: f64, bc: SphereBc, solver: BemSolver, problem: &BemProblem) {
    match solver.solve(problem) {
        Ok(solution) => {
            let (near, far) = extended_field_errors(&solution, bc);
            println!(
                "{label},{ka:.4},ok,{},{near:.4e},{far:.4e}",
                solution.num_dofs()
            );
        }
        Err(error) => println!("{label},{ka:.4},error,0,{},0", error),
    }
}

fn compressed_solver(method: AssemblyMethod) -> BemSolver {
    BemSolver::new()
        .with_assembly_method(method)
        .with_solver_method(SolverMethod::Gmres)
        .with_preconditioner(BemPreconditioner::Jacobi)
        .with_max_iterations(500)
        .with_tolerance(1.0e-9)
}

fn section_extended_envelope() {
    println!("config,ka,status_or_error,dofs,near_l2_err,far_l2_err");
    // Compressed constant-panel backends on the subdiv-3 sphere.
    for ka in [PI, 6.0_f64] {
        let problem = sphere_problem(ka, 3, true);
        for (label, method) in [
            ("constant-hmatrix-subdiv3", AssemblyMethod::Hmatrix),
            ("constant-slfmm-subdiv3", AssemblyMethod::Slfmm),
            ("constant-mlfmm-subdiv3", AssemblyMethod::Mlfmm),
            ("constant-auto-subdiv3", AssemblyMethod::Auto),
        ] {
            report_extended(
                label,
                ka,
                SphereBc::Rigid,
                compressed_solver(method),
                &problem,
            );
        }
    }
    // Higher-order continuous bases on a latitude/longitude mesh.
    for ka in [0.5_f64, 1.0, PI, 6.0, 10.0] {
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
        report_extended(
            "continuous-linear-lat12x24",
            ka,
            SphereBc::Rigid,
            BemSolver::new().with_continuous_linear(),
            &problem,
        );
        report_extended(
            "continuous-quadratic-lat12x24",
            ka,
            SphereBc::Rigid,
            BemSolver::new().with_continuous_quadratic(),
            &problem,
        );
    }
    // Soft and matched-impedance spheres.
    for ka in [0.5_f64, 1.0, 2.0816, PI, 6.0] {
        let mut soft = sphere_problem(ka, 2, false);
        soft.bc_type = BoundaryConditionType::Soft;
        report_extended(
            "soft-constant-subdiv2",
            ka,
            SphereBc::Soft,
            BemSolver::new().with_tolerance(1.0e-10),
            &soft,
        );
        let mut impedance = sphere_problem(ka, 2, true);
        impedance.bc_type = BoundaryConditionType::Impedance;
        report_extended(
            "impedance-constant-subdiv2",
            ka,
            SphereBc::Impedance,
            BemSolver::new().with_tolerance(1.0e-10),
            &impedance,
        );
    }
}

fn section_high_ka() {
    println!("config,ka,status_or_error,dofs,near_l2_err,far_l2_err");
    // Optional comma-separated ka filter, e.g. SONIUM_C1_KA=6,8.
    let ka_filter: Option<Vec<f64>> = std::env::var("SONIUM_C1_KA")
        .ok()
        .map(|value| value.split(',').filter_map(|v| v.parse().ok()).collect());
    for ka in [6.0_f64, 8.0, 10.0] {
        if let Some(filter) = &ka_filter
            && !filter.iter().any(|value| (*value - ka).abs() < 1.0e-9)
        {
            continue;
        }
        let problem = sphere_problem(ka, 4, true);
        for (label, method) in [
            ("constant-mlfmm-subdiv4", AssemblyMethod::Mlfmm),
            ("constant-slfmm-subdiv4", AssemblyMethod::Slfmm),
            (
                "constant-directional-mlfmm-subdiv4",
                AssemblyMethod::DirectionalMlfmm,
            ),
            ("constant-hmatrix-subdiv4", AssemblyMethod::Hmatrix),
        ] {
            report_extended(
                label,
                ka,
                SphereBc::Rigid,
                compressed_solver(method),
                &problem,
            );
        }
    }
}

/// Welded triangulated rectangular enclosure (engineering-like
/// nonsmooth closed body) with per-axis face divisions.
fn box_mesh(sizes: [f64; 3], divisions: [usize; 3]) -> Mesh {
    use std::collections::HashMap;
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_index: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut node_for = |nodes: &mut Vec<[f64; 3]>, point: [f64; 3]| -> usize {
        let key = (
            (point[0] * 1.0e9).round() as i64,
            (point[1] * 1.0e9).round() as i64,
            (point[2] * 1.0e9).round() as i64,
        );
        *node_index.entry(key).or_insert_with(|| {
            nodes.push(point);
            nodes.len() - 1
        })
    };
    let axis_values = |axis: usize, index: usize| -> f64 {
        -sizes[axis] / 2.0 + sizes[axis] * index as f64 / divisions[axis] as f64
    };
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    // Faces as (fixed axis, fixed index, first free axis, second free axis).
    let faces = [
        (0_usize, 0_usize, 1_usize, 2_usize, -1.0_f64),
        (0, divisions[0], 1, 2, 1.0),
        (1, 0, 0, 2, -1.0),
        (1, divisions[1], 0, 2, 1.0),
        (2, 0, 0, 1, -1.0),
        (2, divisions[2], 0, 1, 1.0),
    ];
    for (fixed_axis, fixed_index, axis_u, axis_v, _sign) in faces {
        for iu in 0..divisions[axis_u] {
            for iv in 0..divisions[axis_v] {
                let mut corner = |nodes: &mut Vec<[f64; 3]>, du: usize, dv: usize| -> usize {
                    let mut point = [0.0_f64; 3];
                    point[fixed_axis] = axis_values(fixed_axis, fixed_index);
                    point[axis_u] = axis_values(axis_u, iu + du);
                    point[axis_v] = axis_values(axis_v, iv + dv);
                    node_for(nodes, point)
                };
                let a = corner(&mut nodes, 0, 0);
                let b = corner(&mut nodes, 1, 0);
                let c = corner(&mut nodes, 1, 1);
                let d = corner(&mut nodes, 0, 1);
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
    }
    let mut elements = Vec::new();
    for (index, connectivity) in triangles.into_iter().enumerate() {
        let mut element = flat_triangle_element(&nodes, connectivity.to_vec(), index);
        // Orient each panel away from the box centre.
        if element.normal[0] * element.center[0]
            + element.normal[1] * element.center[1]
            + element.normal[2] * element.center[2]
            < 0.0
        {
            element.connectivity.swap(1, 2);
            element.normal =
                compute_element_normal(&nodes, &element.connectivity, ElementType::Tri3);
            element.node_normals = vec![element.normal; 3];
        }
        elements.push(element);
    }
    let n_nodes = nodes.len();
    let n_elements = elements.len();
    Mesh {
        nodes,
        elements,
        external_node_numbers: (0..n_nodes as i32).collect(),
        external_element_numbers: (0..n_elements as i32).collect(),
        num_boundary_nodes: n_nodes,
        num_boundary_elements: n_elements,
        num_evaluation_nodes: 0,
        num_evaluation_elements: 0,
        symmetry_planes: [0; 3],
        symmetry_coordinates: [0.0; 3],
        num_reflections: 0,
        node_to_elements: Vec::new(),
    }
}

fn rigid_case_entry(
    name: &str,
    frequency_hz: f64,
    incident_direction: [f64; 3],
    eval_points: &[[f64; 3]],
    solution: &BemSolution,
) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "type": "rigid",
        "frequency_hz": frequency_hz,
        "incident_direction": incident_direction,
        "incident_amplitude": 1.0,
        "nodes": solution.nodes,
        "connectivity": solution.elements.iter().map(|e| e.connectivity.clone()).collect::<Vec<_>>(),
        "element_centers": solution.elements.iter().map(|e| e.center).collect::<Vec<_>>(),
        "eval_points": eval_points,
        "sonium_surface_pressure": solution.surface_pressure.iter().map(|p| [p.re, p.im]).collect::<Vec<_>>(),
        "sonium_total_pressure_at_eval_points": eval_points.iter().map(|point| {
            let p = solution.evaluate_pressure(point);
            [p.re, p.im]
        }).collect::<Vec<_>>(),
    })
}

fn section_export_rigid_cases(output_path: &str) {
    let mut cases = Vec::new();
    // Cube through two interior eigenfrequencies.
    let direction_points: Vec<[f64; 3]> = {
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [inv_sqrt3, inv_sqrt3, inv_sqrt3],
            [inv_sqrt2, -inv_sqrt2, 0.0],
        ]
        .iter()
        .map(|direction| [2.0 * direction[0], 2.0 * direction[1], 2.0 * direction[2]])
        .collect()
    };
    let side_m = 0.4_f64;
    for (label, kl_over_pi) in [
        ("cube_sqrt3", 3.0_f64.sqrt()),
        ("cube_sqrt6", 6.0_f64.sqrt()),
    ] {
        let k = kl_over_pi * PI / side_m;
        let frequency_hz = k * SPEED_M_PER_S / (2.0 * PI);
        let solution = solve(&scattering_problem(
            cube_mesh(side_m, 2),
            frequency_hz,
            true,
        ));
        cases.push(rigid_case_entry(
            label,
            frequency_hz,
            [0.0, 0.0, 1.0],
            &direction_points,
            &solution,
        ));
    }
    // Thin-gap sphere pairs.
    let base = generate_icosphere_mesh(RADIUS_M, 2);
    let mean_area = base.elements.iter().map(|e| e.area).sum::<f64>() / base.elements.len() as f64;
    let h = mean_area.sqrt();
    let gap_points = [
        [0.0, 0.0, 0.0],
        [0.0, 0.35, 0.0],
        [2.4, 0.0, 0.0],
        [-2.4, 0.0, 0.0],
        [0.0, 0.0, 2.4],
    ];
    for gap_over_h in [0.25_f64, 0.05] {
        let half_distance = RADIUS_M + gap_over_h * h / 2.0;
        let mesh = merge_meshes(
            translated(&base, [-half_distance, 0.0, 0.0]),
            translated(&base, [half_distance, 0.0, 0.0]),
        );
        let mut problem = scattering_problem(mesh, frequency_for_ka(1.0), true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = solve(&problem);
        cases.push(rigid_case_entry(
            &format!("two_spheres_gap_h_{gap_over_h:.2}"),
            frequency_for_ka(1.0),
            [1.0, 0.0, 0.0],
            &gap_points,
            &solution,
        ));
    }
    // Two facing cubes with a thin gap (gap/h = 0.1 on the cube mesh).
    {
        let cube = cube_mesh(side_m, 2);
        let mean_area =
            cube.elements.iter().map(|e| e.area).sum::<f64>() / cube.elements.len() as f64;
        let half_distance = side_m / 2.0 + 0.1 * mean_area.sqrt() / 2.0;
        let mesh = merge_meshes(
            translated(&cube, [-half_distance, 0.0, 0.0]),
            translated(&cube, [half_distance, 0.0, 0.0]),
        );
        let mut problem = scattering_problem(mesh, frequency_for_ka(1.0), true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = solve(&problem);
        cases.push(rigid_case_entry(
            "two_cubes_gap_h_0.10",
            frequency_for_ka(1.0),
            [1.0, 0.0, 0.0],
            &gap_points,
            &solution,
        ));
    }
    // Sphere facing a finite slab with a thin gap (gap/h = 0.1 on the
    // sphere mesh).
    {
        let gap = 0.1 * h;
        let sphere = translated(&base, [-(RADIUS_M + gap / 2.0), 0.0, 0.0]);
        let slab = translated(
            &box_mesh([0.05, 0.6, 0.6], [1, 8, 8]),
            [0.025 + gap / 2.0, 0.0, 0.0],
        );
        let mesh = merge_meshes(sphere, slab);
        let mut problem = scattering_problem(mesh, frequency_for_ka(1.0), true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = solve(&problem);
        cases.push(rigid_case_entry(
            "sphere_slab_gap_h_0.10",
            frequency_for_ka(1.0),
            [1.0, 0.0, 0.0],
            &gap_points,
            &solution,
        ));
    }
    // Engineering-like rectangular enclosure at 1 kHz.
    let enclosure = box_mesh([0.5, 0.35, 0.3], [10, 7, 6]);
    let solution = solve(&scattering_problem(enclosure, 1000.0, true));
    cases.push(rigid_case_entry(
        "rectangular_enclosure_1khz",
        1000.0,
        [0.0, 0.0, 1.0],
        &direction_points,
        &solution,
    ));

    let payload = serde_json::json!({
        "case": "rigid scattering cross-check geometries (cube, thin-gap spheres, enclosure)",
        "convention": "exp(-i w t) time dependence, G = exp(i k r)/(4 pi r), outward normals",
        "speed_of_sound_m_per_s": SPEED_M_PER_S,
        "density_kg_per_m3": DENSITY_KG_PER_M3,
        "cases": cases,
    });
    std::fs::write(output_path, serde_json::to_vec_pretty(&payload).unwrap())
        .expect("write rigid cross-check cases");
    println!("wrote {output_path}");
}

fn section_interior_cavity() {
    // Standalone interior problem: unit point source at the centre
    // of a rigid spherical cavity. With sonium's point-source
    // normalization p_inc = exp(i k r)/(4 pi r) = (i k / 4 pi) h0(k r),
    // the rigid-wall solution is radial:
    // p(r) = (i k / 4 pi) [h0(k r) - h0'(k a)/j0'(k a) * j0(k r)].
    fn spherical_j0(x: f64) -> Complex64 {
        Complex64::new(x.sin() / x, 0.0)
    }
    fn spherical_j0_prime(x: f64) -> Complex64 {
        Complex64::new((x * x.cos() - x.sin()) / (x * x), 0.0)
    }
    fn spherical_h0(x: f64) -> Complex64 {
        spherical_j0(x) + Complex64::new(0.0, -x.cos() / x)
    }
    fn spherical_h0_prime(x: f64) -> Complex64 {
        spherical_j0_prime(x) + Complex64::new(0.0, (x * x.sin() + x.cos()) / (x * x))
    }

    println!("ka,subdiv,surface_l2_err,interior_l2_err,surface_spread");
    for ka in [0.8_f64, 1.7, 2.6] {
        let k = ka / RADIUS_M;
        let frequency_hz = frequency_for_ka(ka);
        let analytic = |r: f64| -> Complex64 {
            let scale = Complex64::new(0.0, k / (4.0 * PI));
            scale
                * (spherical_h0(k * r)
                    - spherical_h0_prime(ka) / spherical_j0_prime(ka) * spherical_j0(k * r))
        };
        for subdivisions in [2_usize, 3] {
            let problem = BemProblem {
                mesh: generate_icosphere_mesh(RADIUS_M, subdivisions),
                physics: PhysicsParams::new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3, true),
                incident_field: IncidentField::point_source([0.0, 0.0, 0.0], 1.0),
                bc_type: BoundaryConditionType::Rigid,
                use_burton_miller: false,
            };
            match BemSolver::new()
                .with_assembly_method(AssemblyMethod::Tbem)
                .with_solver_method(SolverMethod::Direct)
                .with_tolerance(1.0e-10)
                .solve(&problem)
            {
                Ok(solution) => {
                    let surface_ref = analytic(RADIUS_M);
                    let mut err = 0.0;
                    let mut mean = Complex64::new(0.0, 0.0);
                    for pressure in &solution.surface_pressure {
                        err += (pressure - surface_ref).norm_sqr();
                        mean += *pressure;
                    }
                    mean /= solution.surface_pressure.len() as f64;
                    let surface_l2 = (err
                        / (solution.surface_pressure.len() as f64 * surface_ref.norm_sqr()))
                    .sqrt();
                    let spread = solution
                        .surface_pressure
                        .iter()
                        .map(|p| (p - mean).norm())
                        .fold(0.0_f64, f64::max)
                        / mean.norm().max(1.0e-12);
                    let mut ierr = 0.0;
                    let mut iref = 0.0;
                    for r in [0.05_f64, 0.1, 0.15, 0.19] {
                        for point in [[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r]] {
                            let actual = solution.evaluate_pressure(&point);
                            let reference = analytic(r);
                            ierr += (actual - reference).norm_sqr();
                            iref += reference.norm_sqr();
                        }
                    }
                    println!(
                        "{ka:.2},{subdivisions},{surface_l2:.4e},{:.4e},{spread:.4e}",
                        (ierr / iref.max(1.0e-24)).sqrt()
                    );
                }
                Err(error) => println!("{ka:.2},{subdivisions},error: {error},,"),
            }
        }
    }
}

fn section_high_ka_axisymmetric() {
    // Scale-appropriate high-ka path for the sphere: the reduced
    // axisymmetric solver expands in Legendre modes, so its cost
    // grows with the modal count (~ka) rather than surface area.
    println!("ka,dofs,far_l2_err,far_max_err,residual");
    let angles: Vec<f64> = (0..24)
        .map(|index| PI * (index as f64 + 0.5) / 24.0)
        .collect();
    let eval_radius = 2.4_f64;
    for ka in [6.0_f64, 8.0, 10.0, 12.0] {
        let reference = sphere_scattering_3d(
            ka / RADIUS_M,
            RADIUS_M,
            100,
            vec![eval_radius],
            angles.clone(),
        )
        .pressure;
        for dofs in [40_usize, 64, 96] {
            let physics = PhysicsParams::try_new(
                frequency_for_ka(ka),
                SPEED_M_PER_S,
                DENSITY_KG_PER_M3,
                false,
            )
            .expect("checked physics");
            let problem = AxisymmetricRigidSphere::try_new(RADIUS_M, dofs, 0.65, 64, physics)
                .expect("axisymmetric sphere");
            match problem.solve(Complex64::new(1.0, 0.0), 1.0e-10) {
                Ok(solution) => {
                    let points: Vec<[f64; 2]> = angles
                        .iter()
                        .map(|theta| [eval_radius * theta.sin(), eval_radius * theta.cos()])
                        .collect();
                    let actual = solution
                        .evaluate_total_pressure(&points)
                        .expect("axisymmetric evaluation");
                    let mut err = 0.0;
                    let mut ref_sq = 0.0;
                    let mut max_err = 0.0_f64;
                    for (actual, reference) in actual.iter().zip(reference.iter()) {
                        err += (actual - reference).norm_sqr();
                        ref_sq += reference.norm_sqr();
                        max_err = max_err
                            .max((actual - reference).norm() / reference.norm().max(1.0e-12));
                    }
                    println!(
                        "{ka:.1},{dofs},{:.4e},{max_err:.4e},{:.4e}",
                        (err / ref_sq.max(1.0e-24)).sqrt(),
                        solution.relative_residual()
                    );
                }
                Err(error) => println!("{ka:.1},{dofs},error: {error},,"),
            }
        }
    }
}

fn section_export_transmission(output_path: &str) {
    let interior_speed = 240.0_f64;
    let interior_density = 2.4_f64;
    let mesh = generate_icosphere_mesh(RADIUS_M, 2);
    let eval_angles = [0.2_f64, 0.9, 1.6, 2.4, 2.8];
    let eval_points: Vec<[f64; 3]> = eval_angles
        .iter()
        .map(|theta| [theta.sin(), 0.0, theta.cos()])
        .collect();
    let theta_of = |point: &[f64; 3]| {
        let radius = (point[0].powi(2) + point[1].powi(2) + point[2].powi(2)).sqrt();
        (point[2] / radius).clamp(-1.0, 1.0).acos()
    };
    let mut cases = Vec::new();
    for exterior_ka in [0.75_f64, 2.0] {
        let frequency_hz = frequency_for_ka(exterior_ka);
        let exterior = AcousticMedium::try_new(frequency_hz, SPEED_M_PER_S, DENSITY_KG_PER_M3)
            .expect("exterior medium");
        let interior = AcousticMedium::try_new(frequency_hz, interior_speed, interior_density)
            .expect("interior medium");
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
        let fields = solution
            .evaluate_exterior_field_checked(&system, &eval_points, &incident)
            .expect("transmission exterior field");
        let omega = 2.0 * PI * frequency_hz;
        let mie = FluidSphereTransmission3d::try_new(
            RADIUS_M,
            exterior_ka / RADIUS_M,
            omega / interior_speed,
            DENSITY_KG_PER_M3,
            interior_density,
            64,
        )
        .expect("fluid Mie reference");
        let nodal =
            |values: Vec<Complex64>| values.iter().map(|p| [p.re, p.im]).collect::<Vec<_>>();
        cases.push(serde_json::json!({
            "exterior_ka": exterior_ka,
            "frequency_hz": frequency_hz,
            "sonium_pressure_trace": nodal(solution.first_trace().to_vec()),
            "sonium_velocity_trace": nodal(solution.second_trace().to_vec()),
            "sonium_total_pressure_at_eval_points": fields.iter().map(|field| [field.p_total.re, field.p_total.im]).collect::<Vec<_>>(),
            "mie_pressure_at_centers": nodal(mesh.elements.iter().map(|e| mie.interface_pressure(theta_of(&e.center)).expect("Mie center pressure")).collect()),
            "mie_velocity_at_centers": nodal(mesh.elements.iter().map(|e| mie.interface_normal_velocity(theta_of(&e.center), omega).expect("Mie center velocity")).collect()),
            "mie_pressure_at_nodes": nodal(mesh.nodes.iter().map(|node| mie.interface_pressure(theta_of(node)).expect("Mie node pressure")).collect()),
            "mie_velocity_at_nodes": nodal(mesh.nodes.iter().map(|node| mie.interface_normal_velocity(theta_of(node), omega).expect("Mie node velocity")).collect()),
            "mie_total_pressure_at_eval_points": nodal(eval_angles.iter().map(|theta| mie.exterior_pressure(1.0, *theta).expect("Mie exterior")).collect()),
        }));
    }
    let payload = serde_json::json!({
        "case": "fluid sphere transmission, plane wave exp(i k z)",
        "convention": "exp(-i w t), G = exp(i k r)/(4 pi r), outward normals; velocity is normal particle velocity, q = i omega rho v",
        "radius_m": RADIUS_M,
        "exterior": {"speed_of_sound_m_per_s": SPEED_M_PER_S, "density_kg_per_m3": DENSITY_KG_PER_M3},
        "interior": {"speed_of_sound_m_per_s": interior_speed, "density_kg_per_m3": interior_density},
        "nodes": mesh.nodes,
        "connectivity": mesh.elements.iter().map(|e| e.connectivity.clone()).collect::<Vec<_>>(),
        "element_centers": mesh.elements.iter().map(|e| e.center).collect::<Vec<_>>(),
        "eval_points": eval_points,
        "eval_angles_rad": eval_angles,
        "cases": cases,
    });
    std::fs::write(output_path, serde_json::to_vec_pretty(&payload).unwrap())
        .expect("write transmission case");
    println!("wrote {output_path}");
}

fn section_thin_gap_geometries() {
    // Refined-mesh sonium references for the additional thin-gap
    // geometries in the Bempp cross-check set (MLFMM both levels).
    println!("geometry,level,midpoint_re,midpoint_im,far_x_re,far_x_im");
    let eval = |solution: &BemSolution| {
        (
            solution.evaluate_pressure(&[0.0, 0.0, 0.0]),
            solution.evaluate_pressure(&[2.4, 0.0, 0.0]),
        )
    };
    let side_m = 0.4_f64;
    for subdivisions in [2_usize, 3] {
        let cube = cube_mesh(side_m, subdivisions);
        let coarse = cube_mesh(side_m, 2);
        let coarse_h = (coarse.elements.iter().map(|e| e.area).sum::<f64>()
            / coarse.elements.len() as f64)
            .sqrt();
        let half_distance = side_m / 2.0 + 0.1 * coarse_h / 2.0;
        let mesh = merge_meshes(
            translated(&cube, [-half_distance, 0.0, 0.0]),
            translated(&cube, [half_distance, 0.0, 0.0]),
        );
        let mut problem = scattering_problem(mesh, frequency_for_ka(1.0), true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = compressed_solver(AssemblyMethod::Mlfmm)
            .solve(&problem)
            .expect("two-cube MLFMM solve");
        let (mid, far) = eval(&solution);
        println!(
            "two_cubes,{subdivisions},{:.6e},{:.6e},{:.6e},{:.6e}",
            mid.re, mid.im, far.re, far.im
        );
    }
    for (subdivisions, slab_divisions) in [(2_usize, [1_usize, 8, 8]), (3, [2, 16, 16])] {
        let base = generate_icosphere_mesh(RADIUS_M, 2);
        let coarse_h =
            (base.elements.iter().map(|e| e.area).sum::<f64>() / base.elements.len() as f64).sqrt();
        let gap = 0.1 * coarse_h;
        let sphere = translated(
            &generate_icosphere_mesh(RADIUS_M, subdivisions),
            [-(RADIUS_M + gap / 2.0), 0.0, 0.0],
        );
        let slab = translated(
            &box_mesh([0.05, 0.6, 0.6], slab_divisions),
            [0.025 + gap / 2.0, 0.0, 0.0],
        );
        let mesh = merge_meshes(sphere, slab);
        let mut problem = scattering_problem(mesh, frequency_for_ka(1.0), true);
        problem.incident_field = IncidentField::plane_wave([1.0, 0.0, 0.0], 1.0);
        let solution = compressed_solver(AssemblyMethod::Mlfmm)
            .solve(&problem)
            .expect("sphere-slab MLFMM solve");
        let (mid, far) = eval(&solution);
        println!(
            "sphere_slab,{subdivisions},{:.6e},{:.6e},{:.6e},{:.6e}",
            mid.re, mid.im, far.re, far.im
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let section = args.get(1).map(String::as_str).unwrap_or("");
    match section {
        "sphere-sweep" => section_sphere_sweep(),
        "sphere-cond" => section_sphere_cond(),
        "low-ka" => section_low_ka(),
        "cube-sweep" => section_cube_sweep(),
        "thin-gap-pair" => section_thin_gap_pair(),
        "thin-gap-eval" => section_thin_gap_eval(),
        "thin-gap-system" => section_thin_gap_system(),
        "thin-gap-attribution" => section_thin_gap_attribution(),
        "policy-check" => section_policy_check(),
        "policy-calibration" => section_policy_calibration(),
        "extended-envelope" => section_extended_envelope(),
        "high-ka" => section_high_ka(),
        "interior-cavity" => section_interior_cavity(),
        "high-ka-axisymmetric" => section_high_ka_axisymmetric(),
        "thin-gap-geometries" => section_thin_gap_geometries(),
        "export-transmission" => section_export_transmission(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("transmission_case.json"),
        ),
        "export-rigid-cases" => section_export_rigid_cases(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("rigid_cases.json"),
        ),
        "export-crosscheck" => section_export_crosscheck(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("crosscheck_case.json"),
        ),
        _ => {
            eprintln!(
                "usage: bem_qualification_probe <sphere-sweep|sphere-cond|low-ka|cube-sweep|thin-gap-pair|thin-gap-system|export-crosscheck [path]>"
            );
            std::process::exit(2);
        }
    }
}
