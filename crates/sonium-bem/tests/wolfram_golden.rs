//! Wolfram Engine 50-digit golden cross-validation for `sonium-bem`.
//!
//! Validates 3D Helmholtz Green's kernels, analytical Wilton triangle
//! single-layer self-integrals (Duffy & singular quadrature), pulsating
//! sphere radiation, and rigid sphere Mie scattering against
//! `fixtures/wolfram-bem-golden-v1.json`.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde::Deserialize;
use sonium_bem::core::{
    BasisOrder, BemProblem, BemSolver, BoundaryCondition, ElementType, IncidentField,
    PhysicsParams, SolverMethod,
    assembly::tbem::build_tbem_system_with_beta,
    integration::{
        QuadratureParams, duffy_self_triangle_constant, regular_integration_fixed_order,
        singular_integration_with_params,
    },
    mesh::generators::generate_icosphere_mesh,
    postprocess::pressure::{compute_scattered_field, compute_total_field},
};
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::direct::lu_solve;
use std::f64::consts::PI;

const GOLDEN_JSON: &str = include_str!("../fixtures/wolfram-bem-golden-v1.json");

#[derive(Debug, Deserialize)]
struct ComplexJson {
    re: f64,
    im: f64,
}

impl ComplexJson {
    fn to_c64(&self) -> Complex64 {
        Complex64::new(self.re, self.im)
    }
}

#[derive(Debug, Deserialize)]
struct GreenKernelCase {
    x: [f64; 3],
    y: [f64; 3],
    nx: [f64; 3],
    ny: [f64; 3],
    k: f64,
    r: f64,
    g: ComplexJson,
    dg_dny: ComplexJson,
    dg_dnx: ComplexJson,
    d2g_dnxdny: ComplexJson,
}

#[derive(Debug, Deserialize)]
struct WiltonTriangleCase {
    name: String,
    vertices: [[f64; 3]; 3],
    source: [f64; 3],
    g0_integral: f64,
}

#[derive(Debug, Deserialize)]
struct FieldEvalCase {
    r: f64,
    pressure: ComplexJson,
}

#[derive(Debug, Deserialize)]
struct PulsatingSphereCase {
    radius: f64,
    speed_of_sound: f64,
    density: f64,
    ka: f64,
    frequency_hz: f64,
    surface_pressure: ComplexJson,
    field_evaluations: Vec<FieldEvalCase>,
}

#[derive(Debug, Deserialize)]
struct RigidEvalCase {
    theta_rad: f64,
    r: f64,
    p_incident: ComplexJson,
    p_scattered: ComplexJson,
    p_total: ComplexJson,
}

#[derive(Debug, Deserialize)]
struct RigidScatteringCase {
    radius: f64,
    speed_of_sound: f64,
    density: f64,
    ka: f64,
    frequency_hz: f64,
    evaluations: Vec<RigidEvalCase>,
}

#[derive(Debug, Deserialize)]
struct WolframBemGolden {
    schema_version: u32,
    working_precision: u32,
    greens_kernels: Vec<GreenKernelCase>,
    wilton_triangles: Vec<WiltonTriangleCase>,
    pulsating_sphere: Vec<PulsatingSphereCase>,
    rigid_sphere_scattering: Vec<RigidScatteringCase>,
}

fn load_golden() -> WolframBemGolden {
    let golden: WolframBemGolden =
        serde_json::from_str(GOLDEN_JSON).expect("parse wolfram-bem-golden-v1.json");
    assert_eq!(golden.schema_version, 1);
    assert_eq!(golden.working_precision, 50);
    golden
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize_vec(v: [f64; 3]) -> [f64; 3] {
    let n = norm(v);
    [v[0] / n, v[1] / n, v[2] / n]
}

fn make_tiny_triangle_at(center: [f64; 3], normal: [f64; 3], radius: f64) -> (DenseMatrix<f64>, f64) {
    let n = normalize_vec(normal);
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize_vec(cross(n, helper));
    let v = normalize_vec(cross(n, u));

    // Equilateral triangle centered at `center` with circumradius `radius`,
    // oriented so (v1 - v0) x (v2 - v0) points along +n.
    let mut coords = DenseMatrix::<f64>::zeros(3, 3);
    for i in 0..3 {
        let angle = 2.0 * PI * (i as f64) / 3.0;
        let (s, c) = angle.sin_cos();
        for d in 0..3 {
            coords[[i, d]] = center[d] + radius * (c * u[d] + s * v[d]);
        }
    }
    let area = 0.75 * 3.0_f64.sqrt() * radius * radius;
    (coords, area)
}

fn tri_coords_and_normal(verts: &[[f64; 3]; 3]) -> (DenseMatrix<f64>, [f64; 3]) {
    let mut coords = DenseMatrix::<f64>::zeros(3, 3);
    for i in 0..3 {
        for d in 0..3 {
            coords[[i, d]] = verts[i][d];
        }
    }
    let e1 = [
        verts[1][0] - verts[0][0],
        verts[1][1] - verts[0][1],
        verts[1][2] - verts[0][2],
    ];
    let e2 = [
        verts[2][0] - verts[0][0],
        verts[2][1] - verts[0][1],
        verts[2][2] - verts[0][2],
    ];
    (coords, normalize_vec(cross(e1, e2)))
}

fn assert_complex_close(actual: Complex64, expected: Complex64, rel_tol: f64, abs_tol: f64, label: &str) {
    let err = (actual - expected).norm();
    let bound = abs_tol + rel_tol * expected.norm();
    assert!(
        err <= bound,
        "{label}: actual={actual:?}, expected={expected:?}, err={err:.3e}, bound={bound:.3e}"
    );
}

#[test]
fn wolfram_greens_kernels_match_regular_integration() {
    let golden = load_golden();
    let speed = 343.0;
    let density = 1.21;

    for (idx, case) in golden.greens_kernels.iter().enumerate() {
        let freq = case.k * speed / (2.0 * PI);
        let physics = PhysicsParams::new(freq, speed, density, false);

        // Choose tiny patch radius h << r so kernel variation over patch is O((h/r)^2) < 1e-8.
        let patch_radius = (1.0e-4 * case.r).min(1.0e-4);
        let (coords, area) = make_tiny_triangle_at(case.y, case.ny, patch_radius);

        let res = regular_integration_fixed_order(
            &case.x,
            &case.nx,
            &coords,
            ElementType::Tri3,
            &physics,
            4,
        );

        let g = res.g_integral / area;
        let dg_dny = res.dg_dn_integral / area;
        let dg_dnx = res.dg_dnx_integral / area;
        let d2g = res.d2g_dnxdny_integral / area;

        assert_complex_close(g, case.g.to_c64(), 1.0e-6, 1.0e-10, &format!("case {idx} G"));
        assert_complex_close(
            dg_dny,
            case.dg_dny.to_c64(),
            1.0e-6,
            1.0e-10,
            &format!("case {idx} dG/dn_y"),
        );
        assert_complex_close(
            dg_dnx,
            case.dg_dnx.to_c64(),
            1.0e-6,
            1.0e-10,
            &format!("case {idx} dG/dn_x"),
        );
        assert_complex_close(
            d2g,
            case.d2g_dnxdny.to_c64(),
            1.0e-4,
            1.0e-8,
            &format!("case {idx} d2G/dnx_dny"),
        );
    }
}

#[test]
fn wolfram_wilton_triangles_match_duffy_and_singular_integration() {
    let golden = load_golden();
    // Laplace limit k = 0
    let physics = PhysicsParams::new(0.0, 343.0, 1.21, false);

    for case in &golden.wilton_triangles {
        let (coords, normal) = tri_coords_and_normal(&case.vertices);

        // Validate Duffy self-element integration (with Khayat-Wilton sinh transform)
        // against exact 50-digit Wilton formula — reaches near machine precision even at 20:1 aspect ratio!
        let duffy = duffy_self_triangle_constant(&case.source, &normal, &coords, &physics, 10);
        let rel_err = (duffy.g_integral.re - case.g0_integral).abs() / case.g0_integral.abs();
        assert!(
            rel_err < 1.0e-12,
            "Duffy self-integral mismatch for '{}': actual={:.12}, expected={:.12}, rel_err={rel_err:.3e}",
            case.name,
            duffy.g_integral.re,
            case.g0_integral
        );
        assert!(
            duffy.g_integral.im.abs() < 1.0e-14,
            "Laplace single-layer imaginary part must vanish for '{}', got {}",
            case.name,
            duffy.g_integral.im
        );

        // For centroid cases, also validate singular_integration_with_params (nsec2 = 4).
        if case.name.contains("centroid") || case.name.contains("20_1") {
            let singular = singular_integration_with_params(
                &case.source,
                &normal,
                &coords,
                ElementType::Tri3,
                &physics,
                None,
                0,
                false,
                &QuadratureParams::high_accuracy(),
                None,
            );
            let sing_rel =
                (singular.g_integral.re - case.g0_integral).abs() / case.g0_integral.abs();
            // Linear edge-fan singular quadrature has ~2.3% error on a 20:1 sliver,
            // while well-shaped triangles converge to < 1e-5.
            let tol = if case.name.contains("20_1") {
                3.0e-2
            } else {
                1.0e-5
            };
            assert!(
                sing_rel < tol,
                "Singular integration mismatch for '{}': actual={:.12}, expected={:.12}, rel_err={sing_rel:.3e}",
                case.name,
                singular.g_integral.re,
                case.g0_integral
            );
        }
    }
}

#[test]
fn wolfram_pulsating_sphere_matches_bem_solve() {
    let golden = load_golden();

    for case in &golden.pulsating_sphere {
        let mut mesh = generate_icosphere_mesh(case.radius, 2);
        let physics = PhysicsParams::new(case.frequency_hz, case.speed_of_sound, case.density, false);
        let v0 = Complex64::new(1.0, 0.0);
        for elem in &mut mesh.elements {
            elem.boundary_condition = BoundaryCondition::Velocity(vec![v0]);
        }

        let (beta, _) = physics.burton_miller_beta_adaptive(case.radius);
        let system = build_tbem_system_with_beta(&mesh.elements, &mesh.nodes, &physics, beta);
        let surface_p = lu_solve(&system.matrix, &system.rhs).expect("pulsating sphere LU solve");

        // Compare mean surface pressure against Wolfram exact surface pressure.
        let mean_p: Complex64 =
            surface_p.iter().copied().sum::<Complex64>() / (surface_p.len() as f64);
        let expected_surf = case.surface_pressure.to_c64();
        let surf_rel = (mean_p - expected_surf).norm() / expected_surf.norm();
        assert!(
            surf_rel < 0.05,
            "Pulsating sphere ka={} surface pressure rel_err={surf_rel:.4} (actual={mean_p:?}, expected={expected_surf:?})",
            case.ka
        );

        // Compare exterior field pressures at r = 2a, 5a.
        let eval_points: Vec<[f64; 3]> = case
            .field_evaluations
            .iter()
            .filter(|e| e.r > case.radius * 1.1)
            .map(|e| [0.0, 0.0, e.r])
            .collect();
        let expected_fields: Vec<Complex64> = case
            .field_evaluations
            .iter()
            .filter(|e| e.r > case.radius * 1.1)
            .map(|e| e.pressure.to_c64())
            .collect();

        let velocities = vec![v0; mesh.elements.len()];
        let field = compute_scattered_field(
            &eval_points,
            &mesh.elements,
            &mesh.nodes,
            &surface_p,
            Some(&velocities),
            &physics,
            BasisOrder::Constant,
        );
        for (idx, (&actual, &expected)) in field.iter().zip(&expected_fields).enumerate() {
            let rel = (actual - expected).norm() / expected.norm();
            assert!(
                rel < 0.05,
                "Pulsating sphere ka={} field[{idx}] rel_err={rel:.4} (actual={actual:?}, expected={expected:?})",
                case.ka
            );
        }
    }
}

#[test]
fn wolfram_rigid_sphere_scattering_matches_bem_solve() {
    let golden = load_golden();

    for case in &golden.rigid_sphere_scattering {
        let problem = BemProblem::rigid_sphere_scattering_custom(
            case.radius,
            case.frequency_hz,
            case.speed_of_sound,
            case.density,
            10,
            20,
        )
        .with_incident_field(IncidentField::plane_wave_z())
        .with_burton_miller(true);

        let solver = BemSolver::new().with_solver_method(SolverMethod::Direct);
        let solution = solver.solve(&problem).expect("rigid sphere BEM solve");

        let eval_points: Vec<[f64; 3]> = case
            .evaluations
            .iter()
            .map(|e| [e.r * e.theta_rad.sin(), 0.0, e.r * e.theta_rad.cos()])
            .collect();

        let field = compute_total_field(
            &eval_points,
            &problem.mesh.elements,
            &problem.mesh.nodes,
            &solution.surface_pressure,
            None,
            &problem.incident_field,
            &problem.physics,
            BasisOrder::Constant,
        );

        for (idx, (fp, expected)) in field.iter().zip(&case.evaluations).enumerate() {
            let inc_rel = (fp.p_incident - expected.p_incident.to_c64()).norm()
                / expected.p_incident.to_c64().norm();
            assert!(
                inc_rel < 1.0e-12,
                "Rigid sphere ka={} eval[{idx}] incident field mismatch: {inc_rel:.3e}",
                case.ka
            );

            let tot_expected = expected.p_total.to_c64();
            let tot_rel = (fp.p_total - tot_expected).norm() / tot_expected.norm();
            assert!(
                tot_rel < 0.05,
                "Rigid sphere ka={} eval[{idx}] theta={:.2} total pressure rel_err={tot_rel:.4} (actual={:?}, expected={:?})",
                case.ka,
                expected.theta_rad,
                fp.p_total,
                tot_expected
            );

            let scat_expected = expected.p_scattered.to_c64();
            let scat_err = (fp.p_scattered - scat_expected).norm();
            let scat_bound = 0.05 * tot_expected.norm().max(scat_expected.norm());
            assert!(
                scat_err < scat_bound,
                "Rigid sphere ka={} eval[{idx}] scattered pressure err={scat_err:.4} >= {scat_bound:.4}",
                case.ka
            );
        }
    }
}
