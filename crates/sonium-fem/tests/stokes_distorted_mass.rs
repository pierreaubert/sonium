//! Stationary Taylor–Hood flow with a manufactured divergence-free streamfunction.

// Rust guideline compliant 2026-10-09
use sonium_fem::assembly::assemble_mixed;
use sonium_fem::basis::PolynomialDegree::{P1, P2};
use sonium_fem::mesh::{Mesh, unit_square_triangles};
use sonium_fem::physics::fluid::stokes::forms::{StokesDivergenceForm, StokesViscousForm};
use sonium_fem::physics::fluid::stokes::navier_stokes::{
    LinearSolverBackend, NavierStokesConfig, NavierStokesResult,
    solve_picard_with_velocity_force_from_initial,
};
use sonium_fem::quadrature::QuadratureRule;
use sonium_fem::spaces::{FunctionSpace, H1Space, VectorH1Space};
use std::time::Instant;

const MU: f64 = 0.3;
const STREAM_SCALE: f64 = 16.0;

fn profile(x: f64) -> [f64; 4] {
    [
        x.powi(2) * (1.0 - x).powi(2),
        2.0 * x * (1.0 - x) * (1.0 - 2.0 * x),
        2.0 - 12.0 * x + 12.0 * x * x,
        -12.0 + 24.0 * x,
    ]
}

fn velocity(x: f64, y: f64) -> [f64; 2] {
    let [g, dg, _, _] = profile(x);
    let [h, dh, _, _] = profile(y);
    [STREAM_SCALE * g * dh, -STREAM_SCALE * dg * h]
}

fn pressure(x: f64, y: f64) -> f64 {
    x * x + y * y + x - 2.0 * y
}

fn force([x, y, _]: [f64; 3]) -> Vec<f64> {
    let [g, dg, ddg, dddg] = profile(x);
    let [h, dh, ddh, dddh] = profile(y);
    // For the divergence-free manufactured velocity, -div(2 mu epsilon(u)) = -mu Laplacian(u).
    vec![
        -MU * STREAM_SCALE * (ddg * dh + g * dddh) + 2.0 * x + 1.0,
        MU * STREAM_SCALE * (dddg * h + dg * ddh) + 2.0 * y - 2.0,
    ]
}

fn distorted_square(n: usize) -> Mesh {
    let mut mesh = unit_square_triangles(n);
    for point in &mut mesh.nodes {
        let weight = point.x * (1.0 - point.x) * point.y * (1.0 - point.y);
        point.x += 1.8 * weight;
        point.y -= 1.2 * weight;
    }
    mesh.invalidate_caches();
    for element in &mesh.elements {
        let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes[element.nodes[i]]);
        let jacobian = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        assert!(
            jacobian > 0.5 / (n * n) as f64,
            "invalid chart determinant {jacobian}"
        );
    }
    mesh
}

#[derive(Debug)]
struct FieldChecks {
    velocity_l2: f64,
    pressure_l2: f64,
    divergence_l2: f64,
    max_cell_mean_divergence: f64,
    net_flux: f64,
    pressure_test_mass: f64,
}

fn field_checks(
    mesh: &Mesh,
    v: &VectorH1Space,
    p: &H1Space,
    solution: &NavierStokesResult,
) -> FieldChecks {
    let v_map = v.local_to_global_all(mesh);
    let p_map = p.local_to_global_all(mesh);
    let mut velocity_error = 0.0;
    let mut pressure_error = 0.0;
    let mut pressure_offset = 0.0;
    let mut divergence_error = 0.0;
    let mut area = 0.0;
    let mut net_flux = 0.0;
    let mut max_cell_mean_divergence = 0.0_f64;
    let mut pressure_test_mass = vec![0.0_f64; solution.pressure.len()];

    for (element, cell) in mesh.elements.iter().enumerate() {
        let mut cell_flux = 0.0;
        let mut cell_area = 0.0;
        for q in QuadratureRule::new(cell.element_type, 6).iter() {
            let v_basis = v.tabulate(mesh, element, q.xi(), q.eta(), 0.0);
            let p_basis = p.tabulate(mesh, element, q.xi(), q.eta(), 0.0);
            let weight = q.weight * v_basis.det_j;
            let [x, y, _] = v_basis.physical_coords;
            let exact = velocity(x, y);
            let mut u = [0.0; 2];
            let mut divergence = 0.0;
            for (l, &g) in v_map[element].iter().enumerate() {
                let component = l % 2;
                u[component] += solution.velocity[g] * v_basis.vector_value(l, component);
                divergence += solution.velocity[g] * v_basis.grad(l, component);
            }
            let mut p_h = 0.0;
            for (l, &g) in p_map[element].iter().enumerate() {
                p_h += solution.pressure[g] * p_basis.value(l);
                pressure_test_mass[g] += weight * divergence * p_basis.value(l);
            }
            let p_error = p_h - pressure(x, y);
            velocity_error += weight * ((u[0] - exact[0]).powi(2) + (u[1] - exact[1]).powi(2));
            pressure_error += weight * p_error.powi(2);
            pressure_offset += weight * p_error;
            divergence_error += weight * divergence.powi(2);
            cell_flux += weight * divergence;
            cell_area += weight;
        }
        max_cell_mean_divergence = max_cell_mean_divergence.max((cell_flux / cell_area).abs());
        net_flux += cell_flux;
        area += cell_area;
    }

    assert!((area - 1.0).abs() < 1.0e-12);
    FieldChecks {
        velocity_l2: velocity_error.sqrt(),
        pressure_l2: (pressure_error - pressure_offset.powi(2) / area).sqrt(),
        divergence_l2: divergence_error.sqrt(),
        max_cell_mean_divergence,
        net_flux,
        pressure_test_mass: pressure_test_mass
            .into_iter()
            .map(f64::abs)
            .fold(0.0, f64::max),
    }
}

#[test]
fn distorted_stokes_refines_velocity_pressure_and_local_mass_balance() {
    let v = VectorH1Space::new(P2, 2);
    let p = H1Space::new(P1);
    let config = NavierStokesConfig {
        mu: MU,
        rho: 0.0,
        max_picard_iterations: 5,
        min_picard_iterations: 2,
        picard_tolerance: 1.0e-10,
        picard_relaxation: 1.0,
        use_residual_stabilisation: false,
        use_newton_refinement: false,
        use_direct_solver: true,
        linear_solver_backend: LinearSolverBackend::Cpu,
        ..Default::default()
    };

    let mut levels = Vec::new();
    for n in [4, 8, 16] {
        let mesh = distorted_square(n);
        let v_coordinates = v.dof_coordinates(&mesh).unwrap();
        let p_coordinates = p.dof_coordinates(&mesh).unwrap();
        let boundary = |[x, y, _]: [f64; 3]| x == 0.0 || x == 1.0 || y == 0.0 || y == 1.0;
        let closed_dofs: Vec<_> = v_coordinates
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(dof, coords)| boundary(coords).then_some(dof))
            .collect();

        let blocks = assemble_mixed(
            &StokesViscousForm::new(0.0),
            &StokesDivergenceForm,
            &v,
            &p,
            &mesh,
            2,
        );
        let constant = blocks
            .block_01
            .to_csr()
            .matvec(&vec![1.0; p_coordinates.len()]);
        let closed_null = constant
            .iter()
            .enumerate()
            .filter(|(row, _)| closed_dofs.binary_search(row).is_err())
            .map(|(_, v)| v.abs())
            .fold(0.0_f64, f64::max);
        let released_normal_trace = constant
            .iter()
            .zip(&v_coordinates)
            .enumerate()
            .filter(|(row, (_, coords))| {
                row % 2 == 0 && coords[0] == 1.0 && coords[1] > 0.0 && coords[1] < 1.0
            })
            .map(|(_, (value, _))| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(closed_null < 1.0e-14);
        assert!(released_normal_trace * n as f64 > 0.1);

        let solve = |initial_pressure| {
            solve_picard_with_velocity_force_from_initial(
                &mesh,
                &v,
                &p,
                &config,
                &|x, y, _| velocity(x, y).to_vec(),
                &closed_dofs,
                |coords, _| force(coords),
                None,
                initial_pressure,
            )
        };
        let started = Instant::now();
        let solution = solve(None);
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert!(
            solution.converged,
            "mesh {n}: residual {}",
            solution.residual
        );
        assert_eq!(
            solution.resolved_linear_solver_backend,
            LinearSolverBackend::Cpu
        );
        assert_eq!(solution.iterations, 2);
        let shifted_initial = vec![7.3; p_coordinates.len()];
        let shifted = solve(Some(&shifted_initial));
        assert!(shifted.converged);
        let difference = solution
            .velocity
            .iter()
            .chain(&solution.pressure)
            .zip(shifted.velocity.iter().chain(&shifted.pressure))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            difference < 1.0e-11,
            "gauge shift at mesh {n}: {difference:e}"
        );

        let jacobian = &solution
            .picard_linearization
            .as_ref()
            .unwrap()
            .state_jacobian;
        let pressure_rows = v_coordinates.len()..v_coordinates.len() + p_coordinates.len();
        let pin_rows: Vec<_> = pressure_rows
            .filter(|&row| {
                let entries = jacobian.row_ptrs[row]..jacobian.row_ptrs[row + 1];
                let mut nonzero = entries
                    .map(|entry| (jacobian.col_indices[entry], jacobian.values[entry]))
                    .filter(|&(_, value)| value.abs() > 1.0e-12);
                nonzero
                    .next()
                    .is_some_and(|(column, value)| column == row && (value - 1.0).abs() < 1.0e-12)
                    && nonzero.next().is_none()
            })
            .collect();
        assert_eq!(pin_rows.len(), 1, "mesh {n}");
        assert!(solution.pressure[pin_rows[0] - v_coordinates.len()].abs() < 1.0e-12);

        let checked = field_checks(&mesh, &v, &p, &solution);
        assert!(checked.net_flux.abs() < 1.0e-12);
        assert!(checked.pressure_test_mass < 1.0e-12);
        println!(
            "Stokes mesh={n} cells={} dofs={} CPU sparse LU Picard solves={} wall_ms={wall_ms:.3} gauge_shift={difference:.3e} closed_constant={closed_null:.3e} open_trace_constant={released_normal_trace:.3e} {checked:?}",
            mesh.elements.len(),
            v_coordinates.len() + p_coordinates.len(),
            solution.iterations
        );
        levels.push(checked);
    }
    for pair in levels.windows(2) {
        assert!(pair[1].velocity_l2 < 0.25 * pair[0].velocity_l2, "{pair:?}");
        assert!(pair[1].pressure_l2 < 0.50 * pair[0].pressure_l2, "{pair:?}");
        assert!(
            pair[1].divergence_l2 < 0.40 * pair[0].divergence_l2,
            "{pair:?}"
        );
        assert!(
            pair[1].max_cell_mean_divergence < 0.60 * pair[0].max_cell_mean_divergence,
            "{pair:?}"
        );
    }
}

#[test]
fn distorted_stokes_iterative_solver_tracks_iterations_under_refinement() {
    use sonium_solvers::{GmresConfig, IlutConfig, IlutPreconditioner, try_gmres_preconditioned};

    let v = VectorH1Space::new(P2, 2);
    let p = H1Space::new(P1);
    let iter_config = NavierStokesConfig {
        mu: MU,
        rho: 0.0,
        max_picard_iterations: 5,
        min_picard_iterations: 2,
        picard_tolerance: 1.0e-8,
        picard_relaxation: 1.0,
        use_residual_stabilisation: false,
        use_newton_refinement: false,
        use_direct_solver: false,
        linear_solver_backend: LinearSolverBackend::Cpu,
        ..Default::default()
    };

    let mut levels = Vec::new();
    let mut krylov_iters = Vec::new();
    for n in [4usize, 8, 12] {
        let mesh = distorted_square(n);
        let v_coordinates = v.dof_coordinates(&mesh).unwrap();
        let boundary = |[x, y, _]: [f64; 3]| x == 0.0 || x == 1.0 || y == 0.0 || y == 1.0;
        let closed_dofs: Vec<_> = v_coordinates
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(dof, coords)| boundary(coords).then_some(dof))
            .collect();

        let solution = solve_picard_with_velocity_force_from_initial(
            &mesh,
            &v,
            &p,
            &iter_config,
            &|x, y, _| velocity(x, y).to_vec(),
            &closed_dofs,
            |coords, _| force(coords),
            None,
            None,
        );
        assert!(
            solution.converged,
            "iterative Stokes failed on distorted mesh n={n}: residual {}",
            solution.residual
        );
        let checked = field_checks(&mesh, &v, &p, &solution);
        assert!(
            checked.net_flux.abs() < 1.0e-7,
            "n={n} net_flux={}",
            checked.net_flux
        );
        assert!(
            checked.pressure_test_mass < 1.0e-7,
            "n={n} pressure_test_mass={}",
            checked.pressure_test_mass
        );

        // Also solve the exact assembled saddle-point Jacobian with preconditioned
        // GMRES(30) to record verified Krylov iteration growth under refinement.
        let lin = solution
            .picard_linearization
            .as_ref()
            .expect("Picard linearization recorded");
        let jac = &lin.state_jacobian;
        let state: Vec<f64> = solution
            .velocity
            .iter()
            .chain(&solution.pressure)
            .copied()
            .collect();
        let rhs = jac.matvec(&state);
        let rhs_norm = rhs.iter().map(|val| val * val).sum::<f64>().sqrt();
        let ilut = IlutPreconditioner::try_from_csr_with_config(
            jac,
            &IlutConfig::new(1.0e-4, 30, 1.0e-12),
        )
        .expect("saddle ILUT setup");
        let gmres = try_gmres_preconditioned(
            jac,
            &ilut,
            &rhs,
            &GmresConfig {
                restart: 30,
                max_iterations: 200,
                tolerance: 1.0e-10,
                ..Default::default()
            },
        )
        .expect("saddle GMRES solve");
        let true_res = jac
            .matvec(&gmres.x)
            .iter()
            .zip(&rhs)
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt()
            / rhs_norm;
        assert!(
            gmres.converged && true_res <= 1.0e-10,
            "saddle GMRES failed on n={n}: converged={} res={true_res:e}",
            gmres.converged
        );
        println!(
            "Stokes iterative n={n} dofs={} picard_iters={} gmres_ilut_iters={} true_res={true_res:.2e} {checked:?}",
            jac.num_rows, solution.iterations, gmres.iterations
        );
        levels.push(checked);
        krylov_iters.push((n, gmres.iterations));
    }

    for pair in levels.windows(2) {
        assert!(pair[1].velocity_l2 < 0.50 * pair[0].velocity_l2, "{pair:?}");
        assert!(pair[1].pressure_l2 < 0.75 * pair[0].pressure_l2, "{pair:?}");
    }
    // Verify saddle GMRES+ILUT stays well-bounded as mesh refines.
    assert!(
        krylov_iters.iter().all(|&(_, iters)| iters <= 120),
        "excessive iterative saddle growth: {krylov_iters:?}"
    );
}
