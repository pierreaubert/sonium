//! Independent Mie certification of a genuine compressed multi-source block solve.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64 as C;
    use serde_json::json;
    use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
    use sonium_bem::core::bem_solver::{
        AssemblyMethod, BemProblem, BemSolver, CudaHMatrixAction, CudaHMatrixPreconditioner,
        SolverMethod,
    };
    use sonium_bem::core::incident::IncidentField;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::compute_scattered_field_checked;
    use sonium_bem::core::types::{BasisOrder, BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    use sonium_wave::analytical::try_sphere_scattering_3d;
    use std::time::Instant;
    let radius = 0.2;
    let ka = 0.5;
    let mut problem = BemProblem::try_rigid_sphere_scattering(
        radius,
        ka * 343.0 / (2.0 * std::f64::consts::PI * radius),
        343.0,
        1.21,
    )?;
    problem.mesh = generate_icosphere_mesh(radius, 3);
    for (i, e) in problem.mesh.elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::Velocity(vec![C::default()]);
    }
    let n = problem.mesh.elements.len();
    let width = 4;
    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(2 << 30))?;
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_tolerance(1e-8)
        .with_gmres_restart(30)
        .with_max_iterations(400);
    let started = Instant::now();
    let mut session = solver.prepare_cuda_hmatrix_block_batched(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::Jacobi,
        CudaHMatrixAction::Forward,
    )?;
    let setup_ms = started.elapsed().as_secs_f64() * 1e3;
    assert!(session.low_rank_blocks() > 0);
    let centers: Vec<_> = problem.mesh.elements.iter().map(|e| e.center).collect();
    let normals: Vec<_> = problem.mesh.elements.iter().map(|e| e.normal).collect();
    let beta = problem
        .physics
        .burton_miller_beta_scaled(PhysicsParams::optimal_beta_scale(problem.ka()));
    let mut rhs = Vec::new();
    let mut directions = Vec::new();
    for col in 0..width {
        let angle = col as f64 * 0.7;
        let direction = [angle.sin(), 0.0, angle.cos()];
        directions.push(direction);
        rhs.extend(
            IncidentField::PlaneWave {
                direction,
                amplitude: C::new(1.0, 0.0),
            }
            .compute_rhs_with_beta(&centers, &normals, &problem.physics, beta),
        );
    }
    let mut device = pool.try_alloc::<C>(rhs.len())?;
    pool.backend().try_copy_h2d(&rhs, device.raw_mut())?;
    let started = Instant::now();
    let report = session.solve_block_device(device.raw(), width, DeviceInitialGuess::Zero)?;
    let mut output = vec![C::default(); rhs.len()];
    pool.backend().try_copy_d2h(
        session
            .block_solution_device()
            .ok_or("missing published block")?,
        &mut output,
    )?;
    let solve_download_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    let full = build_tbem_system_stabilized(
        &problem.mesh.elements,
        &problem.mesh.nodes,
        &problem.physics,
        1.0,
        PhysicsParams::optimal_beta_scale(problem.ka()),
    );
    let full_reference_setup_ms = started.elapsed().as_secs_f64() * 1e3;
    let norm = |v: &[C]| v.iter().fold(0.0_f64, |a, z| a.hypot(z.norm()));
    let points: Vec<_> = (0..19)
        .map(|i| {
            let theta = 0.05 + i as f64 * (std::f64::consts::PI - 0.1) / 18.0;
            [2.4 * theta.sin(), 0.0, 2.4 * theta.cos()]
        })
        .collect();
    let mut rows = Vec::new();
    let started = Instant::now();
    for col in 0..width {
        let actual = &output[col * n..(col + 1) * n];
        let action = full.matrix.matvec(actual);
        let b = &rhs[col * n..(col + 1) * n];
        let residual =
            norm(&action.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm(b);
        let scattered = compute_scattered_field_checked(
            &points,
            &problem.mesh.elements,
            &problem.mesh.nodes,
            actual,
            None,
            &problem.physics,
            BasisOrder::Constant,
        )?;
        let angles: Vec<_> = points
            .iter()
            .map(|x| {
                ((x[0] * directions[col][0] + x[2] * directions[col][2]) / 2.4)
                    .clamp(-1.0, 1.0)
                    .acos()
            })
            .collect();
        let first = try_sphere_scattering_3d(
            problem.physics.wave_number,
            radius,
            40,
            vec![2.4],
            angles.clone(),
        )?;
        let second =
            try_sphere_scattering_3d(problem.physics.wave_number, radius, 80, vec![2.4], angles)?;
        let reference_change = norm(
            &first
                .pressure
                .iter()
                .zip(&second.pressure)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm(&second.pressure);
        let expected: Vec<_> = second
            .pressure
            .iter()
            .zip(&points)
            .map(|(p, x)| {
                p - C::from_polar(
                    1.0,
                    problem.physics.wave_number
                        * (x[0] * directions[col][0] + x[2] * directions[col][2]),
                )
            })
            .collect();
        let field_error = norm(
            &scattered
                .iter()
                .zip(&expected)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm(&expected);
        let amplitude_floor = expected.iter().map(|z| z.norm()).fold(0.0_f64, f64::max) * 1e-6;
        let phase_error = scattered
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.norm() > amplitude_floor && b.norm() > amplitude_floor)
            .map(|(a, b)| (a * b.conj()).arg().abs())
            .fold(0.0_f64, f64::max);
        rows.push(json!({"column":col,"direction":directions[col],"independent_full_tbem_residual":residual,
            "mie_reference_change_40_to_80":reference_change,"relative_complex_scattered_field_error":field_error,
            "max_phase_error_rad_above_floor":phase_error,"phase_amplitude_floor_pa":amplitude_floor,
            "passed":residual<1e-3&&reference_change<1e-11&&field_error<1e-2}));
    }
    let passed = rows.iter().all(|r| r["passed"] == true);
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"task":"B5","mode":"physical_multi_source","N":n,"nrhs":width,"ka":ka,
        "low_rank_blocks":session.low_rank_blocks(),"setup_ms":setup_ms,"solve_download_ms":solve_download_ms,
        "full_reference_setup_ms":full_reference_setup_ms,"certification_and_field_ms":started.elapsed().as_secs_f64()*1e3,
        "block_iterations":report.iterations,"rows":rows,"passed":passed,"timing_scope":"one physical certification, not performance promotion"})
        )?
    );
    if !passed {
        return Err("multi-source physical gate failed".into());
    }
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("this physical source study requires --features cuda".into())
}
