//! Compare packed independent solves and block GMRES through physical field certification.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64 as C;
    use serde_json::json;
    use sha2::{Digest, Sha256};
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
    let elapsed = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let norm = |v: &[C]| v.iter().fold(0.0_f64, |a, z| a.hypot(z.norm()));
    let application_start = Instant::now();
    let radius = 0.2;
    let ka = 0.5;
    let width = 4;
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
    let mut hash = Sha256::new();
    for node in &problem.mesh.nodes {
        for x in node {
            hash.update(x.to_le_bytes());
        }
    }
    for e in &problem.mesh.elements {
        for i in &e.connectivity {
            hash.update((*i as u64).to_le_bytes());
        }
    }
    let geometry_hash = format!("{:x}", hash.finalize());
    let fixture_preparation_ms = elapsed(application_start);
    let backend_start = Instant::now();
    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(4 << 30))?;
    let backend_initialization_ms = elapsed(backend_start);
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_tolerance(1e-8)
        .with_gmres_restart(30)
        .with_max_iterations(400);
    let started = Instant::now();
    let mut baseline = solver.prepare_cuda_hmatrix_block_batched(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::Jacobi,
        CudaHMatrixAction::Forward,
    )?;
    let baseline_setup_ms = elapsed(started);
    let started = Instant::now();
    let mut candidate = solver.prepare_cuda_hmatrix_block_batched(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::Jacobi,
        CudaHMatrixAction::Forward,
    )?;
    let candidate_setup_ms = elapsed(started);
    assert!(baseline.batched_execution_enabled() && candidate.batched_execution_enabled());
    assert!(
        candidate.low_rank_blocks() > 0
            && candidate.low_rank_blocks() == baseline.low_rank_blocks()
    );
    let reference_start = Instant::now();
    // A bounded cached verification matrix is valid for fixed geometry/k/BCs.
    // Both arms use it only for certification, never as the solve operator.
    let full = build_tbem_system_stabilized(
        &problem.mesh.elements,
        &problem.mesh.nodes,
        &problem.physics,
        1.0,
        PhysicsParams::optimal_beta_scale(problem.ka()),
    );
    let reference_assembly_ms = elapsed(reference_start);
    let centers: Vec<_> = problem.mesh.elements.iter().map(|e| e.center).collect();
    let normals: Vec<_> = problem.mesh.elements.iter().map(|e| e.normal).collect();
    let beta = problem
        .physics
        .burton_miller_beta_scaled(PhysicsParams::optimal_beta_scale(problem.ka()));
    let input_start = Instant::now();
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
    let mut block = pool.try_alloc::<C>(rhs.len())?;
    pool.backend().try_copy_h2d(&rhs, block.raw_mut())?;
    let mut columns = (0..width)
        .map(|_| pool.try_alloc::<C>(n))
        .collect::<Result<Vec<_>, _>>()?;
    for (column, values) in columns.iter_mut().zip(rhs.chunks(n)) {
        pool.backend().try_copy_h2d(values, column.raw_mut())?;
    }
    pool.backend().try_synchronize()?;
    let common_rhs_setup_ms = elapsed(input_start);
    let points: Vec<_> = (0..19)
        .map(|i| {
            let theta = 0.05 + i as f64 * (std::f64::consts::PI - 0.1) / 18.0;
            [2.4 * theta.sin(), 0.0, 2.4 * theta.cos()]
        })
        .collect();
    let reference_start = Instant::now();
    let mut expected = Vec::new();
    let mut reference_changes = Vec::new();
    for direction in &directions {
        let angles: Vec<_> = points
            .iter()
            .map(|x| {
                ((x[0] * direction[0] + x[2] * direction[2]) / 2.4)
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
        let change = norm(
            &first
                .pressure
                .iter()
                .zip(&second.pressure)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm(&second.pressure);
        assert!(change < 1e-11);
        reference_changes.push(change);
        expected.push(
            second
                .pressure
                .iter()
                .zip(&points)
                .map(|(p, x)| {
                    p - C::from_polar(
                        1.0,
                        problem.physics.wave_number * (x[0] * direction[0] + x[2] * direction[2]),
                    )
                })
                .collect::<Vec<_>>(),
        );
    }
    let mie_reference_setup_ms = elapsed(reference_start);
    let mut rows = Vec::new();
    for round in 0..=3 {
        for sample in 0..if round == 0 { 1 } else { 10 } {
            for arm in if (round + sample) % 2 == 0 {
                [0, 1]
            } else {
                [1, 0]
            } {
                let before = pool.backend().begin_runtime_stats();
                let started = Instant::now();
                let mut output = vec![C::default(); rhs.len()];
                let mut iterations = Vec::new();
                if arm == 0 {
                    for col in 0..width {
                        let report =
                            baseline.solve_device(columns[col].raw(), DeviceInitialGuess::Zero)?;
                        iterations.push(report.iterations);
                        pool.backend().try_copy_d2h(
                            baseline.solution_device().ok_or("missing scalar output")?,
                            &mut output[col * n..(col + 1) * n],
                        )?;
                    }
                } else {
                    let report = candidate.solve_block_device(
                        block.raw(),
                        width,
                        DeviceInitialGuess::Zero,
                    )?;
                    iterations.push(report.iterations);
                    pool.backend().try_copy_d2h(
                        candidate
                            .block_solution_device()
                            .ok_or("missing block output")?,
                        &mut output,
                    )?;
                }
                pool.backend().try_synchronize()?;
                let solve_download_ms = elapsed(started);
                let certification_start = Instant::now();
                let mut residuals = Vec::new();
                for (x, b) in output.chunks(n).zip(rhs.chunks(n)) {
                    residuals.push(
                        norm(
                            &full
                                .matrix
                                .matvec(x)
                                .iter()
                                .zip(b)
                                .map(|(a, b)| a - b)
                                .collect::<Vec<_>>(),
                        ) / norm(b),
                    );
                }
                let certification_ms = elapsed(certification_start);
                let field_start = Instant::now();
                let mut field_errors = Vec::new();
                let mut phase_errors = Vec::new();
                for (x, reference) in output.chunks(n).zip(&expected) {
                    let actual = compute_scattered_field_checked(
                        &points,
                        &problem.mesh.elements,
                        &problem.mesh.nodes,
                        x,
                        None,
                        &problem.physics,
                        BasisOrder::Constant,
                    )?;
                    field_errors.push(
                        norm(
                            &actual
                                .iter()
                                .zip(reference)
                                .map(|(a, b)| a - b)
                                .collect::<Vec<_>>(),
                        ) / norm(reference),
                    );
                    let floor = reference.iter().map(|z| z.norm()).fold(0.0_f64, f64::max) * 1e-6;
                    phase_errors.push(
                        actual
                            .iter()
                            .zip(reference)
                            .filter(|(a, b)| a.norm() > floor && b.norm() > floor)
                            .map(|(a, b)| (a * b.conj()).arg().abs())
                            .fold(0.0_f64, f64::max),
                    );
                }
                let field_ms = elapsed(field_start);
                let total_ms = elapsed(started);
                let stats = pool.backend().runtime_stats_since(before);
                if residuals.iter().any(|r| !r.is_finite() || *r > 1e-3)
                    || field_errors.iter().any(|e| !e.is_finite() || *e > 1e-2)
                {
                    return Err("physical workflow failed independent residual/field target".into());
                }
                rows.push(json!({"round":round,"sample":sample,"warmup":round==0,"arm":if arm==0 {"packed_independent"}else{"packed_block"},
                "solve_download_ms":solve_download_ms,"certification_ms":certification_ms,"field_ms":field_ms,"total_ms":total_ms,
                "iterations":iterations,"independent_residuals":residuals,"field_relative_complex_errors":field_errors,"max_phase_errors_rad_above_relative_amplitude_floor_1e_minus_6":phase_errors,
                "launches":stats.kernel_launches,"syncs":stats.synchronization_calls,"h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes,"allocations":stats.allocation_operations}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"task":"B5","mode":"controlled_packed_independent_vs_block","geometry_hash":geometry_hash,
        "formulation":"exterior direct Burton-Miller exp(-i omega t), optimal beta_scale0.2","basis":"constant discontinuous Tri3","geometry_order":1,"dtype":"complex64 (two f64 components)",
        "N":n,"nrhs":width,"frequency_count":1,"ka":ka,"kD_exact_sphere":2.0*ka,"low_rank_blocks":candidate.low_rank_blocks(),
        "baseline_setup_ms":baseline_setup_ms,"candidate_setup_ms":candidate_setup_ms,
        "fixture_preparation_ms":fixture_preparation_ms,"backend_initialization_ms":backend_initialization_ms,
        "startup_phase_scope":"fixture and common CUDA backend/pool initialization measured directly; per-arm constructors separate; whole process also prepares the other comparison arm","common_rhs_setup_ms":common_rhs_setup_ms,
        "full_reference_assembly_ms":reference_assembly_ms,"full_reference_bytes":n*n*16,"mie_reference_setup_ms":mie_reference_setup_ms,"mie_reference_changes":reference_changes,
        "receiver_count_per_source":points.len(),"source_directions":directions,"initial_guess":"zero for every arm/sample",
        "verification_scope":"independent full CPU TBEM residual for every RHS and 19-point scattered Mie field for every source inside every timed sample; cached exact matrix is verification only",
        "target_residual":1e-3,"target_field_relative_complex_error":1e-2,"peak_device_bytes_combined_retained_sessions":pool.high_water_bytes(),"rows":rows})
        )?
    );
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("this packed physical workflow requires --features cuda".into())
}
