//! Independently certified public H-matrix scattering workflow comparison.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use sonium_bem::core::PhysicsParams;
    use sonium_bem::core::assembly::{
        hmatrix::apply_tbem_stabilized_exact, tbem::build_tbem_system_stabilized,
    };
    use sonium_bem::core::bem_solver::{
        AssemblyMethod, BemProblem, BemSolver, CudaHMatrixBemSession, CudaHMatrixPreconditioner,
        SolverMethod,
    };
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    use sonium_wave::analytical::try_sphere_scattering_3d;
    use std::time::Instant;

    let args: Vec<_> = std::env::args().collect();
    let subdivision: usize = args.get(1).map_or("3", String::as_str).parse()?;
    let ka: f64 = args.get(2).map_or("0.5", String::as_str).parse()?;
    let smoke = args.get(3).is_some_and(|arg| arg.starts_with("smoke"));
    let cached_reference = args.get(3).is_some_and(|arg| arg.contains("cached"));
    if subdivision > 3 || !ka.is_finite() || ka <= 0.0 {
        return Err("bounded public study requires subdivision<=3 and finite positive ka".into());
    }
    let radius = 0.2;
    let frequency = ka * 343.0 / (2.0 * std::f64::consts::PI * radius);
    let mut problem = BemProblem::try_rigid_sphere_scattering(radius, frequency, 343.0, 1.21)?;
    problem.mesh = generate_icosphere_mesh(radius, subdivision);
    let n = problem.mesh.elements.len();
    let mut hash = Sha256::new();
    for p in &problem.mesh.nodes {
        for x in p {
            hash.update(x.to_le_bytes());
        }
    }
    for e in &problem.mesh.elements {
        for &i in &e.connectivity {
            hash.update((i as u64).to_le_bytes());
        }
    }
    let geometry_hash = format!("{:x}", hash.finalize());
    let backend_started = Instant::now();
    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(2 << 30))?;
    let backend_setup_ms = backend_started.elapsed().as_secs_f64() * 1e3;
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_gmres_restart(30)
        .with_max_iterations(300)
        .with_tolerance(1e-8)
        .with_compressed_exact_residual_certification(if cached_reference { 0 } else { n }, 1e-3);
    let started = Instant::now();
    let mut baseline =
        solver.prepare_cuda_hmatrix(&problem, &pool, CudaHMatrixPreconditioner::Jacobi)?;
    let baseline_setup_ms = started.elapsed().as_secs_f64() * 1e3;
    let baseline_pool_bytes = pool.bytes_in_use();
    let started = Instant::now();
    let mut candidate =
        solver.prepare_cuda_hmatrix_batched(&problem, &pool, CudaHMatrixPreconditioner::Jacobi)?;
    let candidate_setup_ms = started.elapsed().as_secs_f64() * 1e3;
    let candidate_incremental_pool_bytes = pool.bytes_in_use() - baseline_pool_bytes;
    assert!(!baseline.batched_execution_enabled() && candidate.batched_execution_enabled());
    assert_eq!(baseline.low_rank_blocks(), candidate.low_rank_blocks());
    if n >= 1280 && candidate.low_rank_blocks() == 0 {
        return Err("compressed physical workflow must contain genuine low-rank blocks".into());
    }
    let reference_setup = Instant::now();
    let mut cache_parity = None;
    let reference_matrix = if cached_reference {
        let mut elements = problem.mesh.elements.clone();
        for (i, element) in elements.iter_mut().enumerate() {
            element.dof_addresses = vec![i];
        }
        let beta = PhysicsParams::optimal_beta_scale(problem.ka());
        let reference = build_tbem_system_stabilized(
            &elements,
            &problem.mesh.nodes,
            &problem.physics,
            1.0,
            beta,
        )
        .matrix;
        let probe: Vec<_> = (0..n)
            .map(|i| Complex64::new((i as f64).sin(), (0.7 * i as f64).cos()))
            .collect();
        let direct = apply_tbem_stabilized_exact(
            &elements,
            &problem.mesh.nodes,
            &problem.physics,
            1.0,
            beta,
            &probe,
        )?;
        let cached = reference.matvec(&probe);
        let error = cached
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>()
            .sqrt()
            / direct.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if !error.is_finite() || error > 1e-12 {
            return Err("cached independent reference differs from matrix-free TBEM".into());
        }
        cache_parity = Some(error);
        Some(reference)
    } else {
        None
    };
    let reference_setup_ms = reference_setup.elapsed().as_secs_f64() * 1e3;
    let theta: Vec<f64> = (0..19)
        .map(|i| 0.05 + i as f64 * (std::f64::consts::PI - 0.1) / 18.0)
        .collect();
    let receiver_radius = 2.4;
    let points: Vec<_> = theta
        .iter()
        .map(|t| [receiver_radius * t.sin(), 0.0, receiver_radius * t.cos()])
        .collect();
    let reference40 = try_sphere_scattering_3d(
        problem.physics.wave_number,
        radius,
        40,
        vec![receiver_radius],
        theta.clone(),
    )?;
    let reference80 = try_sphere_scattering_3d(
        problem.physics.wave_number,
        radius,
        80,
        vec![receiver_radius],
        theta,
    )?;
    let norm = |values: &[Complex64]| values.iter().fold(0.0_f64, |s, z| s.hypot(z.norm()));
    let reference_change = norm(
        &reference40
            .pressure
            .iter()
            .zip(&reference80.pressure)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm(&reference80.pressure);
    if reference_change > 1e-11 || !reference_change.is_finite() {
        return Err("Mie reference did not converge".into());
    }
    let expected: Vec<_> = reference80
        .pressure
        .iter()
        .zip(&points)
        .map(|(p, x)| *p - Complex64::from_polar(1.0, problem.physics.wave_number * x[2]))
        .collect();
    let measure = |arm: usize,
                   session: &mut CudaHMatrixBemSession<'_>,
                   round: usize,
                   sample: usize|
     -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let counters = pool.backend().begin_runtime_stats();
        let total = Instant::now();
        let report = session.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
        let solve_ms = total.elapsed().as_secs_f64() * 1e3;
        let download = Instant::now();
        let solution = session.download_solution()?;
        let download_ms = download.elapsed().as_secs_f64() * 1e3;
        let certification = Instant::now();
        let independent_residual = if let Some(reference) = &reference_matrix {
            let mut rhs = vec![Complex64::default(); n];
            pool.backend().try_copy_d2h(
                session.rhs_device().ok_or("published RHS unavailable")?,
                &mut rhs,
            )?;
            let actual = reference.matvec(solution.coefficients());
            let residual = norm(
                &actual
                    .iter()
                    .zip(&rhs)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            ) / norm(&rhs).max(f64::MIN_POSITIVE);
            if !residual.is_finite() || residual > 1e-3 {
                return Err("prepared independent residual failed".into());
            }
            Some(residual)
        } else {
            report.exact_relative_residual
        };
        let external_certification_ms = certification.elapsed().as_secs_f64() * 1e3;
        let field = Instant::now();
        let fields = solution.evaluate_pressure_field_checked(&points)?;
        let field_ms = field.elapsed().as_secs_f64() * 1e3;
        let total_ms = total.elapsed().as_secs_f64() * 1e3;
        let stats = pool.backend().runtime_stats_since(counters);
        let errors: Vec<_> = fields
            .iter()
            .zip(&expected)
            .map(|(p, r)| p.p_scattered - r)
            .collect();
        let field_error = norm(&errors) / norm(&expected);
        let physical_pass = field_error.is_finite() && field_error <= 1e-2;
        let floor = expected.iter().map(|z| z.norm()).fold(0.0_f64, f64::max) * 1e-6;
        let phase_error = fields
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.p_scattered.norm() > floor && b.norm() > floor)
            .map(|(a, b)| (a.p_scattered * b.conj()).arg().abs())
            .fold(0.0_f64, f64::max);
        Ok(
            json!({"round":round,"sample":sample,"arm":if arm==0 {"baseline"} else {"candidate"},
            "initial":"zero","iterations":report.iterations,"represented_residual":report.compressed_relative_residual,
            "independent_residual":independent_residual,"independent_residual_scope":if cached_reference {"full independently assembled uncompressed host TBEM matrix action per timed solve; cache certified against matrix-free TBEM at setup"} else {"full uncompressed host TBEM action inside every timed public solve"},
            "external_certification_ms":external_certification_ms,
            "public_solve_ms":solve_ms,"solve_with_certification_ms":solve_ms+external_certification_ms,"download_ms":download_ms,"field_ms":field_ms,"total_ms":total_ms,
            "field_relative_l2_error":field_error,"physical_gate_passed":physical_pass,
            "phase_amplitude_floor_pa":floor,"max_phase_error_rad_above_floor":phase_error,
            "max_absolute_field_error_pa":errors.iter().map(|z|z.norm()).fold(0.0_f64,f64::max),
            "launches":stats.kernel_launches,"syncs":stats.synchronization_calls,
            "h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes,
            "allocations":stats.allocation_operations,"combined_live_device_bytes":stats.live_allocation_bytes}),
        )
    };
    let first = vec![
        measure(0, &mut baseline, 0, 0)?,
        measure(1, &mut candidate, 0, 0)?,
    ];
    let mut rows = Vec::new();
    if !smoke && first.iter().all(|row| row["physical_gate_passed"] == true) {
        for round in 0..3 {
            for sample in 0..10 {
                for order in 0..2 {
                    let arm = (order + sample + round) % 2;
                    let session = if arm == 0 {
                        &mut baseline
                    } else {
                        &mut candidate
                    };
                    rows.push(measure(arm, session, round, sample)?);
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"sonium.cuda2-bem.public-workflow/v1",
            "task":"B7","N":n,"geometry_hash":geometry_hash,"geometry":"radius0.2icosphere","basis":"constant discontinuous Tri3","geometry_order":1,
            "kD":2.0*ka,"ka_radius":ka,"method":"Hmatrix","preconditioner":"identical point Jacobi","dtype":"c64","backend":"native CUDA",
            "source":"unit plane wave +z","receivers":points,"field_target":1e-2,"solver_tolerance":1e-8,"independent_residual_target":1e-3,
            "reference_40_80_change":reference_change,"low_rank_blocks":candidate.low_rank_blocks(),"compression_ratio":candidate.compression_ratio(),
            "common_backend_setup_ms":backend_setup_ms,
            "reference_matrix_bytes":if cached_reference {16*n*n} else {0},"reference_setup_ms":reference_setup_ms,"reference_cache_action_parity":cache_parity,"cached_reference":cached_reference,
            "baseline_setup_ms":baseline_setup_ms,"candidate_setup_ms":candidate_setup_ms,"baseline_pool_bytes":baseline_pool_bytes,"candidate_incremental_pool_bytes":candidate_incremental_pool_bytes,
            "cold_first_pair":first,"warm_rows":rows,"smoke":smoke,"sample_design":if smoke {"one cold pair, no performance promotion"} else {"3 rounds x10 interleaved warm pairs, zero initial guesses"},
            "timing_scope":"public solve, full independent residual certification, required solution download and checked physical field evaluation; one-time prepared reference setup reported separately",
            "missing_metrics":{"certification_ms":if cached_reference {"external_certification_ms separately measured"} else {"included in public solve, not separately observable"},"peak_host_bytes":"not instrumented","HBM_traffic":"not measured","occupancy_spills":"not measured"},
            "automatic_dispatch":false
        }))?
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("This workflow requires --features cuda and native CUDA execution");
    std::process::exit(2);
}
