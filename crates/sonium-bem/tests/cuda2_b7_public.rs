//! Public opt-in CUDA controls retain checked solve and publication semantics.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::bem_solver::{
    AssemblyMethod, BemProblem, BemSolver, CudaHMatrixAction, CudaHMatrixPreconditioner,
    CudaMlfmmPreconditioner, SolverMethod,
};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_solvers::iterative::DeviceInitialGuess;

fn native_pool() -> Option<MemoryPool<CudaBackend>> {
    match CudaBackend::new(0) {
        Ok(backend) => {
            Some(MemoryPool::new(backend, MemoryPoolConfig::with_cap(512 << 20)).unwrap())
        }
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "required CUDA backend unavailable: {error}"
            );
            eprintln!("SKIP public batched CUDA test: {error}");
            None
        }
    }
}

#[test]
fn public_fused_assembly_preserves_factors_output_and_failure_recovery() {
    let backend = match CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "required CUDA backend unavailable: {error}"
            );
            eprintln!("SKIP public fused assembly: {error}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(128 << 20)).unwrap();
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 1);
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_tolerance(1e-10);
    let mut session = solver.prepare_cuda(&problem, pool.backend()).unwrap();
    assert!(!session.fused_assembly_enabled());
    session.solve_device(&problem).unwrap();
    let baseline = session.download_solution().unwrap();
    session.try_enable_fused_assembly(pool.clone()).unwrap();
    assert!(session.fused_assembly_enabled());
    assert!(session.solution_device().is_some());
    let bytes = pool.bytes_in_use();
    session.try_enable_fused_assembly(pool.clone()).unwrap();
    assert_eq!(pool.bytes_in_use(), bytes);
    let outcome = session.solve_device(&problem).unwrap();
    assert!(outcome.factorization_reused);
    assert!(outcome.relative_residual < 1e-10);
    let fused = session.download_solution().unwrap();
    for (a, b) in fused.coefficients().iter().zip(baseline.coefficients()) {
        assert!((*a - *b).norm() < 1e-10);
    }
    let mut invalid = problem.clone();
    invalid.mesh.nodes[0][0] += 1e-3;
    assert!(session.solve_device(&invalid).is_err());
    assert!(session.solution_device().is_none());
    assert!(session.download_solution().is_err());
    session.solve_device(&problem).unwrap();
    session.disable_fused_assembly();
    assert!(!session.fused_assembly_enabled());
    assert!(session.solution_device().is_some());
    session.solve_device(&problem).unwrap();
}

#[test]
fn public_packed_hmatrix_certifies_correlated_block_rhs_in_every_orientation() {
    let Some(pool) = native_pool() else {
        return;
    };
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 1);
    let n = problem.mesh.elements.len();
    let solver = BemSolver::new()
        .with_solver_method(SolverMethod::Gmres)
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_tolerance(1e-8)
        .with_compressed_exact_residual_certification(n, 1e-7);
    let mut host = vec![Complex64::default(); 4 * n];
    for row in 0..n {
        host[row] = Complex64::new(1.0, 0.0);
        host[n + row] = 2.0 * host[row];
        host[3 * n + row] = Complex64::new((row as f64 / 13.0).sin(), 0.1);
    }
    let mut rhs = pool.try_alloc::<Complex64>(host.len()).unwrap();
    pool.backend().try_copy_h2d(&host, rhs.raw_mut()).unwrap();
    for action in [
        CudaHMatrixAction::Forward,
        CudaHMatrixAction::Transpose,
        CudaHMatrixAction::Hermitian,
    ] {
        let mut session = solver
            .prepare_cuda_hmatrix_block_batched(
                &problem,
                &pool,
                CudaHMatrixPreconditioner::Jacobi,
                action,
            )
            .unwrap();
        assert!(session.batched_execution_enabled());
        // This intentionally covers the dense-only small-Hmatrix edge case.
        assert_eq!(session.low_rank_blocks(), 0);
        let report = session
            .solve_block_device(rhs.raw(), 4, DeviceInitialGuess::Zero)
            .unwrap();
        assert_eq!(report.exact_relative_residuals.as_ref().unwrap().len(), 4);
        assert!(
            report
                .exact_relative_residuals
                .unwrap()
                .iter()
                .all(|r| r.is_finite() && *r <= 1e-7)
        );
        assert!(session.block_solution_device().is_some());
        let mut invalid = host.clone();
        invalid[0] = Complex64::new(f64::NAN, 0.0);
        pool.backend()
            .try_copy_h2d(&invalid, rhs.raw_mut())
            .unwrap();
        assert!(
            session
                .solve_block_device(rhs.raw(), 4, DeviceInitialGuess::Zero)
                .is_err()
        );
        assert!(session.block_solution_device().is_none());
        pool.backend().try_copy_h2d(&host, rhs.raw_mut()).unwrap();
        assert!(
            session
                .solve_block_device(rhs.raw(), 4, DeviceInitialGuess::PreviousSolution)
                .is_err()
        );
        session
            .solve_block_device(rhs.raw(), 4, DeviceInitialGuess::Zero)
            .unwrap();
    }
}

#[test]
fn public_batched_mlfmm_all_near_case_preserves_checked_scattering() {
    let Some(pool) = native_pool() else {
        return;
    };
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 1);
    let solver = BemSolver::new()
        .with_solver_method(SolverMethod::Gmres)
        .with_assembly_method(AssemblyMethod::Mlfmm)
        .with_tolerance(1e-8)
        .with_compressed_exact_residual_certification(problem.mesh.elements.len(), 1e-7);
    let mut session = solver
        .prepare_cuda_mlfmm_batched(&problem, &pool, CudaMlfmmPreconditioner::Jacobi, 16)
        .unwrap();
    assert!(session.batched_execution_enabled());
    assert_eq!(session.far_translations(), 0);
    let report = session
        .solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
        .unwrap();
    assert!(report.exact_relative_residual.unwrap() <= 1e-7);
    assert!(session.solution_device().is_some());
    session
        .solve_incident(
            &problem.incident_field,
            DeviceInitialGuess::PreviousSolution,
        )
        .unwrap();
}

#[test]
fn published_scalar_rhs_view_tracks_the_solution_generation() {
    let Some(pool) = native_pool() else {
        return;
    };
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 0);
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres);
    let mut session = solver
        .prepare_cuda_hmatrix_batched(&problem, &pool, CudaHMatrixPreconditioner::Jacobi)
        .unwrap();
    assert!(session.rhs_device().is_none());
    session
        .solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
        .unwrap();
    assert!(session.rhs_device().is_some());
    let points = [[0.7, 0.3, 2.4], [-0.3, 0.2, -2.4]];
    let mut field = session
        .prepare_accurate_field_workspace(&points, false, Default::default(), 100)
        .unwrap();
    let before = pool.backend().begin_runtime_stats();
    let output = field
        .try_evaluate_scattered(
            pool.backend(),
            session.solution_device().unwrap(),
            &problem.physics,
        )
        .unwrap();
    let stats = pool.backend().runtime_stats_since(before);
    assert_eq!(stats.transfer.h2d_bytes, 0);
    assert_eq!(stats.allocation_operations, 0);
    let mut observed = vec![Complex64::default(); points.len()];
    pool.backend().try_copy_d2h(output, &mut observed).unwrap();
    let expected = session
        .download_solution()
        .unwrap()
        .evaluate_pressure_field_checked(&points)
        .unwrap();
    for (actual, reference) in observed.iter().zip(&expected) {
        assert!((*actual - reference.p_scattered).norm() < 1e-9);
    }
    let mut rhs = vec![Complex64::default(); problem.mesh.elements.len()];
    pool.backend()
        .try_copy_d2h(session.rhs_device().unwrap(), &mut rhs)
        .unwrap();
    assert!(rhs.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    pool.backend()
        .inject_failure(sonium_compute::CudaFailureInjectionPoint::Launch);
    assert!(
        session
            .solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
            .is_err()
    );
    assert!(session.rhs_device().is_none());
    assert!(session.solution_device().is_none());
}
