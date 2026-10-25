//! Public CUDA2 session admission, publication, and fixed-pattern update contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::{Complex32, Complex64};
use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_solvers::iterative::DeviceInitialGuess;
use sonium_solvers::{
    CsrMatrix, CudaLinearSolveSession, LinearSolveConfig, LinearSolverType, LinearSystemAssumption,
};

fn pool() -> Option<MemoryPool<CudaBackend>> {
    match CudaBackend::new_default() {
        Ok(backend) => {
            Some(MemoryPool::new(backend, MemoryPoolConfig::with_cap(64 << 20)).unwrap())
        }
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP CUDA2 session tests: {error}");
            None
        }
    }
}

#[test]
fn cuda2_real_session_reuse_refresh_and_fallback() {
    let Some(pool) = pool() else {
        return;
    };
    let matrix = CsrMatrix::from_triplets(
        3,
        3,
        vec![
            (0, 0, 4.0_f64),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 4.0),
            (1, 2, -1.0),
            (2, 1, -1.0),
            (2, 2, 3.0),
        ],
    );
    let config = LinearSolveConfig {
        solver: LinearSolverType::Cg,
        tolerance: 1e-10,
        max_iterations: 30,
        ..Default::default()
    };
    let mut session = CudaLinearSolveSession::try_new(
        &pool,
        &matrix,
        &config,
        LinearSystemAssumption::PositiveDefinite,
    )
    .unwrap();
    assert!(session.try_enable_cuda2().unwrap());
    let used = pool.backend().begin_runtime_stats().live_allocation_bytes;
    let blocker = pool
        .try_alloc::<i32>((pool.cap_bytes() - used) / std::mem::size_of::<i32>())
        .unwrap();
    let in_use = pool.bytes_in_use();
    let before = pool.backend().begin_runtime_stats();
    assert!(session.try_enable_cuda2().unwrap());
    assert_eq!(pool.bytes_in_use(), in_use);
    assert_eq!(
        pool.backend()
            .runtime_stats_since(before)
            .allocation_operations,
        0
    );
    drop(blocker);
    for scale in [1.0, 2.0, -0.5] {
        let result = session
            .solve_host(
                &[3.0 * scale, 2.0 * scale, 2.0 * scale],
                DeviceInitialGuess::Zero,
            )
            .unwrap();
        assert!(result.converged && result.residual <= config.tolerance);
        assert!(result.x.iter().all(|x| (x - scale).abs() < 1e-9));
    }
    let warm = session
        .solve_host(&[3.0, 2.0, 2.0], DeviceInitialGuess::PreviousSolution)
        .unwrap();
    assert!(warm.residual <= config.tolerance);
    let mut updated = matrix.clone();
    for value in &mut updated.values {
        *value *= 2.0;
    }
    session.try_update_matrix(&updated).unwrap();
    assert!(session.solution_device().is_none());
    let result = session
        .solve_host(&[6.0, 4.0, 4.0], DeviceInitialGuess::PreviousSolution)
        .unwrap();
    assert!(result.x.iter().all(|x| (x - 1.0).abs() < 1e-9));
    let zero_warm = session
        .solve_host(&[0.0; 3], DeviceInitialGuess::PreviousSolution)
        .unwrap();
    assert!(zero_warm.converged && zero_warm.residual <= config.tolerance);
    assert!(zero_warm.x.iter().all(|x| x.abs() <= config.tolerance));
    let changed = CsrMatrix::from_triplets(3, 3, vec![(0, 0, 2.0), (1, 1, 2.0), (2, 2, 2.0)]);
    assert!(session.try_update_matrix(&changed).is_err());
    assert!(session.solution_device().is_none());
    assert!(
        session
            .solve_host(&[6.0, 4.0, 4.0], DeviceInitialGuess::PreviousSolution)
            .is_err()
    );
    let zero = session
        .solve_host(&[0.0; 3], DeviceInitialGuess::Zero)
        .unwrap();
    assert!(zero.x.iter().all(|x| *x == 0.0));
    let mut invalid = updated.clone();
    invalid.values[0] = f64::NAN;
    assert!(session.try_update_matrix(&invalid).is_err());
    assert!(
        session
            .solve_host(&[6.0, 4.0, 4.0], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
    session.disable_cuda2();
    assert!(!session.cuda2_enabled());
    assert!(
        session
            .solve_host(&[6.0, 4.0, 4.0], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
}

#[test]
fn cuda2_complex_session_and_unsupported_checked_fallback() {
    let Some(pool) = pool() else {
        return;
    };
    let c = |re, im| Complex64::new(re, im);
    let matrix = CsrMatrix::from_triplets(
        2,
        2,
        vec![
            (0, 0, c(3.0, 0.2)),
            (0, 1, c(-1.0, 0.3)),
            (1, 0, c(0.2, -0.5)),
            (1, 1, c(2.0, -0.1)),
        ],
    );
    let config = LinearSolveConfig {
        solver: LinearSolverType::GmresIlu,
        tolerance: 1e-10,
        restart: 4,
        max_iterations: 20,
        ..Default::default()
    };
    let mut session =
        CudaLinearSolveSession::try_new(&pool, &matrix, &config, LinearSystemAssumption::General)
            .unwrap();
    assert!(session.try_enable_cuda2().unwrap());
    for rhs in [
        vec![c(1.0, 2.0), c(-0.5, 0.3)],
        vec![c(2.0, -1.0), c(0.4, 0.7)],
    ] {
        assert!(
            session
                .solve_host(&rhs, DeviceInitialGuess::Zero)
                .unwrap()
                .residual
                <= config.tolerance
        );
    }
    let mut refreshed = matrix.clone();
    refreshed.values[0] += c(0.3, 0.1);
    session.try_update_matrix(&refreshed).unwrap();
    assert!(
        session
            .solve_host(&[c(1.0, 0.0), c(0.0, 1.0)], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
    let matrix32 = CsrMatrix::from_triplets(
        2,
        2,
        vec![
            (0, 0, Complex32::new(2.0, 0.0)),
            (1, 1, Complex32::new(3.0, 0.0)),
        ],
    );
    let config32 = LinearSolveConfig {
        solver: LinearSolverType::Gmres,
        tolerance: 1e-5,
        ..Default::default()
    };
    let mut fallback = CudaLinearSolveSession::try_new(
        &pool,
        &matrix32,
        &config32,
        LinearSystemAssumption::General,
    )
    .unwrap();
    assert!(!fallback.try_enable_cuda2().unwrap());
    assert!(!fallback.cuda2_enabled());
    assert!(
        fallback
            .solve_host(
                &[Complex32::new(2.0, 0.0), Complex32::new(3.0, 0.0)],
                DeviceInitialGuess::Zero
            )
            .unwrap()
            .converged
    );
}

#[test]
fn cuda2_large_and_unvalidated_preconditioners_retain_standard() {
    let Some(pool) = pool() else {
        return;
    };
    let large = CsrMatrix::from_triplets(1025, 1025, (0..1025).map(|i| (i, i, 2.0_f64)).collect());
    let config = LinearSolveConfig {
        solver: LinearSolverType::Gmres,
        restart: 4,
        max_iterations: 8,
        ..Default::default()
    };
    let mut session =
        CudaLinearSolveSession::try_new(&pool, &large, &config, LinearSystemAssumption::General)
            .unwrap();
    assert!(!session.try_enable_cuda2().unwrap());
    assert!(
        session
            .solve_host(&vec![2.0; 1025], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
    let small = CsrMatrix::from_triplets(2, 2, vec![(0, 0, 2.0_f64), (1, 1, 3.0)]);
    let jacobi = LinearSolveConfig {
        solver: LinearSolverType::GmresJacobi,
        ..config
    };
    let mut session =
        CudaLinearSolveSession::try_new(&pool, &small, &jacobi, LinearSystemAssumption::General)
            .unwrap();
    assert!(!session.try_enable_cuda2().unwrap());
    assert!(
        session
            .solve_host(&[2.0, 3.0], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
    let periodic = LinearSolveConfig {
        solver: LinearSolverType::Gmres,
        exact_residual_check_interval: 1,
        ..config.clone()
    };
    let mut checked =
        CudaLinearSolveSession::try_new(&pool, &small, &periodic, LinearSystemAssumption::General)
            .unwrap();
    assert!(!checked.try_enable_cuda2().unwrap());
    assert!(
        checked
            .solve_host(&[2.0, 3.0], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
}

#[test]
fn cuda2_nonconvergence_hides_previous_publication_and_recovers() {
    let Some(pool) = pool() else {
        return;
    };
    let matrix = CsrMatrix::from_triplets(3, 3, vec![(0, 0, 2.0_f64), (1, 1, 3.0), (2, 2, 5.0)]);
    let config = LinearSolveConfig {
        solver: LinearSolverType::Cg,
        max_iterations: 1,
        tolerance: 1e-12,
        ..Default::default()
    };
    let mut session = CudaLinearSolveSession::try_new(
        &pool,
        &matrix,
        &config,
        LinearSystemAssumption::PositiveDefinite,
    )
    .unwrap();
    assert!(session.try_enable_cuda2().unwrap());
    session
        .solve_host(&[0.0; 3], DeviceInitialGuess::Zero)
        .unwrap();
    assert!(session.solution_device().is_some());
    assert!(
        session
            .solve_host(&[1.0; 3], DeviceInitialGuess::Zero)
            .is_err()
    );
    assert!(session.solution_device().is_none());
    assert!(
        session
            .solve_host(&[0.0; 3], DeviceInitialGuess::PreviousSolution)
            .is_err()
    );
    assert!(
        session
            .solve_host(&[0.0; 3], DeviceInitialGuess::Zero)
            .unwrap()
            .converged
    );
}

#[test]
fn cuda2_real_identity_gmres_public_result() {
    let Some(pool) = pool() else {
        return;
    };
    let matrix = CsrMatrix::from_triplets(
        3,
        3,
        vec![
            (0, 0, 3.0_f64),
            (0, 1, -0.5),
            (1, 0, -1.0),
            (1, 1, 3.0),
            (1, 2, -0.5),
            (2, 1, -1.0),
            (2, 2, 3.0),
        ],
    );
    let config = LinearSolveConfig {
        solver: LinearSolverType::Gmres,
        restart: 4,
        max_iterations: 20,
        tolerance: 1e-10,
        ..Default::default()
    };
    let mut session =
        CudaLinearSolveSession::try_new(&pool, &matrix, &config, LinearSystemAssumption::General)
            .unwrap();
    assert!(session.try_enable_cuda2().unwrap());
    let result = session
        .solve_host(&[2.5, 1.5, 2.0], DeviceInitialGuess::Zero)
        .unwrap();
    assert!(result.converged && result.residual <= config.tolerance);
    assert!(result.x.iter().all(|x| (*x - 1.0).abs() < 1e-9));
}
