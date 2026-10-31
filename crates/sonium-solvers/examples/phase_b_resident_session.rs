//! Phase B4 probe: end-to-end resident CUDA session timings.
//!
//! One shifted-Poisson sequence at ~100k DOFs, solved three ways:
//! CPU stateless GMRES+AMG (fresh build per solve), CPU
//! [`LaggedAmgSession`], and the persistent device-resident
//! [`CudaLinearSolveSession`] (setup timed separately so host AMG
//! construction + upload are never hidden inside a "device solve"
//! number). Every CUDA solve prints its typed residency report.
//!
//! Run: `cargo run --release -p sonium-solvers --features cuda --example phase_b_resident_session`

use std::time::Instant;

use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_solvers::CsrMatrix;
use sonium_solvers::iterative::DeviceInitialGuess;
use sonium_solvers::solve::{
    CudaLinearSolveSession, LaggedAmgSession, LinearSolveConfig, LinearSolverType,
    LinearSystemAssumption, solve_real_with_guess_and_assumption,
};

fn shifted_poisson(n_side: usize, shift: f64) -> CsrMatrix<f64> {
    let n = n_side * n_side;
    let mut row_ptrs = Vec::with_capacity(n + 1);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    row_ptrs.push(0);
    for i in 0..n_side {
        for j in 0..n_side {
            let idx = i * n_side + j;
            let mut entries = vec![(idx, 4.0 + shift)];
            if i > 0 {
                entries.push((idx - n_side, -1.0));
            }
            if i + 1 < n_side {
                entries.push((idx + n_side, -1.0));
            }
            if j > 0 {
                entries.push((idx - 1, -1.0));
            }
            if j + 1 < n_side {
                entries.push((idx + 1, -1.0));
            }
            entries.sort_by_key(|(col, _)| *col);
            for (col, value) in entries {
                col_indices.push(col);
                values.push(value);
            }
            row_ptrs.push(col_indices.len());
        }
    }
    CsrMatrix::from_raw_parts(n, n, row_ptrs, col_indices, values)
}

fn main() {
    let n_side = 316usize;
    let steps = 10usize;
    let config = LinearSolveConfig {
        solver: LinearSolverType::GmresAmg,
        tolerance: 1e-8,
        max_iterations: 300,
        restart: 30,
        ..LinearSolveConfig::default()
    };
    let rhs: Vec<f64> = (0..n_side * n_side)
        .map(|i| 1.0 + (i % 13) as f64 * 0.05)
        .collect();
    println!("dofs={} steps={steps}", n_side * n_side);

    // CPU stateless.
    let start = Instant::now();
    let mut x0 = vec![0.0; n_side * n_side];
    for step in 0..steps {
        let matrix = shifted_poisson(n_side, 0.002 * step as f64);
        let result = solve_real_with_guess_and_assumption(
            &matrix,
            &rhs,
            &x0,
            &config,
            LinearSystemAssumption::PositiveDefinite,
        )
        .expect("cpu stateless");
        x0 = result.x;
    }
    println!("cpu stateless total: {:.3}s", start.elapsed().as_secs_f64());

    // CPU lagged.
    let start = Instant::now();
    let mut session = LaggedAmgSession::<f64>::new();
    let mut x0 = vec![0.0; n_side * n_side];
    for step in 0..steps {
        let matrix = shifted_poisson(n_side, 0.002 * step as f64);
        let outcome = session
            .solve(
                &matrix,
                &rhs,
                Some(&x0),
                &config,
                LinearSystemAssumption::PositiveDefinite,
            )
            .expect("cpu lagged");
        x0 = outcome.result.x;
    }
    println!(
        "cpu lagged total:    {:.3}s (builds={})",
        start.elapsed().as_secs_f64(),
        session.stats().builds
    );

    // CUDA resident session: one operator build at step 0, numeric
    // updates would refresh values; here the operator is fixed at
    // the step-0 matrix for every solve to isolate residency costs
    // (RHS varies so each solve is real work).
    let backend = CudaBackend::new(0).expect("cuda backend");
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 32)).expect("cuda pool");
    let matrix = shifted_poisson(n_side, 0.0);
    let setup_start = Instant::now();
    let mut cuda = CudaLinearSolveSession::try_new(
        &pool,
        &matrix,
        &config,
        LinearSystemAssumption::PositiveDefinite,
    )
    .expect("cuda session");
    let setup_s = setup_start.elapsed().as_secs_f64();
    println!("cuda residency: {:?}", cuda.residency_report());
    let solve_start = Instant::now();
    let mut total_iterations = 0usize;
    for step in 0..steps {
        let scaled_rhs: Vec<f64> = rhs.iter().map(|v| v * (1.0 + 0.05 * step as f64)).collect();
        let result = cuda
            .solve_host(&scaled_rhs, DeviceInitialGuess::PreviousSolution)
            .or_else(|_| cuda.solve_host(&scaled_rhs, DeviceInitialGuess::Zero))
            .expect("cuda solve_host");
        total_iterations += result.iterations;
        assert!(result.residual <= config.tolerance);
    }
    let solves_s = solve_start.elapsed().as_secs_f64();
    println!(
        "cuda resident: setup={setup_s:.3}s solves={solves_s:.3}s total={:.3}s iterations={total_iterations}",
        setup_s + solves_s
    );
}
