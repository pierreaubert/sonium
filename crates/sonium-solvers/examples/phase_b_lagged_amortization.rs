//! Phase B3 probe: AMG setup amortization over a matrix sequence.
//!
//! Solves a shifted-Poisson sequence (`(K + sI) x = b`, `s` drifting)
//! twice — stateless facade (fresh AMG build per solve) vs
//! [`LaggedAmgSession`] (one build, policy-guarded reuse) — and
//! reports wall times, build counts, and the setup share implied by
//! the build fraction.
//!
//! Run optimised:
//! `cargo run --release -p sonium-solvers --example phase_b_lagged_amortization`

use std::time::Instant;

use sonium_solvers::CsrMatrix;
use sonium_solvers::solve::{
    LaggedAmgSession, LinearSolveConfig, LinearSolverType, LinearSystemAssumption,
    PreconditionerAction, solve_real_with_guess_and_assumption,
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
    let n_side: usize = std::env::var("LAGGED_N_SIDE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(316); // ~100k DOFs: the regime where stored records put AMG setup at 60-80% of a solve
    let steps: usize = std::env::var("LAGGED_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10);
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

    // Stateless: fresh AMG build per solve.
    let start = Instant::now();
    let mut x0 = vec![0.0; n_side * n_side];
    let mut stateless_iterations = 0usize;
    for step in 0..steps {
        let matrix = shifted_poisson(n_side, 0.002 * step as f64);
        let result = solve_real_with_guess_and_assumption(
            &matrix,
            &rhs,
            &x0,
            &config,
            LinearSystemAssumption::PositiveDefinite,
        )
        .expect("stateless solve");
        stateless_iterations += result.iterations;
        x0 = result.x;
    }
    let stateless_s = start.elapsed().as_secs_f64();

    // Lagged session: policy-guarded reuse.
    let start = Instant::now();
    let mut session = LaggedAmgSession::<f64>::new();
    let mut x0 = vec![0.0; n_side * n_side];
    let mut lagged_iterations = 0usize;
    let mut actions = Vec::new();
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
            .expect("lagged solve");
        lagged_iterations += outcome.result.iterations;
        println!(
            "  step {step}: {:?} iterations={}",
            outcome.preconditioner_action, outcome.result.iterations
        );
        actions.push(outcome.preconditioner_action);
        x0 = outcome.result.x;
    }
    let lagged_s = start.elapsed().as_secs_f64();
    let stats = session.stats();
    let reused = actions
        .iter()
        .filter(|a| **a == PreconditionerAction::Reused)
        .count();

    println!("dofs={} steps={steps}", n_side * n_side);
    println!("stateless: {stateless_s:.3}s  iterations={stateless_iterations}  builds={steps}");
    println!(
        "lagged:    {lagged_s:.3}s  iterations={lagged_iterations}  builds={} reused_solves={reused}",
        stats.builds
    );
    println!(
        "build fraction: {:.3} (acceptance: setup share < 0.15 of solves once amortized)",
        session.build_fraction()
    );
    println!("wall ratio lagged/stateless: {:.3}", lagged_s / stateless_s);
}
