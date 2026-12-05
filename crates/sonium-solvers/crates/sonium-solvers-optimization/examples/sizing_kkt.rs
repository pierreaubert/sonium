//! Compare a cyclic minimum-area sizing problem with native/sizing_ipopt.c.
// Rust guideline compliant 2026-10-09
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_optimization::{Constraint, ConstraintKind, IpmConfig, ipm};
use std::time::Instant;

fn main() {
    const N: usize = 31;
    // Each adjacent pair must carry two units of load. An odd number of
    // sections makes the active Jacobian nonsingular at the uniform optimum.
    let constraint = Constraint {
        kind: ConstraintKind::Inequality,
        dim: N,
        fun: Box::new(|x: &[f64]| (0..N).map(|i| x[i] + x[(i + 1) % N] - 2.0).collect()),
        jac: Some(Box::new(|_| {
            DenseMatrix::from_fn(N, N, |i, j| f64::from(j == i || j == (i + 1) % N))
        })),
    };
    let start = Instant::now();
    let result = ipm(
        &|x: &[f64]| 0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        &|x: &[f64]| x.to_vec(),
        Some(&|_: &[f64], _: &[f64]| DenseMatrix::eye(N)),
        &[0.75; N],
        &[constraint],
        &IpmConfig::default(),
    )
    .unwrap();
    let elapsed = start.elapsed();
    let report = result.kkt.as_ref().unwrap();
    let dual = &report.multipliers.constraints;
    let mut kkt = 0.0_f64;
    for i in 0..N {
        let margin = result.x[i] + result.x[(i + 1) % N] - 2.0;
        kkt = kkt
            .max(-margin)
            .max(-dual[i])
            .max((dual[i] * margin).abs())
            .max((result.x[i] - dual[i] - dual[(i + N - 1) % N]).abs());
        assert!((result.x[i] - 1.0).abs() < 1e-7);
    }
    assert!(result.converged && kkt <= 1e-8);
    let ipm = report.ipm.as_ref().unwrap();
    println!("solver,n,accepted,rejected,objective_evals,kkt_inf,seconds");
    println!(
        "sonium,{N},{},{},{},{kkt:e},{}",
        result.iterations,
        ipm.line_search_backtracks,
        result.fun_evals,
        elapsed.as_secs_f64()
    );
}
