//! Regression: GMRES + AMG must converge on Poisson-2D.
//!
//! `perf/ITERATIVE_PERF.json` recorded non-flexible GMRES with
//! the energy-minimizing SA-AMG preconditioner stagnating
//! (509-510 iterations, `converged: false`) on Poisson-2D at
//! n = 10k and n ~= 100k, while FGMRES and CG with the same
//! preconditioner converged in under 20 iterations.
//!
//! Root cause (fixed in `gmres_core`): the left-preconditioned
//! residual estimate crossed the tolerance after ~9 iterations
//! while the true residual was still ~100x larger. The solver
//! committed that iterate, rejected it on the true-residual
//! check, and *restarted*, discarding the Krylov basis every
//! cycle. It now verifies a candidate iterate and continues the
//! Arnoldi cycle on rejection.

use sonium_solvers::Preconditioner;
use sonium_solvers::{
    AmgConfig, AmgPreconditioner, CsrMatrix, FgmresConfig, GmresConfig, fgmres_preconditioned,
    gmres_preconditioned,
};

fn poisson_2d(n: usize) -> CsrMatrix<f64> {
    let nn = n * n;
    let mut triplets = Vec::with_capacity(5 * nn);
    for i in 0..n {
        for j in 0..n {
            let row = i * n + j;
            triplets.push((row, row, 4.0));
            if i > 0 {
                triplets.push((row, (i - 1) * n + j, -1.0));
            }
            if i + 1 < n {
                triplets.push((row, (i + 1) * n + j, -1.0));
            }
            if j > 0 {
                triplets.push((row, i * n + j - 1, -1.0));
            }
            if j + 1 < n {
                triplets.push((row, i * n + j + 1, -1.0));
            }
        }
    }
    CsrMatrix::from_triplets(nn, nn, triplets)
}

#[test]
fn gmres_with_amg_converges_on_poisson() {
    let matrix = poisson_2d(50); // n = 2500
    let nn = matrix.num_rows;
    let rhs = vec![1.0; nn];
    let amg = AmgPreconditioner::from_csr(&matrix, AmgConfig::for_energy_minimizing());

    // The preconditioner itself is a fixed linear operator, so
    // non-flexible GMRES is mathematically entitled to use it.
    let probe: Vec<f64> = (0..nn).map(|i| ((i * 31 + 7) % 17) as f64 - 8.0).collect();
    assert_eq!(amg.apply(&probe), amg.apply(&probe));

    let gmres_cfg = GmresConfig {
        max_iterations: 500,
        restart: 30,
        tolerance: 1e-6,
        convergence_check_interval: 1,
        ..Default::default()
    };
    let gmres_result = gmres_preconditioned(&matrix, &amg, &rhs, &gmres_cfg);
    assert!(
        gmres_result.converged,
        "GMRES+AMG must converge (iterations={}, residual={:e}, status={:?})",
        gmres_result.iterations, gmres_result.residual, gmres_result.status
    );
    assert!(
        gmres_result.iterations <= 30,
        "GMRES+AMG must converge within one restart cycle, took {}",
        gmres_result.iterations
    );
    assert_eq!(gmres_result.restarts, 0);

    let fgmres_cfg = FgmresConfig {
        max_iterations: 500,
        restart: 30,
        tolerance: 1e-6,
        ..Default::default()
    };
    let fgmres_result = fgmres_preconditioned(&matrix, &amg, &rhs, None, &fgmres_cfg);
    assert!(fgmres_result.converged);
    assert!(
        gmres_result.iterations <= fgmres_result.iterations + 5,
        "GMRES ({}) should track FGMRES ({}) with a linear preconditioner",
        gmres_result.iterations,
        fgmres_result.iterations
    );
}
