//! Profile 99,856-unknown 2D Poisson GMRES(30) with ILU(0) and ILUT.
//!
//! Run with:
//! `RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 cargo run --release -p sonium-solvers-iterative --features krylov-profiling --example ilu_99k_profile`
//!
//! Breaks out preconditioner setup, operator SpMV, preconditioner triangular
//! apply, Arnoldi orthogonalization, and residual/vector overhead at matched
//! true-residual stopping (`1e-6`), reporting measured factor NNZ for each arm.

// Rust guideline compliant 2026-10-09

use sonium_solvers_core::traits::{LinearOperator, Preconditioner};
use sonium_solvers_iterative::{GmresConfig, try_gmres_preconditioned};
use sonium_solvers_preconditioners::{IluPreconditioner, IlutConfig, IlutPreconditioner};
use sonium_solvers_sparse::CsrMatrix;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

const SIDE: usize = 316; // 316 * 316 = 99,856 unknowns, 498,016 nonzeros
const TOLERANCE: f64 = 1.0e-6;

fn poisson_2d(side: usize) -> CsrMatrix<f64> {
    let n = side * side;
    let mut triplets = Vec::with_capacity(5 * n);
    for y in 0..side {
        for x in 0..side {
            let row = y * side + x;
            triplets.push((row, row, 4.0));
            if x > 0 {
                triplets.push((row, row - 1, -1.0));
            }
            if x + 1 < side {
                triplets.push((row, row + 1, -1.0));
            }
            if y > 0 {
                triplets.push((row, row - side, -1.0));
            }
            if y + 1 < side {
                triplets.push((row, row + side, -1.0));
            }
        }
    }
    CsrMatrix::from_triplets(n, n, triplets)
}

struct TimedOp<'a> {
    matrix: &'a CsrMatrix<f64>,
    calls: AtomicUsize,
    ns: AtomicU64,
}

impl LinearOperator<f64> for TimedOp<'_> {
    fn num_rows(&self) -> usize {
        self.matrix.num_rows
    }
    fn num_cols(&self) -> usize {
        self.matrix.num_cols
    }
    fn apply_into(&self, x: &[f64], y: &mut [f64]) {
        let t0 = Instant::now();
        self.matrix.apply_into(x, y);
        self.calls.fetch_add(1, Relaxed);
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
    fn apply_transpose_into(&self, x: &[f64], y: &mut [f64]) {
        self.matrix.apply_transpose_into(x, y);
    }
}

struct TimedPrecond<'a, P: Preconditioner<f64>> {
    inner: &'a P,
    calls: AtomicUsize,
    ns: AtomicU64,
}

impl<P: Preconditioner<f64>> Preconditioner<f64> for TimedPrecond<'_, P> {
    fn apply_into(&self, x: &[f64], y: &mut [f64]) {
        let t0 = Instant::now();
        self.inner.apply_into(x, y);
        self.calls.fetch_add(1, Relaxed);
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn true_rel_residual(matrix: &CsrMatrix<f64>, x: &[f64], b: &[f64]) -> f64 {
    let ax = matrix.matvec(x);
    let num = ax
        .iter()
        .zip(b)
        .map(|(a, bi)| (bi - a).powi(2))
        .sum::<f64>()
        .sqrt();
    let den = b.iter().map(|bi| bi * bi).sum::<f64>().sqrt();
    num / den
}

fn run_arm<P: Preconditioner<f64>>(
    arm: &str,
    matrix: &CsrMatrix<f64>,
    rhs: &[f64],
    precond: &P,
    setup_ms: f64,
    factor_nnz: usize,
) {
    let op = TimedOp {
        matrix,
        calls: AtomicUsize::new(0),
        ns: AtomicU64::new(0),
    };
    let tp = TimedPrecond {
        inner: precond,
        calls: AtomicUsize::new(0),
        ns: AtomicU64::new(0),
    };
    let config = GmresConfig {
        restart: 30,
        max_iterations: 2_500,
        tolerance: TOLERANCE,
        ..GmresConfig::default()
    };
    let start = Instant::now();
    #[cfg(feature = "krylov-profiling")]
    let (sol, prof) = sonium_solvers_iterative::profile_krylov(|| {
        try_gmres_preconditioned(&op, &tp, rhs, &config).expect("GMRES solve")
    });
    #[cfg(not(feature = "krylov-profiling"))]
    let sol = try_gmres_preconditioned(&op, &tp, rhs, &config).expect("GMRES solve");
    let solve_ms = start.elapsed().as_secs_f64() * 1e3;

    let matvec_ms = Duration::from_nanos(op.ns.load(Relaxed)).as_secs_f64() * 1e3;
    let precond_ms = Duration::from_nanos(tp.ns.load(Relaxed)).as_secs_f64() * 1e3;
    #[cfg(feature = "krylov-profiling")]
    let ortho_ms = prof.orthogonalization.as_secs_f64() * 1e3;
    #[cfg(not(feature = "krylov-profiling"))]
    let ortho_ms = f64::NAN;
    let other_ms = if ortho_ms.is_finite() {
        (solve_ms - matvec_ms - precond_ms - ortho_ms).max(0.0)
    } else {
        (solve_ms - matvec_ms - precond_ms).max(0.0)
    };
    let residual = true_rel_residual(matrix, &sol.x, rhs);
    assert!(
        sol.converged && residual <= TOLERANCE,
        "{arm} missed tolerance: converged={} residual={residual:e}",
        sol.converged
    );
    println!(
        "sonium,{arm},{},{},{factor_nnz},{},{},{setup_ms:.3},{solve_ms:.3},{:.3},{matvec_ms:.3},{precond_ms:.3},{ortho_ms:.3},{other_ms:.3},{residual:.3e}",
        matrix.num_rows,
        matrix.nnz(),
        sol.iterations,
        op.calls.load(Relaxed),
        setup_ms + solve_ms,
    );
}

fn main() {
    let matrix = poisson_2d(SIDE);
    assert_eq!(matrix.num_rows, 99_856);
    assert_eq!(matrix.nnz(), 498_016);
    let rhs = vec![1.0_f64; matrix.num_rows];

    println!(
        "engine,arm,n,matrix_nnz,factor_nnz,iterations,matvecs,setup_ms,solve_ms,total_ms,matvec_ms,precond_ms,ortho_ms,other_ms,true_residual"
    );

    let t0 = Instant::now();
    let ilu0 = IluPreconditioner::try_from_csr(&matrix).expect("ILU(0)");
    let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    run_arm("ilu0", &matrix, &rhs, &ilu0, setup_ms, matrix.nnz());

    for (drop, fill) in [(1e-4, 10usize), (1e-4, 20), (1e-4, 40)] {
        let cfg = IlutConfig::new(drop, fill, 1e-12);
        let t0 = Instant::now();
        let ilut = IlutPreconditioner::try_from_csr_with_config(&matrix, &cfg).expect("ILUT");
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
        let nnz = ilut.diagnostics().total_nonzeros;
        run_arm(
            &format!("ilut_d1e-4_f{fill}"),
            &matrix,
            &rhs,
            &ilut,
            setup_ms,
            nnz,
        );
    }
}
