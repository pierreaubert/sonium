//! Checked-in fuzz corpus replay and deterministic adversarial fuzzing across
//! direct, eigen, iterative, preconditioner, sparse, nonlinear, and time-integration solvers.
//!
//! No adversarial input (singular, zero-dim, 1x1, NaN, Inf, extreme scale,
//! mismatched dimensions) may ever panic.

// Rust guideline compliant 2026-10-09

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::eigen::{nonsymmetric_eigenvalues, symmetric_eigen};
use sonium_solvers::sparse::FnOperator;
use sonium_solvers::{
    BiCgstabConfig, BlockJacobiPreconditioner, CgConfig, CsrMatrix, DiagonalPreconditioner,
    FgmresConfig, GmresConfig, IdrsConfig, IluPreconditioner, IlutPreconditioner, LinearOperator,
    MinresConfig,
    NewmarkConfig, NewmarkInitial, NewtonConfig, Preconditioner, QrFactorization, SolverError,
    SolverStatus, TrBdf2Config, cholesky_factorize, dense_svd, lu_factorize, lu_solve,
    newton_raphson, trbdf2_integrate, try_bicgstab, try_cg, try_fgmres, try_gmres, try_idrs,
    try_minres, try_newmark_integrate,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

fn fuzz_corpus_dir(target: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz")
        .join("corpus")
        .join(target)
}

fn read_corpus_seeds(target: &str) -> Vec<(String, Vec<u8>)> {
    let dir = fuzz_corpus_dir(target);
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("failed to read corpus dir {}: {err}", dir.display()))
        .map(|entry| {
            let path = entry.expect("dir entry").path();
            let name = path
                .file_name()
                .expect("file name")
                .to_string_lossy()
                .into_owned();
            let bytes = std::fs::read(&path).expect("read seed");
            (name, bytes)
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!entries.is_empty(), "empty corpus for target {target}");
    entries
}

fn run_checked_csr_harness(bytes: &[u8]) {
    let rows = usize::from(bytes.first().copied().unwrap_or_default() % 16);
    let cols = usize::from(bytes.get(1).copied().unwrap_or_default() % 16);
    let nnz = usize::from(bytes.get(2).copied().unwrap_or_default() % 32);

    let mut row_ptrs = Vec::with_capacity(rows.saturating_add(1));
    for index in 0..=rows {
        let value = usize::from(bytes.get(3 + index).copied().unwrap_or_default()) % (nnz + 1);
        row_ptrs.push(value);
    }
    let col_indices = (0..nnz)
        .map(|index| {
            usize::from(bytes.get(3 + rows + index).copied().unwrap_or_default())
                % (cols.saturating_add(3).max(1))
        })
        .collect();
    let values = (0..nnz)
        .map(|index| {
            let byte = bytes
                .get(3 + rows + nnz + index)
                .copied()
                .unwrap_or_default();
            if byte == u8::MAX {
                f64::NAN
            } else {
                f64::from(byte) / 17.0 - 7.0
            }
        })
        .collect();

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(matrix) =
            CsrMatrix::<f64>::try_from_raw_parts(rows, cols, row_ptrs, col_indices, values)
        {
            let _ = matrix.validate_structure();
            let _ = matrix.validate_canonical_structure();
            let x = vec![1.0; cols];
            let _ = matrix.try_matvec(&x);
            let _ = matrix.try_matvec(&[1.0; 17]); // mismatched dimension
        }
    }));
    assert!(outcome.is_ok(), "checked_csr harness panicked");
}

fn run_checked_preconditioners_harness(bytes: &[u8]) {
    let dimension = usize::from(bytes.first().copied().unwrap_or_default() % 8);
    if dimension == 0 {
        return;
    }
    let nnz = dimension.saturating_mul(dimension).min(32);
    let row_ptrs: Vec<_> = (0..=dimension)
        .map(|row| (row.saturating_mul(nnz) / dimension).min(nnz))
        .collect();
    let col_indices: Vec<_> = (0..nnz)
        .map(|index| {
            usize::from(bytes.get(index + 1).copied().unwrap_or_default())
                % dimension.saturating_add(2)
        })
        .collect();
    let values: Vec<_> = (0..nnz)
        .map(|index| {
            let byte = bytes.get(index + 1 + nnz).copied().unwrap_or_default();
            if byte == u8::MAX {
                f64::NAN
            } else {
                f64::from(byte) / 32.0 + 0.25
            }
        })
        .collect();

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let Ok(matrix) =
            CsrMatrix::try_from_raw_parts(dimension, dimension, row_ptrs, col_indices, values)
        else {
            return;
        };
        let rhs = vec![1.0; dimension];
        if let Ok(p) = DiagonalPreconditioner::try_from_csr(&matrix) {
            let _ = p.try_apply(&rhs);
        }
        if let Ok(p) = IluPreconditioner::try_from_csr(&matrix) {
            let _ = p.try_apply(&rhs);
        }
        if let Ok(p) = IlutPreconditioner::try_from_csr(&matrix) {
            let _ = p.try_apply(&rhs);
        }
    }));
    assert!(outcome.is_ok(), "checked_preconditioners harness panicked");
}

fn run_checked_fgmres_harness(bytes: &[u8]) {
    const TOLERANCE: f64 = 1.0e-8;
    let byte = |index: usize| bytes.get(index).copied().unwrap_or_default();
    let n = 1 + usize::from(byte(0)) % 8;
    let family = byte(1) % 4;
    let incompatible = family == 3;
    let mut diagonal = vec![1.0; n];
    let mut lower = vec![0.0; n - 1];
    let mut upper = vec![0.0; n - 1];
    let spread = if family == 2 { 1.0e-5 } else { 1.0 };
    for (i, value) in diagonal.iter_mut().enumerate() {
        *value += spread * f64::from(byte(2 + i)) / 255.0;
    }
    for i in 0..n - 1 {
        let off_diagonal = if family == 2 { 1.0e-6 } else { 0.05 };
        lower[i] = off_diagonal * f64::from(byte(2 + n + i)) / 255.0;
        upper[i] = if family == 1 {
            -0.025 - 0.025 * f64::from(byte(2 + 2 * n + i)) / 255.0
        } else {
            lower[i]
        };
    }
    if incompatible {
        diagonal[n - 1] = 0.0;
        if n > 1 {
            lower[n - 2] = 0.0;
            upper[n - 2] = 0.0;
        }
    }

    let operator = FnOperator::new(n, n, {
        let diagonal = diagonal.clone();
        let lower = lower.clone();
        let upper = upper.clone();
        move |x: &[f64]| {
            let mut y: Vec<_> = diagonal.iter().zip(x).map(|(d, x)| d * x).collect();
            for i in 0..n - 1 {
                y[i] += upper[i] * x[i + 1];
                y[i + 1] += lower[i] * x[i];
            }
            y
        }
    });

    let exact: Vec<_> = (0..n)
        .map(|i| 0.125 + f64::from(byte(2 + 3 * n + i)) / 255.0)
        .collect();
    let mut rhs = operator.apply(&exact);
    if incompatible {
        rhs[n - 1] = 1.0;
    }
    let config = FgmresConfig {
        max_iterations: 32,
        restart: n,
        tolerance: TOLERANCE,
        ..FgmresConfig::default()
    };
    match try_fgmres(&operator, &rhs, &config) {
        Ok(result) => {
            assert_eq!(result.x.len(), n);
            assert!(result.x.iter().all(|v| v.is_finite()));
            if incompatible {
                assert!(!result.converged);
                assert!(matches!(
                    result.status,
                    SolverStatus::Breakdown
                        | SolverStatus::Stagnated
                        | SolverStatus::Diverged
                        | SolverStatus::MaxIterationsReached
                ));
            } else {
                assert!(result.converged && result.status == SolverStatus::Converged);
            }
        }
        Err(SolverError::Breakdown { .. }) if incompatible => {}
        Err(err) => panic!("FGMRES family {family} unexpectedly rejected: {err}"),
    }
}

#[test]
fn replay_all_checked_in_fuzz_corpus_seeds() {
    for (name, bytes) in read_corpus_seeds("checked_csr") {
        let _ = name;
        run_checked_csr_harness(&bytes);
    }
    for (name, bytes) in read_corpus_seeds("checked_preconditioners") {
        let _ = name;
        run_checked_preconditioners_harness(&bytes);
    }
    for (name, bytes) in read_corpus_seeds("checked_fgmres") {
        let _ = name;
        run_checked_fgmres_harness(&bytes);
    }

    // Also run 200 deterministic mutated inputs per fuzz target.
    let mut rng = SmallRng::seed_from_u64(0x504E_1050_F022);
    for _ in 0..200 {
        let len = rng.random_range(0..=96);
        let bytes: Vec<u8> = (0..len).map(|_| rng.random()).collect();
        run_checked_csr_harness(&bytes);
        run_checked_preconditioners_harness(&bytes);
        run_checked_fgmres_harness(&bytes);
    }
}

#[test]
fn adversarial_direct_and_eigen_solvers_never_panic() {
    let adversarial_matrices: Vec<DenseMatrix<f64>> = vec![
        // 0x0 empty
        DenseMatrix::zeros(0, 0),
        // 1x1 zero, normal, tiny, huge, NaN, Inf
        DenseMatrix::from_row_major_vec(1, 1, vec![0.0]),
        DenseMatrix::from_row_major_vec(1, 1, vec![5.0]),
        DenseMatrix::from_row_major_vec(1, 1, vec![1.0e-308]),
        DenseMatrix::from_row_major_vec(1, 1, vec![1.0e154]),
        DenseMatrix::from_row_major_vec(1, 1, vec![f64::NAN]),
        DenseMatrix::from_row_major_vec(1, 1, vec![f64::INFINITY]),
        DenseMatrix::from_row_major_vec(1, 1, vec![f64::NEG_INFINITY]),
        // 3x3 singular, all-zero, identity, repeated eigenvalues, NaN, Inf
        DenseMatrix::zeros(3, 3),
        DenseMatrix::from_row_major_vec(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]),
        DenseMatrix::from_row_major_vec(3, 3, vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]),
        DenseMatrix::from_row_major_vec(3, 3, vec![1.0, f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        DenseMatrix::from_row_major_vec(
            3,
            3,
            vec![1.0, f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ),
        // Rectangular (underdetermined and overdetermined)
        DenseMatrix::zeros(2, 4),
        DenseMatrix::zeros(4, 2),
    ];

    for mat in &adversarial_matrices {
        let rows = mat.nrows();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let rhs_ok = vec![1.0; rows];
            let rhs_bad = vec![1.0; rows + 2];
            let rhs_nan = vec![f64::NAN; rows.max(1)];

            let _ = lu_factorize(mat);
            let _ = lu_solve(mat, &rhs_ok);
            let _ = lu_solve(mat, &rhs_bad);
            let _ = lu_solve(mat, &rhs_nan);

            let _ = cholesky_factorize(mat);

            if let Ok(qr) = QrFactorization::factorize(mat) {
                let _ = qr.solve_least_squares(&rhs_ok);
                let _ = qr.solve_least_squares(&rhs_bad);
                let _ = qr.solve_least_squares(&rhs_nan);
            }
            let _ = QrFactorization::factorize_pivoted(mat);

            let _ = dense_svd(mat);

            let _ = symmetric_eigen(mat, rows);
            let _ = nonsymmetric_eigenvalues(mat);
        }));
        assert!(
            outcome.is_ok(),
            "direct/eigen solver panicked on {}x{} adversarial matrix",
            mat.nrows(),
            mat.ncols()
        );
    }

    // Explicit regression check: 0x0 symmetric_eigen must succeed without panic
    let (evals, evecs) =
        symmetric_eigen(&DenseMatrix::zeros(0, 0), 0).expect("0x0 symmetric_eigen should succeed");
    assert!(evals.is_empty());
    assert_eq!(evecs.nrows(), 0);
    assert_eq!(evecs.ncols(), 0);
}

#[test]
fn adversarial_iterative_and_preconditioners_never_panic() {
    // Checked CSR construction must reject NaN / Inf values with Err instead of panicking.
    assert!(
        CsrMatrix::try_from_raw_parts(2, 2, vec![0, 1, 2], vec![0, 1], vec![f64::NAN, 1.0])
            .is_err()
    );
    assert!(
        CsrMatrix::try_from_raw_parts(2, 2, vec![0, 1, 2], vec![0, 1], vec![f64::INFINITY, 1.0])
            .is_err()
    );

    let matrices: Vec<CsrMatrix<f64>> = vec![
        CsrMatrix::new(0, 0),
        CsrMatrix::from_triplets(1, 1, vec![(0, 0, 0.0)]),
        CsrMatrix::from_triplets(1, 1, vec![(0, 0, 4.0)]),
        CsrMatrix::from_triplets(3, 3, vec![(0, 1, 1.0), (1, 2, 1.0)]), // zero diagonal
        CsrMatrix::from_triplets(2, 3, vec![(0, 0, 1.0), (1, 2, 2.0)]), // rectangular
    ];

    for mat in &matrices {
        let n = mat.num_rows;
        let rhs_cases = vec![
            vec![0.0; n],
            vec![1.0; n],
            vec![f64::NAN; n.max(1)],
            vec![f64::INFINITY; n.max(1)],
            vec![1.0; n + 2], // dimension mismatch
        ];

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(p) = DiagonalPreconditioner::try_from_csr(mat) {
                for rhs in &rhs_cases {
                    let _ = p.try_apply(rhs);
                }
            }
            if let Ok(p) = IluPreconditioner::try_from_csr(mat) {
                for rhs in &rhs_cases {
                    let _ = p.try_apply(rhs);
                }
            }
            if let Ok(p) = IlutPreconditioner::try_from_csr(mat) {
                for rhs in &rhs_cases {
                    let _ = p.try_apply(rhs);
                }
            }
            if let Ok(p) = BlockJacobiPreconditioner::try_from_csr(mat, 2, Default::default()) {
                for rhs in &rhs_cases {
                    let _ = p.try_apply(rhs);
                }
            }

            let cg_cfg = CgConfig {
                max_iterations: 20,
                tolerance: 1.0e-8,
                ..Default::default()
            };
            let gmres_cfg = GmresConfig {
                max_iterations: 20,
                restart: 4,
                tolerance: 1.0e-8,
                ..Default::default()
            };
            let fgmres_cfg = FgmresConfig {
                max_iterations: 20,
                restart: 4,
                tolerance: 1.0e-8,
                ..Default::default()
            };
            let bicg_cfg = BiCgstabConfig {
                max_iterations: 20,
                tolerance: 1.0e-8,
                ..Default::default()
            };
            let minres_cfg = MinresConfig {
                max_iterations: 20,
                tolerance: 1.0e-8,
                ..Default::default()
            };
            let idrs_cfg = IdrsConfig {
                s: 2,
                max_iterations: 20,
                tolerance: 1.0e-8,
                ..Default::default()
            };

            for rhs in &rhs_cases {
                let _ = try_cg(mat, rhs, &cg_cfg);
                let _ = try_gmres(mat, rhs, &gmres_cfg);
                let _ = try_fgmres(mat, rhs, &fgmres_cfg);
                let _ = try_bicgstab(mat, rhs, &bicg_cfg);
                let _ = try_minres(mat, rhs, &minres_cfg);
                let _ = try_idrs(mat, rhs, &idrs_cfg);
            }
        }));
        assert!(
            outcome.is_ok(),
            "iterative/preconditioner panicked on {}x{} adversarial matrix",
            mat.num_rows,
            mat.num_cols
        );
    }
}

#[test]
fn adversarial_nonlinear_and_time_integration_never_panic() {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // Empty initial guess -> Err
        assert!(
            newton_raphson(
                &[] as &[f64],
                |x| x.to_vec(),
                |_x, r| Ok(r.to_vec()),
                &NewtonConfig::default(),
            )
            .is_err()
        );

        // NaN initial guess -> Err
        assert!(
            newton_raphson(
                &[f64::NAN],
                |x| x.to_vec(),
                |_x, r| Ok(r.to_vec()),
                &NewtonConfig::default(),
            )
            .is_err()
        );

        // Callback panic is caught and returned as Err
        assert!(
            newton_raphson(
                &[1.0_f64],
                |_x| panic!("intentional residual panic"),
                |_x, r| Ok(r.to_vec()),
                &NewtonConfig::default(),
            )
            .is_err()
        );

        // Invalid time intervals and empty/NaN state for TR-BDF2
        let tr_cfg = TrBdf2Config::default();
        assert!(
            trbdf2_integrate(
                |_t, y| y.to_vec(),
                |_t, _y| vec![vec![1.0]],
                None,
                &[],
                0.0,
                1.0,
                &tr_cfg
            )
            .is_err()
        );
        assert!(
            trbdf2_integrate(
                |_t, y| y.to_vec(),
                |_t, _y| vec![vec![1.0]],
                None,
                &[f64::NAN],
                0.0,
                1.0,
                &tr_cfg
            )
            .is_err()
        );
        assert!(
            trbdf2_integrate(
                |_t, y| y.to_vec(),
                |_t, _y| vec![vec![1.0]],
                None,
                &[1.0],
                1.0,
                0.0,
                &tr_cfg
            )
            .is_err()
        );

        // Invalid dt and NaN initial state for checked Newmark
        let k = FnOperator::new(1, 1, |x: &[f64]| vec![x[0]]);
        let bad_init = NewmarkInitial {
            displacement: vec![f64::NAN],
            velocity: vec![0.0],
            acceleration: vec![0.0],
        };
        let bad_cfg = NewmarkConfig {
            dt: -0.1,
            num_steps: 5,
            beta: 0.25,
            gamma: 0.5,
            store_history: false,
        };
        assert!(
            try_newmark_integrate::<f64, FnOperator<f64>, _, _, _>(
                None,
                &k,
                |_| vec![0.0],
                &bad_init,
                |r| r.to_vec(),
                &bad_cfg,
            )
            .is_err()
        );
    }));
    assert!(
        outcome.is_ok(),
        "nonlinear/time-integration adversarial test panicked"
    );
}
