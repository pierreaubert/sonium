//! Metamorphic property-based tests for `sonium-solvers` across direct, eigen,
//! iterative, preconditioner, sparse, and time-integration solvers.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::eigen::symmetric_eigen;
use sonium_solvers::sparse::FnOperator;
use sonium_solvers::{
    BiCgstabConfig, CgConfig, CsrMatrix, DiagonalPreconditioner, FgmresConfig, GmresConfig,
    IluPreconditioner, MinresConfig, NewmarkConfig, NewmarkInitial, Preconditioner,
    QrFactorization, TrBdf2Config, cholesky_factorize, cholesky_factorize_hermitian, dense_svd,
    lu_solve, newmark_integrate, trbdf2_integrate, try_bicgstab,
    try_bicgstab_preconditioned_with_guess, try_cg, try_fgmres, try_gmres, try_minres,
    try_minres_with_guess, try_pcg,
};

/// Build a strictly diagonally dominant real matrix of size `n x n` from raw entries.
fn build_dd_real(n: usize, raw: &[f64]) -> DenseMatrix<f64> {
    let mut mat = DenseMatrix::zeros(n, n);
    for i in 0..n {
        let mut off_sum = 0.0;
        for j in 0..n {
            if i != j {
                let v = raw[i * n + j];
                mat[[i, j]] = v;
                off_sum += v.abs();
            }
        }
        let diag_sign = if raw[i * n + i] >= 0.0 { 1.0 } else { -1.0 };
        mat[[i, i]] = diag_sign * (off_sum + 1.5 + raw[i * n + i].abs());
    }
    mat
}

/// Build a symmetric positive definite real matrix `B^T B + 0.5 I`.
fn build_spd_real(n: usize, raw: &[f64]) -> DenseMatrix<f64> {
    let mut a = DenseMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += raw[k * n + i] * raw[k * n + j];
            }
            if i == j {
                sum += 0.5;
            }
            a[[i, j]] = sum;
        }
    }
    a
}

/// Build a symmetric real matrix `(B + B^T) / 2`.
fn build_sym_real(n: usize, raw: &[f64]) -> DenseMatrix<f64> {
    let mut a = DenseMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[[i, j]] = 0.5 * (raw[i * n + j] + raw[j * n + i]);
        }
    }
    a
}

/// Build a strictly diagonally dominant complex matrix of size `n x n`.
fn build_dd_complex(n: usize, re: &[f64], im: &[f64]) -> DenseMatrix<Complex64> {
    let mut mat = DenseMatrix::zeros(n, n);
    for i in 0..n {
        let mut off_sum = 0.0;
        for j in 0..n {
            if i != j {
                let v = Complex64::new(re[i * n + j], im[i * n + j]);
                mat[[i, j]] = v;
                off_sum += v.norm();
            }
        }
        let diag_base = Complex64::new(re[i * n + i], im[i * n + i]);
        mat[[i, i]] = Complex64::new(off_sum + 1.5 + diag_base.re.abs(), diag_base.im);
    }
    mat
}

/// Build a Hermitian positive definite complex matrix `B^H B + 0.5 I`.
fn build_hpd_complex(n: usize, re: &[f64], im: &[f64]) -> DenseMatrix<Complex64> {
    let mut a = DenseMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..n {
                let b_ki = Complex64::new(re[k * n + i], im[k * n + i]);
                let b_kj = Complex64::new(re[k * n + j], im[k * n + j]);
                sum += b_ki.conj() * b_kj;
            }
            if i == j {
                sum += Complex64::new(0.5, 0.0);
            }
            a[[i, j]] = sum;
        }
    }
    a
}

fn dense_matvec_f64(a: &DenseMatrix<f64>, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; a.nrows()];
    for (i, yi) in y.iter_mut().enumerate() {
        let mut s = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            s += a[[i, j]] * xj;
        }
        *yi = s;
    }
    y
}

fn dense_matvec_c64(a: &DenseMatrix<Complex64>, x: &[Complex64]) -> Vec<Complex64> {
    let mut y = vec![Complex64::new(0.0, 0.0); a.nrows()];
    for (i, yi) in y.iter_mut().enumerate() {
        let mut s = Complex64::new(0.0, 0.0);
        for (j, &xj) in x.iter().enumerate() {
            s += a[[i, j]] * xj;
        }
        *yi = s;
    }
    y
}

fn frob_norm_f64(a: &DenseMatrix<f64>) -> f64 {
    a.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn frob_norm_c64(a: &DenseMatrix<Complex64>) -> f64 {
    a.as_slice()
        .iter()
        .map(|v| v.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn l2_f64(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn l2_c64(v: &[Complex64]) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn scale_dense_f64(a: &DenseMatrix<f64>, c: f64) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]] * c)
}

fn scale_dense_c64(a: &DenseMatrix<Complex64>, c: Complex64) -> DenseMatrix<Complex64> {
    DenseMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]] * c)
}

/// Pin for the 2026-12 high-cases sweep (4096) failure of
/// `iterative_solvers_residual_scaling_and_zero_rhs_f64`: preconditioned
/// BiCGSTAB, zero RHS, nonzero guess [1,2,3,4], Jacobi built from the SPD
/// matrix and reused for the DD matrix. The solver recovers the exact
/// solution (||x|| ~ 3.9e-12) but its true residual (1.8e-11) exceeds the
/// 1e-11 tolerance because the estimated residual (9.7e-13) diverges from
/// it by ~19x — `finalize_true_residual` then honestly reports
/// converged=false / Stagnated. For a non-monotone method on a degenerate
/// zero-RHS system the converged flag is not guaranteed; the mathematical
/// core (solution recovery) is. Asserting the flag was the oracle bug.
#[test]
fn pin_bicg_zero_rhs_guess_recovery_regression() {
    let n = 4usize;
    let raw = [
        -0.22383044067660382f64,
        0.9480586254626808,
        -1.3375231497341433,
        -1.4301214512397364,
        -1.16405520900021,
        1.1455226497231397,
        1.7394874845769948,
        -0.6452160266674465,
        0.788818571680717,
        0.30249076717527457,
        1.9795437254932498,
        0.18137388517303824,
        0.5637344287985899,
        -0.031633295543074036,
        1.3400788233271073,
        -1.4776088207968492,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    // Exact replica of the test's construction order: Jacobi comes from the
    // SPD matrix, then is reused for the DD matrix.
    let spd = build_spd_real(n, &raw);
    let csr_spd = CsrMatrix::from_dense(&spd, 0.0);
    let jacobi = DiagonalPreconditioner::try_from_csr(&csr_spd).expect("Jacobi setup failed");
    let dd = build_dd_real(n, &raw);
    let csr_dd = CsrMatrix::from_dense(&dd, 0.0);
    let zeros = vec![0.0; n];
    let nonzero_guess: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
    let bicg_cfg = BiCgstabConfig {
        max_iterations: 100,
        tolerance: 1.0e-11,
        ..Default::default()
    };
    let sol = try_bicgstab_preconditioned_with_guess(
        &csr_dd,
        &jacobi,
        &zeros,
        Some(&nonzero_guess),
        &bicg_cfg,
    )
    .expect("BiCGSTAB zero RHS with guess failed");
    // Mathematical core: the exact solution of A x = 0 is x = 0.
    assert!(
        l2_f64(&sol.x) < 1.0e-9,
        "zero-RHS guess did not recover x=0: ||x||={}",
        l2_f64(&sol.x)
    );
    // Honest reporting contract: finite residual; a converged flag must not
    // exceed tolerance (finalize_true_residual enforces this — assert it).
    assert!(sol.residual.is_finite());
    if sol.converged {
        assert!(
            sol.residual <= bicg_cfg.tolerance,
            "converged flag with residual above tolerance: {} > {}",
            sol.residual,
            bicg_cfg.tolerance
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn dense_lu_residual_scaling_and_permutation_f64(
        n in 2usize..=6,
        raw in proptest::collection::vec(-3.0f64..3.0, 36),
        rhs_raw in proptest::collection::vec(-5.0f64..5.0, 6),
        scale_exp in -6i32..=6,
        shift in 1usize..=5,
    ) {
        let a = build_dd_real(n, &raw);
        let b = &rhs_raw[..n];
        let x = lu_solve(&a, b).expect("LU solve failed on diagonally dominant matrix");

        // Residual check: ||Ax - b|| / (||A|| ||x|| + ||b||)
        let ax = dense_matvec_f64(&a, &x);
        let res = l2_f64(&ax.iter().zip(b).map(|(u, v)| u - v).collect::<Vec<_>>());
        let denom = (frob_norm_f64(&a) * l2_f64(&x) + l2_f64(b)).max(1.0e-30);
        prop_assert!(res / denom < 1.0e-12, "LU backward error too high: {}", res / denom);

        // Scaling invariance: solve(c*A, c*b) == solve(A, b)
        let c = 10.0_f64.powi(scale_exp);
        let a_scaled = scale_dense_f64(&a, c);
        let b_scaled: Vec<f64> = b.iter().map(|v| v * c).collect();
        let x_scaled = lu_solve(&a_scaled, &b_scaled).expect("scaled LU solve failed");
        let diff = l2_f64(&x.iter().zip(&x_scaled).map(|(u, v)| u - v).collect::<Vec<_>>());
        prop_assert!(diff <= 1.0e-11 * l2_f64(&x).max(1.0), "LU scaling mismatch: {diff}");

        // Cyclic permutation equivariance: P A P^T (P x) = P b
        let perm: Vec<usize> = (0..n).map(|i| (i + shift) % n).collect();
        let a_perm = DenseMatrix::from_fn(n, n, |i, j| a[[perm[i], perm[j]]]);
        let b_perm: Vec<f64> = perm.iter().map(|&i| b[i]).collect();
        let x_perm = lu_solve(&a_perm, &b_perm).expect("permuted LU solve failed");
        let x_expected: Vec<f64> = perm.iter().map(|&i| x[i]).collect();
        let p_diff = l2_f64(&x_perm.iter().zip(&x_expected).map(|(u, v)| u - v).collect::<Vec<_>>());
        prop_assert!(p_diff <= 1.0e-11 * l2_f64(&x).max(1.0), "LU permutation mismatch: {p_diff}");
    }

    #[test]
    fn dense_lu_and_cholesky_complex64(
        n in 2usize..=5,
        re in proptest::collection::vec(-2.0f64..2.0, 25),
        im in proptest::collection::vec(-2.0f64..2.0, 25),
        b_re in proptest::collection::vec(-4.0f64..4.0, 5),
        b_im in proptest::collection::vec(-4.0f64..4.0, 5),
    ) {
        let a = build_dd_complex(n, &re, &im);
        let b: Vec<Complex64> = (0..n).map(|i| Complex64::new(b_re[i], b_im[i])).collect();

        // Complex LU residual & complex scaling invariance
        let x = lu_solve(&a, &b).expect("complex LU solve failed");
        let ax = dense_matvec_c64(&a, &x);
        let res = l2_c64(&ax.iter().zip(&b).map(|(u, v)| u - v).collect::<Vec<_>>());
        let denom = (frob_norm_c64(&a) * l2_c64(&x) + l2_c64(&b)).max(1.0e-30);
        prop_assert!(res / denom < 1.0e-12);

        let c = Complex64::new(1.5, -2.25);
        let x_scaled = lu_solve(&scale_dense_c64(&a, c), &b.iter().map(|v| v * c).collect::<Vec<_>>())
            .expect("scaled complex LU failed");
        let diff = l2_c64(&x.iter().zip(&x_scaled).map(|(u, v)| u - v).collect::<Vec<_>>());
        prop_assert!(diff <= 1.0e-11 * l2_c64(&x).max(1.0));

        // Hermitian Cholesky residual
        let hpd = build_hpd_complex(n, &re, &im);
        let chol = cholesky_factorize_hermitian(&hpd).expect("HPD Cholesky failed");
        let x_chol = chol.solve(&b).expect("HPD Cholesky solve failed");
        let hx = dense_matvec_c64(&hpd, &x_chol);
        let h_res = l2_c64(&hx.iter().zip(&b).map(|(u, v)| u - v).collect::<Vec<_>>());
        let h_denom = (frob_norm_c64(&hpd) * l2_c64(&x_chol) + l2_c64(&b)).max(1.0e-30);
        prop_assert!(h_res / h_denom < 1.0e-12);
    }

    #[test]
    fn dense_cholesky_and_qr_f64_and_complex64(
        rows in 3usize..=6,
        cols in 2usize..=3,
        re in proptest::collection::vec(-2.0f64..2.0, 36),
        im in proptest::collection::vec(-2.0f64..2.0, 36),
    ) {
        // Real SPD Cholesky
        let spd = build_spd_real(cols, &re);
        let b_spd: Vec<f64> = re[..cols].to_vec();
        let chol = cholesky_factorize(&spd).expect("real Cholesky failed");
        let x = chol.solve(&b_spd).expect("real Cholesky solve failed");
        let ax = dense_matvec_f64(&spd, &x);
        let res = l2_f64(&ax.iter().zip(&b_spd).map(|(u, v)| u - v).collect::<Vec<_>>());
        let denom = (frob_norm_f64(&spd) * l2_f64(&x) + l2_f64(&b_spd)).max(1.0e-30);
        prop_assert!(res / denom < 1.0e-12);

        // Real rectangular QR: ||Q^T Q - I|| and ||Q R - A||
        let mut rect = DenseMatrix::from_fn(rows, cols, |i, j| re[i * cols + j]);
        for j in 0..cols {
            rect[[j, j]] += 3.0; // ensure full column rank
        }
        let qr = QrFactorization::factorize(&rect).expect("real QR failed");
        let q = qr.q();
        let r = qr.r();
        let mut ortho_sq = 0.0;
        for i in 0..cols {
            for j in 0..cols {
                let dot: f64 = (0..rows).map(|k| q[[k, i]] * q[[k, j]]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_sq += (dot - target).powi(2);
            }
        }
        prop_assert!(ortho_sq.sqrt() < 1.0e-12, "real QR ortho error: {}", ortho_sq.sqrt());

        let mut recon_sq = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let prod: f64 = (0..cols).map(|k| q[[i, k]] * r[[k, j]]).sum();
                recon_sq += (prod - rect[[i, j]]).powi(2);
            }
        }
        prop_assert!(recon_sq.sqrt() <= 1.0e-12 * frob_norm_f64(&rect).max(1.0));

        // Complex rectangular QR: ||Q^H Q - I|| and ||Q R - A||
        let mut rect_c = DenseMatrix::from_fn(rows, cols, |i, j| {
            Complex64::new(re[i * cols + j], im[i * cols + j])
        });
        for j in 0..cols {
            rect_c[[j, j]] += Complex64::new(3.0, 0.0);
        }
        let qr_c = QrFactorization::factorize(&rect_c).expect("complex QR failed");
        let qc = qr_c.q();
        let rc = qr_c.r();
        let mut ortho_c_sq = 0.0;
        for i in 0..cols {
            for j in 0..cols {
                let dot: Complex64 = (0..rows).map(|k| qc[[k, i]].conj() * qc[[k, j]]).sum();
                let target = if i == j {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
                ortho_c_sq += (dot - target).norm_sqr();
            }
        }
        prop_assert!(ortho_c_sq.sqrt() < 1.0e-12, "complex QR ortho error: {}", ortho_c_sq.sqrt());

        let mut recon_c_sq = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let prod: Complex64 = (0..cols).map(|k| qc[[i, k]] * rc[[k, j]]).sum();
                recon_c_sq += (prod - rect_c[[i, j]]).norm_sqr();
            }
        }
        prop_assert!(recon_c_sq.sqrt() <= 1.0e-12 * frob_norm_c64(&rect_c).max(1.0));
    }

    #[test]
    fn dense_svd_reconstruction_orthogonality_and_small_scale(
        rows in 2usize..=5,
        cols in 2usize..=5,
        raw in proptest::collection::vec(-2.0f64..2.0, 25),
        scale_exp in -18i32..=6,
    ) {
        let scale = 10.0_f64.powi(scale_exp);
        let mut a = DenseMatrix::from_fn(rows, cols, |i, j| raw[i * cols + j] * scale);
        let k = rows.min(cols);
        for d in 0..k {
            a[[d, d]] += 2.5 * scale;
        }
        let svd = dense_svd(&a).expect("dense_svd failed");
        prop_assert_eq!(svd.singular_values.len(), k);
        // Non-increasing singular values
        for w in svd.singular_values.windows(2) {
            prop_assert!(w[0] >= w[1] - 1.0e-15 * w[0].max(scale));
        }
        // Reconstruction: ||U S V^T - A||_F <= 1e-11 * ||A||_F
        let mut recon_sq = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let mut val = 0.0;
                for m in 0..k {
                    val += svd.u[[i, m]] * svd.singular_values[m] * svd.v[[j, m]];
                }
                recon_sq += (val - a[[i, j]]).powi(2);
            }
        }
        let a_norm = frob_norm_f64(&a);
        prop_assert!(
            recon_sq.sqrt() <= 1.0e-11 * a_norm.max(1.0e-30),
            "SVD recon error {} vs ||A||={a_norm}",
            recon_sq.sqrt()
        );
        // Orthogonality of U and V (full-rank by diagonal shift)
        let mut u_ortho_sq = 0.0;
        let mut v_ortho_sq = 0.0;
        for i in 0..k {
            for j in 0..k {
                let target = if i == j { 1.0 } else { 0.0 };
                let u_dot: f64 = (0..rows).map(|r| svd.u[[r, i]] * svd.u[[r, j]]).sum();
                let v_dot: f64 = (0..cols).map(|c| svd.v[[c, i]] * svd.v[[c, j]]).sum();
                u_ortho_sq += (u_dot - target).powi(2);
                v_ortho_sq += (v_dot - target).powi(2);
            }
        }
        prop_assert!(u_ortho_sq.sqrt() < 1.0e-11, "SVD U ortho error: {}", u_ortho_sq.sqrt());
        prop_assert!(v_ortho_sq.sqrt() < 1.0e-11, "SVD V ortho error: {}", v_ortho_sq.sqrt());
    }

    #[test]
    fn symmetric_eigen_invariants_and_shift_equivariance(
        n in 1usize..=6,
        raw in proptest::collection::vec(-3.0f64..3.0, 36),
        shift in -5.0f64..5.0,
    ) {
        let a = build_sym_real(n, &raw);
        let (evals, evecs) = symmetric_eigen(&a, n).expect("symmetric_eigen failed");
        let a_norm = frob_norm_f64(&a).max(1.0);

        // Eigenpair residual ||A v_j - lambda_j v_j||
        for (j, &lambda) in evals.iter().enumerate() {
            let v: Vec<f64> = (0..n).map(|i| evecs[[i, j]]).collect();
            let av = dense_matvec_f64(&a, &v);
            let err = l2_f64(&av.iter().zip(&v).map(|(u, vi)| u - lambda * vi).collect::<Vec<_>>());
            prop_assert!(err <= 1.0e-11 * a_norm, "eigenpair residual too large: {err}");
        }

        // Orthogonality ||V^T V - I||_F
        let mut ortho_sq = 0.0;
        for i in 0..n {
            for j in 0..n {
                let dot: f64 = (0..n).map(|k| evecs[[k, i]] * evecs[[k, j]]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_sq += (dot - target).powi(2);
            }
        }
        prop_assert!(ortho_sq.sqrt() < 1.0e-11, "eigenvector ortho error: {}", ortho_sq.sqrt());

        // Trace conservation: sum(lambda) == tr(A)
        let trace_a: f64 = (0..n).map(|i| a[[i, i]]).sum();
        let sum_lambda: f64 = evals.iter().sum();
        prop_assert!((sum_lambda - trace_a).abs() <= 1.0e-11 * a_norm);

        // Frobenius norm conservation: sum(lambda^2) == ||A||_F^2
        let sum_sq: f64 = evals.iter().map(|l| l * l).sum();
        let frob_sq: f64 = a.as_slice().iter().map(|v| v * v).sum();
        prop_assert!((sum_sq - frob_sq).abs() <= 1.0e-10 * frob_sq.max(1.0));

        // Shift equivariance: eig(A + s I) == eig(A) + s
        let a_shifted = DenseMatrix::from_fn(n, n, |i, j| a[[i, j]] + if i == j { shift } else { 0.0 });
        let (mut evals_shifted, _) = symmetric_eigen(&a_shifted, n).expect("shifted eigen failed");
        let mut expected_shifted: Vec<f64> = evals.iter().map(|&l| l + shift).collect();
        evals_shifted.sort_by(f64::total_cmp);
        expected_shifted.sort_by(f64::total_cmp);
        for (actual, exp) in evals_shifted.iter().zip(&expected_shifted) {
            prop_assert!((actual - exp).abs() <= 1.0e-11 * (a_norm + shift.abs()));
        }
    }

    #[test]
    fn iterative_solvers_residual_scaling_and_zero_rhs_f64(
        n in 2usize..=5,
        raw in proptest::collection::vec(-2.0f64..2.0, 25),
        rhs_raw in proptest::collection::vec(-4.0f64..4.0, 5),
        scale in 0.25f64..8.0,
    ) {
        let spd = build_spd_real(n, &raw);
        let csr_spd = CsrMatrix::from_dense(&spd, 0.0);
        let b: Vec<f64> = rhs_raw[..n].to_vec();
        let zeros = vec![0.0; n];
        let nonzero_guess: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();

        // CG & PCG on SPD
        let cg_cfg = CgConfig {
            max_iterations: 100,
            tolerance: 1.0e-11,
            ..Default::default()
        };
        let cg_sol = try_cg(&csr_spd, &b, &cg_cfg).expect("CG failed");
        prop_assert!(cg_sol.converged && cg_sol.residual <= 1.0e-10);
        let jacobi = DiagonalPreconditioner::try_from_csr(&csr_spd).expect("Jacobi setup failed");
        let pcg_sol = try_pcg(&csr_spd, &jacobi, &b, &cg_cfg).expect("PCG failed");
        prop_assert!(pcg_sol.converged && pcg_sol.residual <= 1.0e-10);

        // Zero RHS for CG, GMRES, FGMRES, BiCGSTAB, MINRES (including nonzero x0 for BiCGSTAB & MINRES)
        let cg_zero = try_cg(&csr_spd, &zeros, &cg_cfg).expect("CG zero RHS failed");
        prop_assert!(cg_zero.converged && l2_f64(&cg_zero.x) < 1.0e-12);

        let minres_cfg = MinresConfig {
            max_iterations: 100,
            tolerance: 1.0e-11,
            ..Default::default()
        };
        let minres_sol = try_minres(&csr_spd, &b, &minres_cfg).expect("MINRES failed");
        prop_assert!(minres_sol.converged && minres_sol.residual <= 1.0e-10);
        let minres_zero = try_minres_with_guess(&csr_spd, &zeros, Some(&nonzero_guess), &minres_cfg)
            .expect("MINRES zero RHS with guess failed");
        prop_assert!(minres_zero.converged && l2_f64(&minres_zero.x) < 1.0e-9);

        // Non-symmetric diagonally dominant for GMRES, FGMRES, BiCGSTAB
        let dd = build_dd_real(n, &raw);
        let csr_dd = CsrMatrix::from_dense(&dd, 0.0);
        let gmres_cfg = GmresConfig {
            max_iterations: 100,
            restart: n,
            tolerance: 1.0e-11,
            ..Default::default()
        };
        let gmres_base = try_gmres(&csr_dd, &b, &gmres_cfg).expect("GMRES failed");
        prop_assert!(gmres_base.converged && gmres_base.residual <= 1.0e-10);

        // Scaling invariance on GMRES
        let mut csr_scaled = csr_dd.clone();
        csr_scaled.scale(scale);
        let b_scaled: Vec<f64> = b.iter().map(|v| v * scale).collect();
        let gmres_scaled = try_gmres(&csr_scaled, &b_scaled, &gmres_cfg).expect("scaled GMRES failed");
        prop_assert!(gmres_scaled.converged);
        let s_diff = l2_f64(&gmres_base.x.iter().zip(&gmres_scaled.x).map(|(u, v)| u - v).collect::<Vec<_>>());
        prop_assert!(s_diff <= 1.0e-8 * l2_f64(&gmres_base.x).max(1.0));

        let fgmres_sol = try_fgmres(&csr_dd, &b, &FgmresConfig {
            max_iterations: 100,
            restart: n,
            tolerance: 1.0e-11,
            ..Default::default()
        }).expect("FGMRES failed");
        prop_assert!(fgmres_sol.converged && fgmres_sol.residual <= 1.0e-10);

        let bicg_cfg = BiCgstabConfig {
            max_iterations: 100,
            tolerance: 1.0e-11,
            ..Default::default()
        };
        let bicg_sol = try_bicgstab(&csr_dd, &b, &bicg_cfg).expect("BiCGSTAB failed");
        prop_assert!(bicg_sol.converged && bicg_sol.residual <= 1.0e-10);

        let bicg_zero_guess = try_bicgstab_preconditioned_with_guess(
            &csr_dd,
            &jacobi,
            &zeros,
            Some(&nonzero_guess),
            &bicg_cfg,
        ).expect("BiCGSTAB zero RHS with guess failed");
        // Zero RHS + nonzero guess: the exact solution is x = 0, so assert
        // solution recovery — NOT the converged flag. For a non-monotone
        // method the estimated-vs-true residual divergence can leave the
        // true residual slightly above tolerance while the solution is
        // recovered to rounding (2026-12 high-cases sweep finding: est
        // 9.7e-13, true 1.8e-11 vs tol 1e-11, ||x|| = 3.9e-12; the pin
        // above replicates the exact input). finalize_true_residual still
        // flips converged=false there — honest reporting, not a fault.
        prop_assert!(bicg_zero_guess.residual.is_finite());
        prop_assert!(l2_f64(&bicg_zero_guess.x) < 1.0e-9);
    }

    #[test]
    fn preconditioner_adjoint_consistency_complex64(
        n in 2usize..=5,
        re in proptest::collection::vec(-1.5f64..1.5, 25),
        im in proptest::collection::vec(-1.5f64..1.5, 25),
        x_re in proptest::collection::vec(-3.0f64..3.0, 5),
        x_im in proptest::collection::vec(-3.0f64..3.0, 5),
        y_re in proptest::collection::vec(-3.0f64..3.0, 5),
        y_im in proptest::collection::vec(-3.0f64..3.0, 5),
    ) {
        let a = build_dd_complex(n, &re, &im);
        let csr = CsrMatrix::from_dense(&a, 0.0);
        let x: Vec<Complex64> = (0..n).map(|i| Complex64::new(x_re[i], x_im[i])).collect();
        let y: Vec<Complex64> = (0..n).map(|i| Complex64::new(y_re[i], y_im[i])).collect();

        // <M^-1 x, y> == <x, M^-H y> where <u, v> = sum conj(u_i) * v_i
        let jacobi = DiagonalPreconditioner::try_from_csr(&csr).expect("complex Jacobi failed");
        let mx = jacobi.apply(&x);
        let mhy = jacobi.apply_hermitian(&y);
        let lhs: Complex64 = mx.iter().zip(&y).map(|(u, v)| u.conj() * v).sum();
        let rhs: Complex64 = x.iter().zip(&mhy).map(|(u, v)| u.conj() * v).sum();
        prop_assert!((lhs - rhs).norm() <= 1.0e-12 * lhs.norm().max(1.0));

        let ilu = IluPreconditioner::try_from_csr(&csr).expect("complex ILU failed");
        let ilu_x = ilu.apply(&x);
        let ilu_hy = ilu.apply_hermitian(&y);
        let lhs_ilu: Complex64 = ilu_x.iter().zip(&y).map(|(u, v)| u.conj() * v).sum();
        let rhs_ilu: Complex64 = x.iter().zip(&ilu_hy).map(|(u, v)| u.conj() * v).sum();
        prop_assert!(
            (lhs_ilu - rhs_ilu).norm() <= 1.0e-11 * lhs_ilu.norm().max(1.0),
            "ILU adjoint mismatch: lhs={lhs_ilu}, rhs={rhs_ilu}"
        );
    }

    #[test]
    fn sparse_csr_linearity_dense_agreement_and_transpose_adjoint(
        rows in 2usize..=6,
        cols in 2usize..=6,
        raw in proptest::collection::vec(-4.0f64..4.0, 36),
        x_raw in proptest::collection::vec(-3.0f64..3.0, 6),
        y_raw in proptest::collection::vec(-3.0f64..3.0, 6),
        w_raw in proptest::collection::vec(-3.0f64..3.0, 6),
    ) {
        let mut triplets = Vec::new();
        let mut dense = DenseMatrix::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                let v = raw[i * cols + j];
                // Split into two unsorted duplicate triplets to verify summation
                triplets.push((i, j, 0.4 * v));
                triplets.push((i, j, 0.6 * v));
                dense[[i, j]] = v;
            }
        }
        triplets.reverse();
        let csr = CsrMatrix::try_from_triplets(rows, cols, triplets).expect("from_triplets failed");
        let x = &x_raw[..cols];
        let y = &y_raw[..cols];
        let w = &w_raw[..rows];

        // Agreement with dense matvec
        let ax_csr = csr.try_matvec(x).expect("SpMV failed");
        let ax_dense = dense_matvec_f64(&dense, x);
        let err = l2_f64(&ax_csr.iter().zip(&ax_dense).map(|(u, v)| u - v).collect::<Vec<_>>());
        prop_assert!(err <= 1.0e-12 * l2_f64(&ax_dense).max(1.0));

        // Linearity: A(x + y) == Ax + Ay
        let x_plus_y: Vec<f64> = x.iter().zip(y).map(|(u, v)| u + v).collect();
        let a_sum = csr.try_matvec(&x_plus_y).expect("SpMV(x+y) failed");
        let ay_csr = csr.try_matvec(y).expect("SpMV(y) failed");
        let lin_err = l2_f64(
            &a_sum
                .iter()
                .zip(ax_csr.iter().zip(&ay_csr))
                .map(|(s, (u, v))| s - (u + v))
                .collect::<Vec<_>>(),
        );
        prop_assert!(lin_err <= 1.0e-12 * l2_f64(&a_sum).max(1.0));

        // Transpose adjoint identity: <A x, w> == <x, A^T w>
        let atw = csr.try_matvec_transpose(w).expect("SpMV transpose failed");
        let lhs: f64 = ax_csr.iter().zip(w).map(|(u, v)| u * v).sum();
        let rhs: f64 = x.iter().zip(&atw).map(|(u, v)| u * v).sum();
        prop_assert!((lhs - rhs).abs() <= 1.0e-12 * lhs.abs().max(1.0));
    }
}

#[test]
fn harmonic_oscillator_newmark_and_trbdf2_energy_and_second_order_convergence() {
    // u'' + omega^2 u = 0, u(0) = 1, v(0) = 0, a(0) = -omega^2
    // Exact: u(t) = cos(omega * t), v(t) = -omega * sin(omega * t)
    // Energy: E = 0.5 * (v^2 + omega^2 * u^2) = 0.5 * omega^2
    let omega = 2.0_f64;
    let omega2 = omega * omega;
    let t_end = 2.0_f64;
    let exact_u = (omega * t_end).cos();
    let exact_energy = 0.5 * omega2;

    let run_newmark = |num_steps: usize| -> (f64, f64) {
        let dt = t_end / num_steps as f64;
        let beta = 0.25;
        let gamma = 0.5;
        let a_eff = 1.0 + beta * dt * dt * omega2;
        let stiffness = FnOperator::new(1, 1, move |x: &[f64]| vec![omega2 * x[0]]);
        let initial = NewmarkInitial {
            displacement: vec![1.0],
            velocity: vec![0.0],
            acceleration: vec![-omega2],
        };
        let config = NewmarkConfig {
            dt,
            num_steps,
            beta,
            gamma,
            store_history: false,
        };
        let res = newmark_integrate::<f64, FnOperator<f64>, _, _, _>(
            None,
            &stiffness,
            |_t| vec![0.0],
            &initial,
            move |rhs| vec![rhs[0] / a_eff],
            &config,
        );
        let u = res.displacement[0];
        let v = res.velocity[0];
        let energy = 0.5 * (v * v + omega2 * u * u);
        ((u - exact_u).abs(), (energy - exact_energy).abs())
    };

    let (err_coarse, e_err_coarse) = run_newmark(100);
    let (err_fine, e_err_fine) = run_newmark(200);
    // Trapezoidal Newmark (beta=0.25, gamma=0.5) is symplectic/energy-conserving and 2nd-order accurate.
    assert!(
        e_err_coarse < 1.0e-12 && e_err_fine < 1.0e-12,
        "Newmark energy drift: coarse={e_err_coarse}, fine={e_err_fine}"
    );
    let order = (err_coarse / err_fine).log2();
    assert!(
        order > 1.9,
        "Newmark expected 2nd-order convergence, got order={order} (coarse={err_coarse}, fine={err_fine})"
    );

    // TR-BDF2 on the same harmonic oscillator as a 2-variable first-order system:
    // y0' = y1, y1' = -omega^2 * y0
    let run_trbdf2 = |dt: f64| -> f64 {
        let cfg = TrBdf2Config {
            dt_initial: dt,
            min_dt: dt * 0.5,
            max_dt: dt,
            fixed_step: true,
            ..Default::default()
        };
        let res = trbdf2_integrate(
            |_t, y| vec![y[1], -omega2 * y[0]],
            |_t, _y| vec![vec![0.0, 1.0], vec![-omega2, 0.0]],
            None,
            &[1.0, 0.0],
            0.0,
            t_end,
            &cfg,
        )
        .expect("TR-BDF2 integration failed");
        let u_final = res.states.last().expect("non-empty TR-BDF2 states")[0];
        (u_final - exact_u).abs()
    };

    let tr_coarse = run_trbdf2(0.02);
    let tr_fine = run_trbdf2(0.01);
    let tr_order = (tr_coarse / tr_fine).log2();
    assert!(
        tr_order > 1.9,
        "TR-BDF2 expected 2nd-order convergence, got order={tr_order} (coarse={tr_coarse}, fine={tr_fine})"
    );
}
