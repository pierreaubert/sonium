//! Phase 1 metamorphic proptests for direct solvers (20261217-testing.md §3.2).
//!
//! Generated families (n <= 12): well-conditioned random, permutation /
//! anti-identity, extreme row/col scaling (1e±16), rank-deficient by
//! construction, and zero-diagonal sparse patterns. Oracles are the public
//! backward-error helpers; singular inputs must error cleanly, never panic.
//! Case count: `sonium_qa_support::cases(128)` (`PROPTEST_CASES` scales it).

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_direct::{
    DirectFactorization, SparseLuFactorization, cholesky_factorize, cholesky_factorize_hermitian,
    dense_backward_error, dense_componentwise_backward_error, factorize_dense, lu_factorize,
    lu_solve, lu_solve_conj_transpose, lu_solve_transpose, sparse_componentwise_backward_error,
    DenseDirectConfig, LuError,
};
use sonium_solvers_sparse::CsrMatrix;

const MAX_N: usize = 12;

fn flat(n: usize, v: &[f64]) -> Vec<f64> {
    v.iter().take(n * n).copied().collect()
}

/// Diagonally dominant (well-conditioned) dense matrix from flat noise.
fn well_conditioned(n: usize, v: &[f64]) -> DenseMatrix<f64> {
    let d = flat(n, v);
    DenseMatrix::from_fn(n, n, |r, c| {
        let base = d[r * n + c];
        if r == c { base + (n as f64) + 4.0 } else { base }
    })
}

fn rhs(n: usize, v: &[f64]) -> Vec<f64> {
    v.iter().take(n).copied().collect()
}

fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs()))
        })
}

fn any_matrix() -> impl Strategy<Value = (usize, Vec<f64>, Vec<f64>)> {
    (
        1_usize..=MAX_N,
        prop::collection::vec(-4.0_f64..4.0, MAX_N * MAX_N),
        prop::collection::vec(-4.0_f64..4.0, MAX_N),
    )
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(128))]

    #[test]
    fn well_conditioned_lu_backward_error_and_lu_solve_parity(
        (n, vals, bvals) in any_matrix(),
    ) {
        let a = well_conditioned(n, &vals);
        let b = rhs(n, &bvals);
        let factor = lu_factorize(&a).expect("dominant matrix must factorize");
        let x = factor.solve(&b).expect("solve");
        prop_assert!(dense_backward_error(&a, &x, &b).unwrap() < 1e-10);
        prop_assert!(dense_componentwise_backward_error(&a, &x, &b).unwrap() < 1e-10);
        let direct = lu_solve(&a, &b).expect("lu_solve");
        prop_assert!(close(&x, &direct, 1e-9), "factor-solve vs lu_solve diverged");
        // Facade dispatch (Auto -> LU for general class) agrees.
        let facade = factorize_dense(&a, &DenseDirectConfig::default()).expect("facade");
        let xf = DirectFactorization::solve(&facade, &b).expect("facade solve");
        prop_assert!(close(&x, &xf, 1e-9));
        prop_assert!(dense_backward_error(&a, &xf, &b).unwrap() < 1e-10);
    }

    #[test]
    fn permutation_and_anti_identity_solve(
        n in 2_usize..=MAX_N,
        keys in prop::collection::vec(any::<u32>(), MAX_N),
        scales in prop::collection::vec(0.5_f64..4.0, MAX_N),
        bvals in prop::collection::vec(-4.0_f64..4.0, MAX_N),
    ) {
        // Random permutation from sorting by generated keys.
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by_key(|&i| keys[i]);
        let b = rhs(n, &bvals);
        for p in [perm, (0..n).rev().collect::<Vec<_>>()] {
            let a = DenseMatrix::from_fn(n, n, |r, c| if p[r] == c { scales[r] } else { 0.0 });
            let factor = lu_factorize(&a).expect("permutation must factorize");
            let x = factor.solve(&b).expect("solve");
            prop_assert!(dense_backward_error(&a, &x, &b).unwrap() < 1e-12);
            // Exact known solution: x[p[r]] = b[r]/scales[r].
            for r in 0..n {
                prop_assert!((x[p[r]] - b[r] / scales[r]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn extreme_row_col_scaling_componentwise_backward_error(
        (n, vals, bvals) in any_matrix(),
        row_exp in prop::collection::vec(-16_i32..=16, MAX_N),
        col_exp in prop::collection::vec(-16_i32..=16, MAX_N),
    ) {
        let base = well_conditioned(n, &vals);
        let a = DenseMatrix::from_fn(n, n, |r, c| {
            10f64.powi(row_exp[r]) * base[[r, c]] * 10f64.powi(col_exp[c])
        });
        let b = rhs(n, &bvals);
        // Combined row+col spans reach 1e32, beyond the solver's normwise
        // pivot threshold (eps * n * max|A|, lu.rs factor_tolerance): there
        // a clean SingularMatrix error is the documented behaviour, never a
        // panic or a silently inaccurate solve. Recorded as a limitation in
        // the suite report; the bounded row-only family below must succeed.
        match lu_factorize(&a) {
            Ok(factor) => {
                let x = factor.solve(&b).expect("solve");
                prop_assert!(dense_componentwise_backward_error(&a, &x, &b).unwrap() < 1e-8);
            }
            Err(e) => prop_assert!(matches!(e, LuError::SingularMatrix), "unexpected error: {e:?}"),
        }
    }

    #[test]
    fn bounded_row_scaling_always_solves(
        (n, vals, bvals) in any_matrix(),
        row_exp in prop::collection::vec(-3_i32..=3, MAX_N),
    ) {
        let base = well_conditioned(n, &vals);
        let a = DenseMatrix::from_fn(n, n, |r, c| 10f64.powi(row_exp[r]) * base[[r, c]]);
        let b = rhs(n, &bvals);
        let factor = lu_factorize(&a).expect("row-scaled (1e±3) matrix must factorize");
        let x = factor.solve(&b).expect("solve");
        prop_assert!(dense_componentwise_backward_error(&a, &x, &b).unwrap() < 1e-8);
    }

    #[test]
    fn rank_deficient_by_construction_errors_cleanly(
        (n, vals, bvals) in any_matrix(),
    ) {
        let b = rhs(n, &bvals);
        // Duplicate row 0 into the last row (n>=2); zero matrix for n==1.
        let src = well_conditioned(n, &vals);
        let a = if n == 1 {
            DenseMatrix::from_row_major_vec(1, 1, vec![0.0])
        } else {
            DenseMatrix::from_fn(n, n, |r, c| if r == n - 1 { src[[0, c]] } else { src[[r, c]] })
        };
        prop_assert!(lu_factorize(&a).is_err(), "singular matrix must not factorize");
        prop_assert!(lu_solve(&a, &b).is_err());
        prop_assert!(factorize_dense(&a, &DenseDirectConfig::default()).is_err());
        // Sparse twin also errors cleanly.
        let csr = CsrMatrix::from_dense(&a, 0.0);
        prop_assert!(SparseLuFactorization::factorize(&csr).is_err());
    }

    #[test]
    fn zero_diagonal_sparse_pattern_solves(
        n in 2_usize..=MAX_N,
        scales in prop::collection::vec(0.5_f64..4.0, MAX_N),
        bvals in prop::collection::vec(-4.0_f64..4.0, MAX_N),
    ) {
        // Cyclic-shift pattern: zero diagonal, nonsingular by construction.
        let a = DenseMatrix::from_fn(n, n, |r, c| {
            if c == (r + 1) % n { scales[r] } else { 0.0 }
        });
        let b = rhs(n, &bvals);
        let csr = CsrMatrix::from_dense(&a, 0.0);
        let factor = SparseLuFactorization::factorize(&csr).expect("sparse factorize");
        let x = factor.solve(&b).expect("sparse solve");
        prop_assert!(sparse_componentwise_backward_error(&csr, &x, &b).unwrap() < 1e-10);
        let dense_x = lu_solve(&a, &b).expect("dense solve");
        prop_assert!(close(&x, &dense_x, 1e-9));
    }

    #[test]
    fn sparse_of_dense_well_conditioned_matches_dense(
        (n, vals, bvals) in any_matrix(),
    ) {
        let a = well_conditioned(n, &vals);
        let b = rhs(n, &bvals);
        let csr = CsrMatrix::from_dense(&a, 0.0);
        let factor = SparseLuFactorization::factorize(&csr).expect("sparse factorize");
        let x = factor.solve(&b).expect("sparse solve");
        prop_assert!(sparse_componentwise_backward_error(&csr, &x, &b).unwrap() < 1e-10);
        let dense_x = lu_solve(&a, &b).expect("dense solve");
        prop_assert!(close(&x, &dense_x, 1e-8));
    }

    #[test]
    fn transpose_and_conj_transpose_identities_f64(
        (n, vals, bvals) in any_matrix(),
    ) {
        let a = well_conditioned(n, &vals);
        let b = rhs(n, &bvals);
        let factor = lu_factorize(&a).expect("factorize");
        let xt = factor.solve_transpose(&b).expect("transpose solve");
        prop_assert!(dense_backward_error(&a.transposed(), &xt, &b).unwrap() < 1e-10);
        let xt2 = lu_solve_transpose(&a, &b).expect("lu_solve_transpose");
        prop_assert!(close(&xt, &xt2, 1e-9));
        // Real conj-transpose coincides with transpose.
        let xh = factor.solve_conj_transpose(&b).expect("conj-transpose solve");
        prop_assert!(close(&xt, &xh, 1e-12));
    }

    #[test]
    fn hpd_cholesky_backward_error_f64(
        (n, vals, bvals) in any_matrix(),
    ) {
        // A = M^T M + n I is SPD by construction.
        let m = flat(n, &vals);
        let a = DenseMatrix::from_fn(n, n, |r, c| {
            let s: f64 = (0..n).map(|k| m[k * n + r] * m[k * n + c]).sum();
            s + if r == c { n as f64 } else { 0.0 }
        });
        let b = rhs(n, &bvals);
        let factor = cholesky_factorize(&a).expect("SPD must factorize");
        let x = factor.solve(&b).expect("cholesky solve");
        prop_assert!(dense_backward_error(&a, &x, &b).unwrap() < 1e-10);
    }

    #[test]
    fn complex64_lu_transpose_and_cholesky(
        n in 1_usize..=MAX_N,
        re in prop::collection::vec(-3.0_f64..3.0, MAX_N * MAX_N),
        im in prop::collection::vec(-3.0_f64..3.0, MAX_N * MAX_N),
        bre in prop::collection::vec(-3.0_f64..3.0, MAX_N),
        bim in prop::collection::vec(-3.0_f64..3.0, MAX_N),
    ) {
        let get = |v: &[f64], w: &[f64], r: usize, c: usize| {
            Complex64::new(v[r * n + c], w[r * n + c])
        };
        let a = DenseMatrix::from_fn(n, n, |r, c| {
            let base = get(&re, &im, r, c);
            if r == c { base + Complex64::new(n as f64 + 4.0, 0.0) } else { base }
        });
        let b: Vec<Complex64> = (0..n).map(|i| Complex64::new(bre[i], bim[i])).collect();
        let factor = lu_factorize(&a).expect("complex dominant must factorize");
        let x = factor.solve(&b).expect("complex solve");
        prop_assert!(dense_backward_error(&a, &x, &b).unwrap() < 1e-10);
        let direct = lu_solve(&a, &b).expect("complex lu_solve");
        prop_assert!(x.iter().zip(&direct).all(|(u, v)| (u - v).norm() < 1e-8 * (1.0 + u.norm())));
        // Conj-transpose identity: A^H x_h = b.
        let xh = factor.solve_conj_transpose(&b).expect("conj-transpose solve");
        prop_assert!(dense_backward_error(&a.adjoint(), &xh, &b).unwrap() < 1e-10);
        let xh2 = lu_solve_conj_transpose(&a, &b).expect("lu_solve_conj_transpose");
        prop_assert!(xh.iter().zip(&xh2).all(|(u, v)| (u - v).norm() < 1e-8 * (1.0 + u.norm())));
        // Hermitian positive-definite Cholesky: A_h = M^H M + n I.
        let ah = DenseMatrix::from_fn(n, n, |r, c| {
            let s: Complex64 = (0..n).map(|k| get(&re, &im, k, r).conj() * get(&re, &im, k, c)).sum();
            s + if r == c { Complex64::new(n as f64, 0.0) } else { Complex64::new(0.0, 0.0) }
        });
        let chol = cholesky_factorize_hermitian(&ah).expect("HPD must factorize");
        let xc = chol.solve(&b).expect("hermitian cholesky solve");
        prop_assert!(dense_backward_error(&ah, &xc, &b).unwrap() < 1e-10);
    }
}

// Deterministic singular edge cases (also covered by lu_adversarial.rs;
// restated here so this suite is self-contained).
#[test]
fn zero_matrix_errors_cleanly() {
    let a = DenseMatrix::from_row_major_vec(3, 3, vec![0.0; 9]);
    assert!(lu_factorize(&a).is_err());
    assert!(lu_solve(&a, &[1.0, 2.0, 3.0]).is_err());
}
