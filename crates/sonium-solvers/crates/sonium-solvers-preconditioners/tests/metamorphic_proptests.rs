//! Phase 1 metamorphic proptests for preconditioners (20261217-testing.md §3.2).
//!
//! Generated small (n <= 16) SPD diagonally-dominant / Laplacian-like and
//! nonsymmetric diagonally-dominant CSR matrices. For Diagonal, ILU(0),
//! ILUT and AMG (simple `AmgConfig::default()` setup): `apply_block` equals
//! column-wise `apply`, transpose/Hermitian adjoint identities hold where
//! the trait advertises `AdjointCapability::Exact`, and well-posed `apply`
//! is finite and deterministic. Invalid-input behaviour mirrors the fixed
//! contract tests (`adjoint_preconditioner_contract`,
//! `canonical_preconditioner_boundaries`, `amg_shape_contract`), not new
//! invented semantics. Case count: `sonium_qa_support::cases(64)`.

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_solvers_core::{
    dense::DenseMatrix,
    traits::{AdjointCapability, Preconditioner, SolverError},
};
use sonium_solvers_preconditioners::{
    AmgConfig, AmgPreconditioner, DiagonalPreconditioner, IluPreconditioner, IlutPreconditioner,
};
use sonium_solvers_sparse::CsrMatrix;

const MAX_N: usize = 16;

fn close_f64(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())))
}
fn close_c64(a: &[Complex64], b: &[Complex64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).norm() <= tol * (1.0 + x.norm().max(y.norm())))
}
fn finite_f64(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn finite_c64(v: &[Complex64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Symmetric strictly diagonally dominant (hence SPD) CSR from flat noise.
fn spd_f64(n: usize, v: &[f64]) -> CsrMatrix<f64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        let mut row_abs = 0.0;
        for j in 0..n {
            if i != j {
                let val = v[i.min(j) * MAX_N + i.max(j)] * 0.25;
                row_abs += val.abs();
                triplets.push((i, j, val));
            }
        }
        triplets.push((i, i, row_abs + 2.0 + v[i * MAX_N + i].abs()));
    }
    CsrMatrix::try_from_triplets(n, n, triplets).expect("generated SPD CSR")
}

/// Nonsymmetric strictly diagonally dominant CSR.
fn nonsym_f64(n: usize, v: &[f64]) -> CsrMatrix<f64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        let mut row_abs = 0.0;
        for j in 0..n {
            if i != j {
                let val = v[i * MAX_N + j] * 0.25;
                row_abs += val.abs();
                triplets.push((i, j, val));
            }
        }
        triplets.push((i, i, row_abs + 2.0 + v[i * MAX_N + i].abs()));
    }
    CsrMatrix::try_from_triplets(n, n, triplets).expect("generated nonsym CSR")
}

/// Hermitian strictly diagonally dominant CSR (real positive diagonal).
fn hermitian_c64(n: usize, re: &[f64], im: &[f64]) -> CsrMatrix<Complex64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        let mut row_abs = 0.0;
        for j in 0..n {
            if i != j {
                let val = Complex64::new(
                    re[i.min(j) * MAX_N + i.max(j)] * 0.2,
                    im[i.min(j) * MAX_N + i.max(j)] * 0.2,
                );
                row_abs += val.norm();
                triplets.push((i, j, if i < j { val } else { val.conj() }));
            }
        }
        triplets.push((
            i,
            i,
            Complex64::new(row_abs + 2.0 + re[i * MAX_N + i].abs(), 0.0),
        ));
    }
    CsrMatrix::try_from_triplets(n, n, triplets).expect("generated Hermitian CSR")
}

fn gen_f64() -> impl Strategy<Value = (usize, Vec<f64>, Vec<f64>, Vec<f64>)> {
    (
        1_usize..=MAX_N,
        prop::collection::vec(-1.0_f64..1.0, MAX_N * MAX_N),
        prop::collection::vec(-2.0_f64..2.0, MAX_N),
        prop::collection::vec(-2.0_f64..2.0, MAX_N),
    )
}
fn gen_c64() -> impl Strategy<Value = (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    (
        1_usize..=MAX_N,
        prop::collection::vec(-1.0_f64..1.0, MAX_N * MAX_N),
        prop::collection::vec(-1.0_f64..1.0, MAX_N * MAX_N),
        prop::collection::vec(-2.0_f64..2.0, MAX_N),
        prop::collection::vec(-2.0_f64..2.0, MAX_N),
    )
}

fn check_f64<P: Preconditioner<f64>>(p: &P, n: usize, x: &[f64], y: &[f64]) -> Result<(), TestCaseError> {
    let x = &x[..n];
    let y = &y[..n];
    let mx = p.try_apply(x).expect("well-posed apply");
    prop_assert!(finite_f64(&mx), "non-finite apply output");
    prop_assert!(close_f64(&mx, &p.apply(x), 1e-12), "determinism try_apply vs apply");
    prop_assert!(close_f64(&mx, &p.try_apply(x).unwrap(), 0.0), "setup determinism");
    // apply_block == column-wise (2 columns: x, y)
    let block_in = DenseMatrix::from_fn(n, 2, |i, j| if j == 0 { x[i] } else { y[i] });
    let mut block_out = DenseMatrix::zeros(n, 2);
    p.try_apply_block(&block_in, &mut block_out).expect("block apply");
    for (col, vec) in [(0, x), (1, y)] {
        let expect = p.try_apply(vec).unwrap();
        let got: Vec<f64> = (0..n).map(|i| block_out[[i, col]]).collect();
        prop_assert!(close_f64(&got, &expect, 1e-10), "apply_block != column-wise apply");
        prop_assert!(finite_f64(&got));
    }
    if p.transpose_capability() == AdjointCapability::Exact {
        let mt_y = p.try_apply_transpose(y).expect("transpose");
        let lhs: f64 = mx.iter().zip(y).map(|(a, b)| a * b).sum();
        let rhs: f64 = x.iter().zip(&mt_y).map(|(a, b)| a * b).sum();
        prop_assert!((lhs - rhs).abs() <= 1e-8 * (1.0 + lhs.abs().max(rhs.abs())), "transpose identity {lhs} vs {rhs}");
        let mut bout = DenseMatrix::zeros(n, 2);
        p.try_apply_transpose_block(&block_in, &mut bout).expect("transpose block");
        let got: Vec<f64> = (0..n).map(|i| bout[[i, 0]]).collect();
        prop_assert!(close_f64(&got, &p.try_apply_transpose(x).unwrap(), 1e-10), "transpose block");
    } else {
        prop_assert!(matches!(p.try_apply_transpose(x), Err(SolverError::UnsupportedOperation { .. })), "expected unsupported transpose");
    }
    if p.hermitian_capability() == AdjointCapability::Exact {
        let mh_y = p.try_apply_hermitian(y).expect("hermitian");
        let lhs: f64 = mx.iter().zip(y).map(|(a, b)| a * b).sum();
        let rhs: f64 = x.iter().zip(&mh_y).map(|(a, b)| a * b).sum();
        prop_assert!((lhs - rhs).abs() <= 1e-8 * (1.0 + lhs.abs().max(rhs.abs())), "hermitian identity {lhs} vs {rhs}");
        let mut bout = DenseMatrix::zeros(n, 2);
        p.try_apply_hermitian_block(&block_in, &mut bout).expect("hermitian block");
        let got: Vec<f64> = (0..n).map(|i| bout[[i, 0]]).collect();
        prop_assert!(close_f64(&got, &p.try_apply_hermitian(x).unwrap(), 1e-10), "hermitian block");
    } else {
        prop_assert!(matches!(p.try_apply_hermitian(x), Err(SolverError::UnsupportedOperation { .. })), "expected unsupported hermitian");
    }
    Ok(())
}

fn check_c64<P: Preconditioner<Complex64>>(p: &P, n: usize, xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64]) -> Result<(), TestCaseError> {
    let x: Vec<Complex64> = (0..n).map(|i| Complex64::new(xr[i], xi[i])).collect();
    let y: Vec<Complex64> = (0..n).map(|i| Complex64::new(yr[i], yi[i])).collect();
    let mx = p.try_apply(&x).expect("well-posed apply");
    prop_assert!(finite_c64(&mx));
    let block_in = DenseMatrix::from_fn(n, 2, |i, j| if j == 0 { x[i] } else { y[i] });
    let mut block_out = DenseMatrix::zeros(n, 2);
    p.try_apply_block(&block_in, &mut block_out).expect("block");
    let got: Vec<Complex64> = (0..n).map(|i| block_out[[i, 0]]).collect();
    prop_assert!(close_c64(&got, &mx, 1e-10), "apply_block != column-wise");
    if p.transpose_capability() == AdjointCapability::Exact {
        let mt_y = p.try_apply_transpose(&y).expect("transpose");
        let lhs: Complex64 = mx.iter().zip(&y).map(|(a, b)| *a * *b).sum();
        let rhs: Complex64 = x.iter().zip(&mt_y).map(|(a, b)| *a * *b).sum();
        prop_assert!((lhs - rhs).norm() <= 1e-8 * (1.0 + lhs.norm().max(rhs.norm())), "transpose identity");
    }
    if p.hermitian_capability() == AdjointCapability::Exact {
        let mh_y = p.try_apply_hermitian(&y).expect("hermitian");
        let lhs: Complex64 = mx.iter().zip(&y).map(|(a, b)| a.conj() * *b).sum();
        let rhs: Complex64 = x.iter().zip(&mh_y).map(|(a, b)| a.conj() * *b).sum();
        prop_assert!((lhs - rhs).norm() <= 1e-8 * (1.0 + lhs.norm().max(rhs.norm())), "hermitian identity");
        let mut bout = DenseMatrix::zeros(n, 2);
        p.try_apply_hermitian_block(&block_in, &mut bout).expect("hermitian block");
        let got: Vec<Complex64> = (0..n).map(|i| bout[[i, 0]]).collect();
        prop_assert!(close_c64(&got, &p.try_apply_hermitian(&x).unwrap(), 1e-10), "hermitian block");
    }
    Ok(())
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(64))]

    #[test]
    fn diagonal_spd_and_nonsym_f64((n, vals, x, y) in gen_f64()) {
        let p1 = DiagonalPreconditioner::try_from_csr(&spd_f64(n, &vals)).expect("diag SPD setup");
        check_f64(&p1, n, &x, &y)?;
        let p2 = DiagonalPreconditioner::try_from_csr(&nonsym_f64(n, &vals)).expect("diag nonsym setup");
        check_f64(&p2, n, &x, &y)?;
        // Diagonal oracle: apply == r / diag(A)
        let a = spd_f64(n, &vals);
        let diag = a.diagonal();
        let got = p1.apply(&x[..n]);
        let expect: Vec<f64> = x[..n].iter().zip(&diag).map(|(r, d)| r / d).collect();
        prop_assert!(close_f64(&got, &expect, 1e-12));
    }

    #[test]
    fn ilu_spd_and_nonsym_f64((n, vals, x, y) in gen_f64()) {
        let p1 = IluPreconditioner::try_from_csr(&spd_f64(n, &vals)).expect("ILU SPD setup");
        check_f64(&p1, n, &x, &y)?;
        let p2 = IluPreconditioner::try_from_csr(&nonsym_f64(n, &vals)).expect("ILU nonsym setup");
        check_f64(&p2, n, &x, &y)?;
    }

    #[test]
    fn ilut_spd_and_nonsym_f64((n, vals, x, y) in gen_f64()) {
        let p1 = IlutPreconditioner::try_from_csr(&spd_f64(n, &vals)).expect("ILUT SPD setup");
        check_f64(&p1, n, &x, &y)?;
        let p2 = IlutPreconditioner::try_from_csr(&nonsym_f64(n, &vals)).expect("ILUT nonsym setup");
        check_f64(&p2, n, &x, &y)?;
    }

    #[test]
    fn amg_spd_f64((n, vals, x, y) in gen_f64()) {
        let p = AmgPreconditioner::try_from_csr(&spd_f64(n, &vals), AmgConfig::default()).expect("AMG SPD setup");
        check_f64(&p, n, &x, &y)?;
    }

    #[test]
    fn diagonal_and_ilu_hermitian_c64((n, re, im, xr, yr) in gen_c64()) {
        let a = hermitian_c64(n, &re, &im);
        let xv: Vec<f64> = xr.clone(); let yv: Vec<f64> = yr.clone();
        let xi_v: Vec<f64> = (0..MAX_N).map(|i| im[i * 7 % (MAX_N*MAX_N)]).collect();
        let yi_v: Vec<f64> = (0..MAX_N).map(|i| re[i * 5 % (MAX_N*MAX_N)]).collect();
        let p = DiagonalPreconditioner::try_from_csr(&a).expect("diag c64 setup");
        check_c64(&p, n, &xv, &xi_v, &yv, &yi_v)?;
        let p = IluPreconditioner::try_from_csr(&a).expect("ILU c64 setup");
        check_c64(&p, n, &xv, &xi_v, &yv, &yi_v)?;
        let p = IlutPreconditioner::try_from_csr(&a).expect("ILUT c64 setup");
        check_c64(&p, n, &xv, &xi_v, &yv, &yi_v)?;
    }
}

// ---- Invalid / singular inputs: mirror existing contract tests ----

#[test]
fn invalid_inputs_mirror_existing_contracts() {
    // canonical_preconditioner_boundaries: unsorted rows rejected by checked constructors
    let noncanonical = CsrMatrix::try_from_raw_parts(2, 2, vec![0, 2, 3], vec![1, 0, 1], vec![2.0, 3.0, 4.0]).unwrap();
    assert!(DiagonalPreconditioner::try_from_csr(&noncanonical).is_err());
    assert!(IluPreconditioner::try_from_csr(&noncanonical).is_err());
    assert!(IlutPreconditioner::try_from_csr(&noncanonical).is_err());

    // diagonal.rs checked constructors reject non-finite; zero diagonal is graceful (finite)
    assert!(DiagonalPreconditioner::<f64>::try_from_diagonal(&[1.0, f64::NAN]).is_err());
    assert!(DiagonalPreconditioner::<f64>::try_from_diagonal(&[f64::INFINITY]).is_err());
    let zero_diag = DiagonalPreconditioner::<f64>::from_diagonal(&[2.0, 0.0, 1e-30]);
    assert!(zero_diag.apply(&[4.0, 5.0, 6.0]).iter().all(|v| (*v).is_finite()));

    // Singular zero matrix: ILU family checked setup errors (skipped/regularized pivots),
    // Diagonal checked setup succeeds with finite apply (mirrors zero-entry handling).
    let zero = CsrMatrix::try_from_triplets(3, 3, vec![(0, 0, 0.0), (1, 1, 0.0), (2, 2, 0.0)]).unwrap();
    assert!(IluPreconditioner::try_from_csr(&zero).is_err());
    assert!(IlutPreconditioner::try_from_csr(&zero).is_err());
    let diag_zero = DiagonalPreconditioner::<f64>::try_from_csr(&zero).expect("zero diagonal is finite state");
    assert!(diag_zero.apply(&[1.0, 2.0, 3.0]).iter().all(|v| (*v).is_finite()));

    // Non-finite RHS via checked apply errors, never panics (trait contract)
    let diag = DiagonalPreconditioner::try_from_diagonal(&[2.0, 2.0]).unwrap();
    assert!(diag.try_apply(&[1.0, f64::NAN]).is_err());
    let ilu = IluPreconditioner::try_from_csr(&spd_f64(2, &[0.1; MAX_N * MAX_N])).unwrap();
    assert!(ilu.try_apply(&[f64::INFINITY, 1.0]).is_err());

    // amg_shape_contract: wrong-size checked apply is DimensionMismatch; rectangular setup errors
    let amg = AmgPreconditioner::try_from_csr(&CsrMatrix::<f64>::identity(4), AmgConfig::default()).unwrap();
    assert!(matches!(amg.try_apply(&[2.0; 3]), Err(SolverError::DimensionMismatch { expected: 4, got: 3 })));
    let rect = CsrMatrix::try_from_triplets(2, 3, vec![(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
    assert!(AmgPreconditioner::<f64>::try_from_csr(&rect, AmgConfig::default()).is_err());
}
