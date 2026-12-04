#[path = "support/qa_matrices.rs"]
mod matrices;
use matrices::*;
#[test]
fn relative_residual_norm_normalizes_by_rhs() {
    let mat = spd_tridiagonal(3);
    let x = vec![1.0, 2.0, 1.0];
    let b = mat.matvec(&x);

    let residual: f64 = relative_residual_norm(&mat, &x, &b);
    assert!(residual < 1e-14);
}

#[test]
fn relative_residual_norm_zero_rhs_nonzero_residual_is_infinite() {
    let mat = spd_tridiagonal(2);
    let x = vec![1.0, 0.0];
    let b = vec![0.0, 0.0];

    let residual: f64 = relative_residual_norm(&mat, &x, &b);
    assert!(residual.is_infinite());
}
