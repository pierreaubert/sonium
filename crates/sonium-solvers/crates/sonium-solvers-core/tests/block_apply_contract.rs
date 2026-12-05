//! Verify scalar/block forward, transpose, and Hermitian adjoint equivalence.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_solvers_core::{
    dense::DenseMatrix,
    traits::{AdjointCapability, LinearOperator},
};

struct FallbackOp<'a>(&'a DenseMatrix<Complex64>);

impl LinearOperator<Complex64> for FallbackOp<'_> {
    fn num_rows(&self) -> usize {
        self.0.nrows()
    }
    fn num_cols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_into(x, y);
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_transpose_into(x, y);
    }
    fn transpose_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
    fn hermitian_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
}

struct FusedOp<'a>(&'a DenseMatrix<Complex64>);

impl LinearOperator<Complex64> for FusedOp<'_> {
    fn num_rows(&self) -> usize {
        self.0.nrows()
    }
    fn num_cols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_into(x, y);
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_transpose_into(x, y);
    }
    fn apply_block(&self, x: &DenseMatrix<Complex64>, y: &mut DenseMatrix<Complex64>) {
        self.0.matmul_into(x, y);
    }
    fn apply_transpose_block(&self, x: &DenseMatrix<Complex64>, y: &mut DenseMatrix<Complex64>) {
        self.0.matmul_transa_into(x, y);
    }
    fn transpose_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
    fn hermitian_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
}

fn frobenius_inner(a: &DenseMatrix<Complex64>, b: &DenseMatrix<Complex64>) -> Complex64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(u, v)| u.conj() * v)
        .sum()
}

#[test]
fn block_forward_transpose_and_hermitian_match_scalar_and_adjoint_identities() {
    let m = 23;
    let n = 17;
    let a = DenseMatrix::from_fn(m, n, |i, j| {
        Complex64::new(
            ((i * 7 + j * 3) % 19) as f64 * 0.1 - 0.8,
            ((i * 5 + j * 11) % 13) as f64 * 0.1 - 0.5,
        )
    });
    let fallback = FallbackOp(&a);
    let fused = FusedOp(&a);

    for k in [1usize, 2, 4, 8] {
        let x = DenseMatrix::from_fn(n, k, |i, j| {
            Complex64::new(
                ((i + 2 * j) as f64 * 0.31).sin(),
                ((i * 3 + j) as f64 * 0.19).cos(),
            )
        });
        let z = DenseMatrix::from_fn(m, k, |i, j| {
            Complex64::new(
                ((i * 2 + j) as f64 * 0.27).cos(),
                ((i + 5 * j) as f64 * 0.17).sin(),
            )
        });

        let mut ax_fb = DenseMatrix::zeros(m, k);
        let mut ax_fused = DenseMatrix::zeros(m, k);
        fallback
            .try_apply_block(&x, &mut ax_fb)
            .expect("fallback block");
        fused
            .try_apply_block(&x, &mut ax_fused)
            .expect("fused block");

        let mut atz_fb = DenseMatrix::zeros(n, k);
        let mut atz_fused = DenseMatrix::zeros(n, k);
        fallback
            .try_apply_transpose_block(&z, &mut atz_fb)
            .expect("fallback transpose block");
        fused
            .try_apply_transpose_block(&z, &mut atz_fused)
            .expect("fused transpose block");

        let mut ahz_fb = DenseMatrix::zeros(n, k);
        let mut ahz_fused = DenseMatrix::zeros(n, k);
        fallback
            .try_apply_hermitian_block(&z, &mut ahz_fb)
            .expect("fallback hermitian block");
        fused
            .try_apply_hermitian_block(&z, &mut ahz_fused)
            .expect("fused hermitian block");

        for (lhs, rhs) in ax_fb.as_slice().iter().zip(ax_fused.as_slice()) {
            assert!((*lhs - *rhs).norm() < 1e-12);
        }
        for (lhs, rhs) in atz_fb.as_slice().iter().zip(atz_fused.as_slice()) {
            assert!((*lhs - *rhs).norm() < 1e-12);
        }
        for (lhs, rhs) in ahz_fb.as_slice().iter().zip(ahz_fused.as_slice()) {
            assert!((*lhs - *rhs).norm() < 1e-12);
        }

        // Independent Hermitian adjoint identity: <A X, Z>_F == <X, A^H Z>_F.
        let lhs_ip = frobenius_inner(&ax_fused, &z);
        let rhs_ip = frobenius_inner(&x, &ahz_fused);
        assert!(
            (lhs_ip - rhs_ip).norm() < 1e-11 * lhs_ip.norm().max(1.0),
            "Hermitian adjoint identity mismatch for k={k}: {lhs_ip} vs {rhs_ip}"
        );

        // Independent unconjugated transpose identity: sum_{i,j} (A X)_{ij} Z_{ij} == sum X_{ij} (A^T Z)_{ij}.
        let lhs_bilin: Complex64 = ax_fused
            .as_slice()
            .iter()
            .zip(z.as_slice())
            .map(|(u, v)| *u * *v)
            .sum();
        let rhs_bilin: Complex64 = x
            .as_slice()
            .iter()
            .zip(atz_fused.as_slice())
            .map(|(u, v)| *u * *v)
            .sum();
        assert!(
            (lhs_bilin - rhs_bilin).norm() < 1e-11 * lhs_bilin.norm().max(1.0),
            "transpose bilinear identity mismatch for k={k}: {lhs_bilin} vs {rhs_bilin}"
        );
    }
}
