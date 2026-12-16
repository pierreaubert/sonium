//! Metamorphic property tests for `sonium-solvers-eigen`.
//!
//! T2.8 conditional oracle (facade audit: the facade eigen suite is f64-only):
//! exactly one randomized complex-Hermitian oracle with an INDEPENDENT
//! eigenpair residual computed in this test (manual CSR SpMV), never the
//! solver's own `residual_norms`. The family A = C·Cᴴ + n·I is Hermitian
//! positive definite, so its spectrum is real; the returned Ritz pair must
//! satisfy ‖Av − λv‖ ≪ scale, λ must be real, and v must be Euclidean-
//! normalized. Per T2.8, nothing else is added for this crate.

// Rust guideline compliant 2026-12-15

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_solvers_eigen::{ComplexArnoldiConfig, complex_shift_invert_arnoldi_generalized};
use sonium_solvers_sparse::CsrMatrix;

/// Manual CSR SpMV, independent of every solver code path.
fn spmv(a: &CsrMatrix<Complex64>, x: &[Complex64]) -> Vec<Complex64> {
    (0..a.num_rows)
        .map(|row| {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in a.row_ptrs[row]..a.row_ptrs[row + 1] {
                sum += a.values[k] * x[a.col_indices[k]];
            }
            sum
        })
        .collect()
}

/// Euclidean norm of a complex vector.
fn norm(v: &[Complex64]) -> f64 {
    v.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// A randomized complex-Hermitian fixture must yield a converged Ritz
    /// pair with a real eigenvalue, a normalized eigenvector, and a small
    /// residual computed independently of the solver.
    #[test]
    fn complex_hermitian_ritz_pair_has_independent_residual(
        bytes in prop::collection::vec(any::<u8>(), 96),
    ) {
        // A = C·Cᴴ + n·I with n = 3..=6: Hermitian, positive definite,
        // real spectrum in [n, 2n] for components bounded by 1.
        let n = 3 + usize::from(bytes[0]) % 4;
        let component = |index: usize| {
            let hi = f64::from(bytes[(1 + index * 5) % bytes.len()]);
            let lo = f64::from(bytes[(2 + index * 7) % bytes.len()]);
            Complex64::new(hi / 128.0 - 1.0, lo / 128.0 - 1.0)
        };
        let mut dense = vec![vec![Complex64::new(0.0, 0.0); n]; n];
        for (i, row) in dense.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let mut sum = Complex64::new(0.0, 0.0);
                for k in 0..n {
                    sum += component(i * n + k) * component(j * n + k).conj();
                }
                if i == j {
                    sum += Complex64::new(n as f64, 0.0);
                }
                *cell = sum;
            }
        }
        let operator = CsrMatrix {
            num_rows: n,
            num_cols: n,
            values: dense.iter().flatten().copied().collect(),
            col_indices: (0..n * n).map(|k| k % n).collect(),
            row_ptrs: (0..=n).map(|row| row * n).collect(),
        };
        let mass = CsrMatrix {
            num_rows: n,
            num_cols: n,
            values: vec![Complex64::new(1.0, 0.0); n],
            col_indices: (0..n).collect(),
            row_ptrs: (0..=n).collect(),
        };
        let config = ComplexArnoldiConfig {
            // Targets in [0, 8) sit at or below the spectrum band [n, 2n].
            target: Complex64::new(f64::from(bytes[90]) / 32.0, 0.0),
            num_eigenvalues: 1,
            // ≥ max n (6) so max_basis = min(8, n) = n: the full Krylov
            // space yields exact Ritz pairs for these small fixtures.
            krylov_dimension: 8,
            tolerance: 1.0e-8,
            max_qr_iterations: 500,
            breakdown_tolerance: 1.0e-14,
        };
        let result = complex_shift_invert_arnoldi_generalized(&operator, &mass, &config)
            .expect("randomized Hermitian fixture must solve");
        prop_assert!(result.converged, "Hermitian fixture must converge");
        prop_assert_eq!(result.eigenvalues.len(), 1);
        prop_assert_eq!(result.residual_norms.len(), 1);

        // Independent eigenpair oracle, computed here and never by the
        // solver: manual SpMV, manual λv, manual norm.
        let lambda = result.eigenvalues[0];
        let v = result.eigenvectors.column_to_vec(0);
        prop_assert_eq!(v.len(), n);
        let v_norm = norm(&v);
        prop_assert!(
            (v_norm - 1.0).abs() <= 1.0e-9,
            "eigenvector must be Euclidean-normalized: {v_norm:e}"
        );
        // A Hermitian spectrum is real.
        prop_assert!(
            lambda.im.abs() <= 1.0e-6 * (1.0 + lambda.re.abs()),
            "Hermitian spectrum must be real: λ = {lambda:?}"
        );
        // ‖Av − λv‖ small relative to ‖Av‖ + |λ|·‖v‖; this is also the
        // spectrum-membership check: a normalized v with a tiny residual
        // certifies λ as an eigenvalue of A.
        let av = spmv(&operator, &v);
        let residual = av
            .iter()
            .zip(&v)
            .map(|(&p, &vi)| p - lambda * vi)
            .collect::<Vec<_>>();
        let residual_norm = norm(&residual);
        let av_norm = norm(&av);
        // scale ≥ λmin·‖v‖ ≥ n ≥ 3 for this PD family, so no absolute
        // floor is needed — the relative bound stays mutation-sensitive.
        let scale = av_norm + lambda.norm() * v_norm;
        prop_assert!(
            residual_norm <= 1.0e-6 * scale,
            "independent residual {residual_norm:e} exceeds scale {scale:e}"
        );
    }
}
