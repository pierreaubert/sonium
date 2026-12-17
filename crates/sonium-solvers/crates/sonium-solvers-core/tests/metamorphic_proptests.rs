//! Metamorphic property tests for `sonium-solvers-core` BLAS and vector helpers.
//!
//! Orients the in-house kernels against independent manual oracles and checks
//! scale, involution, and conjugation-convention relations.

// Rust guideline compliant 2026-12-15

use approx::assert_relative_eq;
use num_complex::Complex64;
use proptest::prelude::*;
use sonium_solvers_core::blas_helpers::{
    axpy, dot_unconjugated, inner_product, vector_norm, vector_norm_sqr,
};
use sonium_solvers_core::vec_ops::{
    vec_add, vec_add_scaled, vec_inf_norm, vec_neg, vec_scale, vec_sub,
};

/// Random finite f64 vector, length 0..=32, components in ±1e6.
fn finite_vec() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1e6_f64..1e6_f64, 0..=32)
}

/// Two finite f64 vectors of a SHARED random length. Generating lengths
/// independently and filtering with prop_assume matches ~3% of draws at
/// 0..=32 and trips proptest's reject limit; prop_flat_map shares the length.
fn paired_finite_vec() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (0..=32_usize).prop_flat_map(|len| {
        let xs = prop::collection::vec(-1e6_f64..1e6_f64, len);
        let ys = prop::collection::vec(-1e6_f64..1e6_f64, len);
        (xs, ys)
    })
}

/// Two finite Complex64 vectors of a SHARED random length (see paired_finite_vec).
fn paired_finite_cvec() -> impl Strategy<Value = (Vec<Complex64>, Vec<Complex64>)> {
    (0..=16_usize).prop_flat_map(|len| {
        let pair_vec = || {
            prop::collection::vec((-10.0_f64..10.0, -10.0_f64..10.0), len).prop_map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(re, im)| Complex64::new(re, im))
                    .collect()
            })
        };
        (pair_vec(), pair_vec())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// inner_product equals the manual oracle Σ x_i·y_i for real inputs.
    ///
    /// Tolerance is the standard dot-product backward error, not a plain
    /// relative bound: the AVX2/FMA kernel accumulates in interleaved lanes
    /// with fused multiply-add while the oracle sums sequentially, and with
    /// components up to 1e6 the products reach 1e12 and may cancel (observed:
    /// 4e-12 relative difference at 9.1e7 magnitude — pure order noise).
    /// Bound: 256·eps·Σ|x_i·y_i| (≥ 4× the strict 2·γ_n·Σ|x_i·y_i|, n ≤ 32).
    /// A conjugation/index convention flip errs by O(Σ|x_i·y_i|) — ~2^60×
    /// the tolerance — so the oracle keeps full detection power.
    #[test]
    fn inner_product_matches_manual_oracle((xs, ys) in paired_finite_vec()) {
        let manual: f64 = xs.iter().zip(&ys).map(|(a, b)| a * b).sum();
        let got = inner_product(&xs, &ys);
        let abs_sum: f64 = xs.iter().zip(&ys).map(|(a, b)| (a * b).abs()).sum();
        let tolerance = 256.0 * f64::EPSILON * abs_sum;
        let diff = (got - manual).abs();
        assert!(
            diff <= tolerance,
            "inner_product {got} vs oracle {manual}: diff {diff} > tol {tolerance}"
        );
    }

    /// Complex oracle pins the conjugation convention: inner_product(x, y)
    /// must equal Σ conj(x_i)·y_i (FIRST argument conjugated,
    /// blas_helpers.rs:10). Hermitian symmetry <x,y> = conj(<y,x>) is also
    /// asserted, but symmetry alone holds under either convention and cannot
    /// catch a convention flip — the manual oracle can.
    #[test]
    fn inner_product_is_conjugate_manual_and_hermitian(
        (xs, ys) in paired_finite_cvec(),
    ) {
        let manual: Complex64 = xs.iter().zip(&ys)
            .map(|(x, y)| x.conj() * y)
            .sum();
        let got = inner_product(&xs, &ys);
        assert_relative_eq!(got.re, manual.re, max_relative = 1e-12, epsilon = 1e-9);
        assert_relative_eq!(got.im, manual.im, max_relative = 1e-12, epsilon = 1e-9);
        let yx = inner_product(&ys, &xs);
        assert_relative_eq!(got.re, yx.re, max_relative = 1e-12, epsilon = 1e-9);
        assert_relative_eq!(got.im, -yx.im, max_relative = 1e-12, epsilon = 1e-9);
    }

    /// dot_unconjugated equals Σ x_i·y_i and is symmetric in its arguments.
    #[test]
    fn dot_unconjugated_matches_manual_and_is_symmetric(
        (xs, ys) in paired_finite_cvec(),
    ) {
        let manual: Complex64 = xs.iter().zip(&ys)
            .map(|(x, y)| x * y)
            .sum();
        let got = dot_unconjugated(&xs, &ys);
        assert_relative_eq!(got.re, manual.re, max_relative = 1e-12, epsilon = 1e-9);
        assert_relative_eq!(got.im, manual.im, max_relative = 1e-12, epsilon = 1e-9);
        let rev = dot_unconjugated(&ys, &xs);
        assert_relative_eq!(got.re, rev.re, max_relative = 1e-12, epsilon = 1e-9);
        assert_relative_eq!(got.im, rev.im, max_relative = 1e-12, epsilon = 1e-9);
    }

    /// vector_norm_sqr / vector_norm match the manual sum-of-squares oracle,
    /// and norm² == norm_sqr.
    #[test]
    fn norms_match_manual_oracle(x in finite_vec()) {
        let manual: f64 = x.iter().map(|v| v * v).sum();
        let sqr = vector_norm_sqr(&x);
        let norm = vector_norm(&x);
        assert_relative_eq!(sqr, manual, max_relative = 1e-12, epsilon = 1e-9);
        assert_relative_eq!(norm, manual.sqrt(), max_relative = 1e-12, epsilon = 1e-12);
        assert_relative_eq!(norm * norm, manual, max_relative = 1e-9, epsilon = 1e-9);
    }

    /// Scale metamorphic relation: ‖c·x‖ == |c|·‖x‖ for c > 0.
    #[test]
    fn norm_is_positive_scale_metamorphic(x in finite_vec(), scale in 1e-3_f64..1e3_f64) {
        let scaled: Vec<f64> = x.iter().map(|v| v * scale).collect();
        let n1 = vector_norm(&x);
        let n2 = vector_norm(&scaled);
        assert_relative_eq!(n2, n1 * scale, max_relative = 1e-12, epsilon = 1e-12);
    }

    /// axpy equals the manual y + α·x oracle.
    #[test]
    fn axpy_matches_manual_oracle(
        alpha in -1e3_f64..1e3_f64,
        (xs, ys) in paired_finite_vec(),
    ) {
        let mut dst = ys.clone();
        axpy(alpha, &xs, &mut dst);
        for (g, (y, x)) in dst.iter().zip(ys.iter().zip(&xs)) {
            // The kernel uses fused mul_add; the oracle rounds the product
            // separately. Bound by 8 ulps of the operand magnitudes so
            // cancellation in y + α·x cannot false-fail (operands reach
            // 1e3·1e6 = 1e9, where 1 ulp ≈ 1.2e-7 ≫ a fixed 1e-9 epsilon).
            let expected = y + alpha * x;
            let tolerance = 8.0 * f64::EPSILON * (y.abs() + (alpha * x).abs());
            assert!(
                (g - expected).abs() <= tolerance,
                "axpy element {g} vs {expected} exceeds tol {tolerance}"
            );
        }
    }

    /// vec_ops match their manual oracles. vec_add_scaled(a, b, α) = a + α·b
    /// (confirmed at src/vec_ops.rs:99).
    #[test]
    fn vec_ops_match_manual_oracles(
        alpha in -1e3_f64..1e3_f64,
        (xs, ys) in paired_finite_vec(),
    ) {
        let n = xs.len();
        let add = vec_add(&xs, &ys);
        let sub = vec_sub(&xs, &ys);
        let neg = vec_neg(&xs);
        let scaled = vec_scale(&xs, alpha);
        let add_scaled = vec_add_scaled(&xs, &ys, alpha);
        for i in 0..n {
            assert_relative_eq!(add[i], xs[i] + ys[i], max_relative = 1e-12, epsilon = 1e-9);
            assert_relative_eq!(sub[i], xs[i] - ys[i], max_relative = 1e-12, epsilon = 1e-9);
            assert_eq!(neg[i], -xs[i]);
            assert_relative_eq!(scaled[i], xs[i] * alpha, max_relative = 1e-12, epsilon = 1e-9);
            // Same fused-mul-add bound as axpy: the kernel may fuse α·b + a.
            let expected = xs[i] + alpha * ys[i];
            let tolerance = 8.0 * f64::EPSILON * (xs[i].abs() + (alpha * ys[i]).abs());
            assert!(
                (add_scaled[i] - expected).abs() <= tolerance,
                "vec_add_scaled {} vs {expected} exceeds tol {tolerance}",
                add_scaled[i]
            );
        }
    }

    /// vec_inf_norm equals the manual max-|x| oracle and is nonnegative.
    #[test]
    fn inf_norm_matches_manual_oracle(x in finite_vec()) {
        let manual = x.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let got = vec_inf_norm(&x);
        assert!(got >= 0.0);
        assert_relative_eq!(got, manual, max_relative = 1e-12, epsilon = 1e-15);
    }

    /// Double negation is bit-exact involution on finite inputs.
    #[test]
    fn negation_is_bit_exact_involution(x in finite_vec()) {
        let twice = vec_neg(&vec_neg(&x));
        for (a, b) in twice.iter().zip(&x) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
