//! Metamorphic property tests for `sonium-qa-support`.
//!
//! Error-metric invariance oracles for the shared QA numeric helpers:
//! relative error must be scale-invariant, exactly zero on identity, and
//! infinite on mismatched lengths, non-finite samples, or a nonzero
//! deviation against an exactly zero reference (the reviews/README
//! priority-1 bug class). Mirrors the unit rules in src/numeric.rs with
//! random data. l2_norm gets the nonnegativity and zero-iff-zero
//! invariants; result.rs and sim_reference.rs are glue and deliberately
//! get no forced properties.
//!
//! Run with: cargo test -p sonium-qa-support --features numerics --release

// Rust guideline compliant 2026-12-15

use proptest::prelude::*;
use sonium_qa_support::numeric::{l2_norm, relative_error};

/// Random finite f64 in [-1000, 1000) with 16-bit resolution from a byte
/// stream. Deterministic, rejection-free, and far from the float extremes
/// so the scale-oracle tolerances stay meaningful.
fn sampled(bytes: &[u8], index: usize) -> f64 {
    let len = bytes.len();
    let hi = f64::from(bytes.get(index % len).copied().unwrap_or(0));
    let lo = f64::from(bytes.get((index + 11) % len).copied().unwrap_or(0));
    let unit = (hi * 256.0 + lo) / 65536.0;
    unit * 2000.0 - 1000.0
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// relative_error must be scale-invariant for c > 0 and exactly zero on
    /// identity; the priority-1 probe (tiny nonzero deviation against an
    /// exactly zero reference) must be infinite, never zero.
    #[test]
    fn relative_error_is_scale_invariant_and_zero_on_identity(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        let n = 1 + usize::from(bytes.get(48).copied().unwrap_or(0)) % 8;
        let a: Vec<f64> = (0..n).map(|i| sampled(&bytes, i * 2)).collect();
        let b: Vec<f64> = (0..n).map(|i| sampled(&bytes, i * 2 + 1)).collect();

        // Identity: an exactly matching pair is exactly zero.
        prop_assert_eq!(
            relative_error(&a, &a),
            0.0,
            "identity error must be exactly zero"
        );

        // The exact reviews/README priority-1 probe.
        prop_assert!(
            relative_error(&[1e-9_f64], &[0.0]).is_infinite(),
            "tiny nonzero deviation against a zero reference must be infinite"
        );

        // Scale invariance: c > 0 rescales both sides identically.
        let exponent = i32::from(bytes.get(49).copied().unwrap_or(0)) % 21 - 10;
        let c = 10f64.powi(exponent);
        let scaled_a: Vec<f64> = a.iter().map(|v| v * c).collect();
        let scaled_b: Vec<f64> = b.iter().map(|v| v * c).collect();
        let base = relative_error(&a, &b);
        let scaled = relative_error(&scaled_a, &scaled_b);
        let ref_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        let diff_norm = a
            .iter()
            .zip(&b)
            .map(|(x, y)| {
                let d = x - y;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        if ref_norm == 0.0 {
            if diff_norm == 0.0 {
                prop_assert_eq!(base, 0.0);
            } else {
                prop_assert!(base.is_infinite());
            }
        } else {
            let expected = diff_norm / ref_norm;
            prop_assert!(
                (base - expected).abs() <= 1e-12 * expected + 1e-14,
                "relative_error {base:e} != independent L2 ratio {expected:e}"
            );
        }
        if base.is_infinite() {
            prop_assert!(
                scaled.is_infinite(),
                "scale {c:e} turned an infinite error finite"
            );
        } else {
            prop_assert!(
                (scaled - base).abs() <= 1e-12 * base + 1e-14,
                "scale {c:e} broke invariance: base {base:e}, scaled {scaled:e}"
            );
        }
    }

    /// Mismatched lengths, non-finite samples, and the zero-reference rule
    /// must all surface as infinity (the documented rejection contract),
    /// while an exactly zero reference with an exactly zero computed field
    /// stays zero.
    #[test]
    fn relative_error_rejects_invalid_inputs_with_infinity(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        let n = 1 + usize::from(bytes.get(48).copied().unwrap_or(0)) % 8;
        let a: Vec<f64> = (0..n).map(|i| sampled(&bytes, i * 2)).collect();
        let b: Vec<f64> = (0..n).map(|i| sampled(&bytes, i * 2 + 1)).collect();

        // Length mismatch.
        prop_assert!(
            relative_error(&a, &b[..n - 1]).is_infinite(),
            "mismatched lengths must be rejected"
        );

        // Non-finite samples on either side.
        let poison = match usize::from(bytes.get(49).copied().unwrap_or(0)) % 3 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            _ => f64::NEG_INFINITY,
        };
        let mut corrupted = a.clone();
        corrupted[0] = poison;
        prop_assert!(
            relative_error(&corrupted, &b).is_infinite(),
            "non-finite computed sample must be rejected"
        );
        let mut corrupted_ref = b.clone();
        corrupted_ref[0] = poison;
        prop_assert!(
            relative_error(&a, &corrupted_ref).is_infinite(),
            "non-finite reference sample must be rejected"
        );

        // Zero-reference rule: an exact zero match stays zero, any
        // deviation is infinite.
        let zeros = vec![0.0_f64; n];
        let zero_reference = relative_error(&a, &zeros);
        if a.iter().all(|&v| v == 0.0) {
            prop_assert_eq!(zero_reference, 0.0, "exact zero match must be zero");
        } else {
            prop_assert!(
                zero_reference.is_infinite(),
                "nonzero computed against a zero reference must be infinite"
            );
        }
        prop_assert_eq!(relative_error(&zeros, &zeros), 0.0);
    }

    /// l2_norm is nonnegative and zero exactly for the zero vector.
    #[test]
    fn l2_norm_is_nonnegative_and_zero_only_for_zero_vectors(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        let n = 1 + usize::from(bytes.get(48).copied().unwrap_or(0)) % 8;
        let a: Vec<f64> = (0..n).map(|i| sampled(&bytes, i * 2)).collect();
        let norm = l2_norm(&a);
        let expected = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        prop_assert!(
            (norm - expected).abs() <= 1e-12 * expected + 1e-14,
            "l2_norm {norm:e} != manual sqrt(sum(x^2)) {expected:e}"
        );
        prop_assert!(norm >= 0.0, "norm must be nonnegative");
        if a.iter().all(|&v| v == 0.0) {
            prop_assert_eq!(norm, 0.0, "zero vector must have zero norm");
        } else {
            prop_assert!(norm > 0.0, "nonzero vector must have positive norm");
        }
        prop_assert_eq!(l2_norm(&vec![0.0_f64; n]), 0.0);
    }
}
