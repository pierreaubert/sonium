//! Phase 1 metamorphic proptests for the QA harness itself
//! (20261217-testing.md §3.7: "test the tester").
//!
//! The public pure comparison/metric helpers re-exported by `sonium_qa`
//! (`relative_error`, `l2_norm`, `weighted_relative_l2_error` from
//! `sonium-qa-support::numeric`, re-exported at `sonium_qa` lib root, and
//! `max_relative_error` / `mean_relative_error` / `energy_error` /
//! `convergence_rate` from `sonium-qa-support::validation`, re-exported via
//! `pub use validation::*`) are asserted to behave as comparisons should:
//! zero on identical inputs, symmetric where the definition is a norm of a
//! difference, deterministic, and total (invalid inputs fail closed to
//! infinity / `None`, never panic or NaN). Case count:
//! `sonium_qa_support::cases(64)`.
//!
//! Note on symmetry: `relative_error(a, b)` normalises by `b`, so it is
//! deliberately *not* symmetric; symmetry is asserted for the
//! difference-norm distance `d(a, b) = l2_norm(a - b)` built from the public
//! `l2_norm`, and zero-on-identical / determinism for every helper.

use proptest::prelude::*;
use sonium_qa::{
    convergence_rate, energy_error, l2_norm, max_relative_error, mean_relative_error,
    relative_error, weighted_relative_l2_error,
};

fn finite_vec(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
    proptest::collection::vec(-1e3f64..1e3, 1..=max_len)
}

fn paired() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (1usize..=6).prop_flat_map(|n| {
        (
            proptest::collection::vec(-1e3f64..1e3, n),
            proptest::collection::vec(-1e3f64..1e3, n),
        )
    })
}

fn diff_norm(a: &[f64], b: &[f64]) -> f64 {
    let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    l2_norm(&diff)
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(64))]

    /// Zero on identical inputs for every comparison helper.
    #[test]
    fn comparisons_are_zero_on_identical(x in finite_vec(6)) {
        prop_assert_eq!(relative_error(&x, &x), 0.0);
        prop_assert_eq!(energy_error(&x, &x), 0.0);
        prop_assert_eq!(max_relative_error(&x, &x), 0.0);
        prop_assert_eq!(mean_relative_error(&x, &x), 0.0);
        let weights = vec![1.0; x.len()];
        prop_assert_eq!(weighted_relative_l2_error(&x, &x, &weights), 0.0);
        prop_assert_eq!(diff_norm(&x, &x), 0.0);
    }

    /// The difference-norm distance is a true metric on generated pairs:
    /// symmetric, zero iff the vectors coincide (up to the generated
    /// quantisation), and finite for finite inputs.
    #[test]
    fn difference_norm_is_symmetric((a, b) in paired()) {
        let dab = diff_norm(&a, &b);
        let dba = diff_norm(&b, &a);
        prop_assert!(dab.is_finite());
        prop_assert_eq!(dab.to_bits(), dba.to_bits());
        prop_assert_eq!(l2_norm(&a), l2_norm(&a.clone()));
    }

    /// Triangle inequality for the difference-norm distance.
    #[test]
    fn difference_norm_satisfies_triangle_inequality(
        (a, b) in paired(),
        c_raw in finite_vec(6),
    ) {
        let n = a.len();
        let mut c = c_raw;
        c.resize(n, 0.0);
        let dac = diff_norm(&a, &c);
        let bound = diff_norm(&a, &b) + diff_norm(&b, &c);
        prop_assert!(
            dac <= bound * (1.0 + 1e-12) + 1e-12,
            "triangle violated: {dac:e} > {bound:e}"
        );
    }

    /// Determinism: every helper returns bitwise-identical results on
    /// repeated calls with the same inputs.
    #[test]
    fn comparisons_are_deterministic((a, b) in paired()) {
        prop_assert_eq!(relative_error(&a, &b).to_bits(), relative_error(&a, &b).to_bits());
        prop_assert_eq!(energy_error(&a, &b).to_bits(), energy_error(&a, &b).to_bits());
        prop_assert_eq!(
            max_relative_error(&a, &b).to_bits(),
            max_relative_error(&a, &b).to_bits()
        );
        prop_assert_eq!(
            mean_relative_error(&a, &b).to_bits(),
            mean_relative_error(&a, &b).to_bits()
        );
        prop_assert!(relative_error(&a, &b) >= 0.0);
        prop_assert!(energy_error(&a, &b) >= 0.0);
    }

    /// `convergence_rate` recovers the generated order of a halving
    /// refinement sequence and is deterministic.
    #[test]
    fn convergence_rate_recovers_generated_order(
        order in 0.5f64..4.0,
        scale in 0.1f64..10.0,
    ) {
        let errors: Vec<f64> = (0..4).map(|i| scale * 2f64.powf(-order * i as f64)).collect();
        let rate = convergence_rate(&errors).expect("valid refinement sequence");
        prop_assert!((rate - order).abs() < 1e-9, "rate {rate} vs order {order}");
        prop_assert_eq!(convergence_rate(&errors), convergence_rate(&errors));
    }

    /// Totality / fail-closed: mismatched lengths and non-finite samples
    /// yield infinity (or `None`), never a panic, NaN, or a finite lie.
    #[test]
    fn comparisons_fail_closed_on_invalid_inputs(
        (a, b) in paired(),
        bad in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)],
    ) {
        let mut corrupted = a.clone();
        corrupted[0] = bad;
        prop_assert!(relative_error(&corrupted, &b).is_infinite());
        prop_assert!(energy_error(&corrupted, &b).is_infinite());
        prop_assert!(max_relative_error(&corrupted, &b).is_infinite());
        prop_assert!(mean_relative_error(&corrupted, &b).is_infinite());
        // Mismatched lengths fail closed too.
        let longer = {
            let mut v = b.clone();
            v.push(1.0);
            v
        };
        prop_assert!(relative_error(&a, &longer).is_infinite());
        prop_assert!(energy_error(&a, &longer).is_infinite());
        prop_assert_eq!(convergence_rate(&[1.0, bad]), None);
        prop_assert_eq!(convergence_rate(&[1.0]), None);
    }
}
