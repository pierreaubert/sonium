//! Phase 3 stateful + differential proptests for `sonium-fft`
//! (20261217-testing.md §3, Phase 3).
//!
//! A single shared `FftPlanner` is driven through a generated sequence of
//! (size, direction, data) steps. Every step must agree with a fresh
//! planner and with the naive-DFT oracle, proving planner/plan reuse
//! carries no hidden state between sizes or directions.

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_fft::{FftDirection, FftPlanner};
use std::f64::consts::TAU;

fn direct_dft(input: &[Complex64], direction: FftDirection) -> Vec<Complex64> {
    let n = input.len();
    let sign = match direction {
        FftDirection::Forward => -1.0,
        FftDirection::Inverse => 1.0,
    };
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .map(|(j, value)| {
                    let angle = sign * TAU * ((j * k) % n) as f64 / n as f64;
                    value * Complex64::from_polar(1.0, angle)
                })
                .sum()
        })
        .collect()
}

fn step_strategy() -> impl Strategy<Value = (usize, bool, Vec<Complex64>)> {
    prop::sample::select(vec![1_usize, 2, 3, 4, 5, 7, 8, 13, 16, 17, 32, 97])
        .prop_flat_map(|n| {
            (
                Just(n),
                any::<bool>(),
                prop::collection::vec(
                    (-10.0_f64..10.0, -10.0_f64..10.0)
                        .prop_map(|(re, im)| Complex64::new(re, im)),
                    n,
                ),
            )
        })
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(128))]

    /// Shared planner over an interleaved size/direction sequence equals
    /// a fresh planner per step, and both equal the DFT oracle.
    #[test]
    fn shared_planner_sequence_matches_fresh_and_oracle(
        steps in prop::collection::vec(step_strategy(), 1..=6usize),
    ) {
        let shared = FftPlanner::<f64>::new();
        for (n, forward, data) in &steps {
            let direction = if *forward {
                FftDirection::Forward
            } else {
                FftDirection::Inverse
            };
            let mut via_shared = data.clone();
            shared.plan(*n, direction).process(&mut via_shared);

            let fresh = FftPlanner::<f64>::new();
            let mut via_fresh = data.clone();
            fresh.plan(*n, direction).process(&mut via_fresh);

            let oracle = direct_dft(data, direction);
            let tol = 1e-9 * (*n as f64).sqrt().max(1.0);
            for i in 0..*n {
                prop_assert!(
                    (via_shared[i] - via_fresh[i]).norm() <= tol,
                    "shared vs fresh differ at n={n} i={i}"
                );
                prop_assert!(
                    (via_shared[i] - oracle[i]).norm()
                        <= tol * (1.0 + oracle[i].norm()),
                    "shared vs oracle differ at n={n} i={i}"
                );
            }
        }
    }

    /// One plan object reused for many buffers of its size is stable:
    /// processing the same input twice yields identical output, and a
    /// forward/inverse pair on the shared planner round-trips.
    #[test]
    fn plan_reuse_is_deterministic_and_round_trips(
        (n, data) in prop::sample::select(vec![4_usize, 8, 13, 16, 31, 64])
            .prop_flat_map(|n| {
                (
                    Just(n),
                    prop::collection::vec(
                        (-10.0_f64..10.0, -10.0_f64..10.0)
                            .prop_map(|(re, im)| Complex64::new(re, im)),
                        n,
                    ),
                )
            }),
        repeats in 1_usize..=4_usize,
    ) {
        let planner = FftPlanner::<f64>::new();
        let forward = planner.plan(n, FftDirection::Forward);
        let inverse = planner.plan(n, FftDirection::Inverse);
        let mut first: Option<Vec<Complex64>> = None;
        for _ in 0..repeats {
            let mut buffer = data.clone();
            forward.process(&mut buffer);
            if let Some(previous) = &first {
                prop_assert_eq!(&buffer, previous, "reused plan is nondeterministic");
            }
            let mut recovered = buffer.clone();
            inverse.process(&mut recovered);
            for (actual, expected) in recovered.iter().zip(data.iter()) {
                prop_assert!(
                    (actual / n as f64 - expected).norm() <= 1e-9,
                    "round-trip failed at n={n}"
                );
            }
            first = Some(buffer);
        }
    }
}
