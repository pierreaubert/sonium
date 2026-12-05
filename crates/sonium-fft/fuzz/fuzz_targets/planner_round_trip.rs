#![no_main]

use libfuzzer_sys::fuzz_target;
use num_complex::Complex64;
use sonium_fft::FftPlanner;
use std::f64::consts::TAU;
use std::sync::Arc;

mod forward_oracle;
use forward_oracle::{assert_close, assert_forward};

fuzz_target!(|bytes: &[u8]| {
    let [selector, payload @ ..] = bytes else {
        return;
    };
    if payload.is_empty() {
        return;
    }

    let n = 1 + usize::from(*selector);
    let input: Vec<_> = (0..n)
        .map(|index| {
            let component = |offset| f64::from(payload[offset % payload.len()]) / 127.5 - 1.0;
            Complex64::new(component(2 * index), component(2 * index + 1))
        })
        .collect();

    let planner = FftPlanner::<f64>::new();
    let forward = planner.try_plan_forward(n).expect("bounded length");
    let inverse = planner.try_plan_inverse(n).expect("bounded length");
    let cached = planner.try_plan_forward(n).expect("cached plan");
    assert!(Arc::ptr_eq(&cached, &forward));

    let fresh = FftPlanner::<f64>::new()
        .try_plan_forward(n)
        .expect("fresh plan");
    let mut single = input.clone();
    fresh.try_process(&mut single).expect("single spectrum");
    assert_forward(&input, &single);

    let index = n - 1;
    let impulse = Complex64::new(0.75, -0.25);
    let mut batch = vec![Complex64::ZERO; 2 * n];
    batch[..n].copy_from_slice(&input);
    batch[n + index] = impulse;
    let mut scratch = vec![Complex64::ZERO; forward.scratch_len().max(inverse.scratch_len())];
    forward
        .try_process_with_scratch(&mut batch, &mut scratch)
        .expect("batch with a distinct neighbor");
    for (k, (&actual, &neighbor)) in batch[..n].iter().zip(&batch[n..]).enumerate() {
        assert_close(actual, single[k], n);
        let angle = -TAU * ((index * k) % n) as f64 / n as f64;
        assert_close(neighbor, Complex64::from_polar(1.0, angle) * impulse, n);
    }

    // Reuse the cached forward plan after a batch with different neighbors.
    let mut reused = input.clone();
    cached
        .try_process_with_scratch(&mut reused, &mut scratch)
        .expect("reused plan and scratch");
    for (&actual, &expected) in reused.iter().zip(&single) {
        assert_close(actual, expected, n);
    }

    inverse
        .try_process_with_scratch(&mut batch, &mut scratch)
        .expect("unnormalized inverse");
    for (actual, &expected) in batch[..n].iter().zip(&input) {
        assert_close(*actual / n as f64, expected, n);
    }
    for (j, actual) in batch[n..].iter().enumerate() {
        let expected = if j == index { impulse } else { Complex64::ZERO };
        assert_close(*actual / n as f64, expected, n);
    }
});
