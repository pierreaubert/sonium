//! Deterministic fuzz-corpus replay and adversarial bit-level regression tests.
//!
//! Replays every checked-in seed under `fuzz/corpus/sincos_inputs/` using the
//! same oracle checks as `fuzz/fuzz_targets/sincos_oracle.rs`, and sweeps
//! thousands of adversarial IEEE-754 `f64` and `f32` bit patterns directly
//! inside `cargo test` without requiring `cargo-fuzz` or nightly libFuzzer.

// Rust guideline compliant 2026-10-09

#[path = "fixtures/mpfr_sincos.rs"]
mod mpfr_sincos;

use num_complex::{Complex32, Complex64};
use sonium_fastmath::{
    CODY_WAITE_LIMIT, MID_RANGE_LIMIT, exp_i, exp_i_f32_slice, exp_i_f32_with_derivative_slice,
    exp_i_slice, exp_i_with_derivative_slice, sincos_f32, sincos_f32_slice, sincos_f64,
    sincos_f64_slice, sincos_with_derivatives,
};
use std::path::Path;

/// Minimal deterministic SplitMix64 PRNG for reproducible bit-level fuzzing.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn reference_f64(x: f64) -> (f64, f64, f64) {
    if let Some(vector) = mpfr_sincos::GOLDEN
        .iter()
        .find(|vector| vector.input == x.to_bits())
    {
        return (
            f64::from_bits(vector.sin),
            f64::from_bits(vector.cos),
            vector.max_scaled_ulp * f64::EPSILON,
        );
    }
    let (sin, cos) = x.sin_cos();
    let tol = if x.abs() <= MID_RANGE_LIMIT {
        8.0 * f64::EPSILON
    } else {
        64.0 * f64::EPSILON
    };
    (sin, cos, tol)
}

fn assert_component(actual: f64, expected: f64, tolerance: f64, x: f64, name: &str) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{name}: x={x:?} (bits={:#018x}), got {actual:?}",
            x.to_bits()
        );
        return;
    }
    if x == 0.0 || expected.abs() > tolerance {
        assert_eq!(
            actual.is_sign_negative(),
            expected.is_sign_negative(),
            "{name} sign: x={x:?} (bits={:#018x}), got {actual:?}, expected {expected:?}",
            x.to_bits()
        );
    }
    assert!(
        (actual - expected).abs() <= tolerance,
        "{name}: x={x:?} (bits={:#018x}), got {actual:?}, expected {expected:?}, tol={tolerance:e}",
        x.to_bits()
    );
}

fn check_oracle_f64(x: f64) {
    let (sin, cos) = sincos_f64(x);
    let phasor = exp_i(x);
    let derivative = sincos_with_derivatives(x);
    let (want_sin, want_cos, tolerance) = reference_f64(x);

    for (value, expected, name) in [
        (sin, want_sin, "sin"),
        (cos, want_cos, "cos"),
        (phasor.re, want_cos, "phasor.re"),
        (phasor.im, want_sin, "phasor.im"),
        (derivative.sin, want_sin, "derivative.sin"),
        (derivative.cos, want_cos, "derivative.cos"),
        (derivative.d_sin, want_cos, "derivative.d_sin"),
        (derivative.d_cos, -want_sin, "derivative.d_cos"),
    ] {
        assert_component(value, expected, tolerance, x, name);
    }

    if x.is_finite() {
        assert!(
            (sin.mul_add(sin, cos * cos) - 1.0).abs() <= 8.0e-14,
            "Pythagorean identity failed at x={x:?} (bits={:#018x})",
            x.to_bits()
        );
    }

    let rounded = x as f32;
    check_oracle_f32(rounded);
}

fn check_oracle_f32(x: f32) {
    let (sin, cos) = sincos_f32(x);
    let (want_sin_f64, want_cos_f64, _) = reference_f64(f64::from(x));
    let want_sin = want_sin_f64 as f32;
    let want_cos = want_cos_f64 as f32;
    let tolerance = 2.0 * f64::from(f32::EPSILON);

    assert_component(
        f64::from(sin),
        f64::from(want_sin),
        tolerance,
        f64::from(x),
        "f32 sin",
    );
    assert_component(
        f64::from(cos),
        f64::from(want_cos),
        tolerance,
        f64::from(x),
        "f32 cos",
    );

    if x.is_finite() {
        assert!(
            (sin.mul_add(sin, cos * cos) - 1.0).abs() <= 4.0 * f32::EPSILON,
            "f32 Pythagorean identity failed at x={x:?} (bits={:#010x})",
            x.to_bits()
        );
    }
}

fn offset_ulps_f64(base: f64, delta: i64) -> f64 {
    let mut x = base;
    if delta >= 0 {
        for _ in 0..delta {
            x = x.next_up();
        }
    } else {
        for _ in 0..(-delta) {
            x = x.next_down();
        }
    }
    x
}

fn offset_ulps_f32(base: f32, delta: i32) -> f32 {
    let mut x = base;
    if delta >= 0 {
        for _ in 0..delta {
            x = x.next_up();
        }
    } else {
        for _ in 0..(-delta) {
            x = x.next_down();
        }
    }
    x
}

#[test]
fn replay_checked_in_fuzz_corpus() {
    let corpus_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus/sincos_inputs");
    assert!(
        corpus_dir.is_dir(),
        "expected fuzz corpus directory at {}",
        corpus_dir.display()
    );

    let mut entries: Vec<_> = std::fs::read_dir(&corpus_dir)
        .expect("read fuzz corpus directory")
        .map(|entry| entry.expect("valid dir entry").path())
        .filter(|path| path.is_file())
        .collect();
    entries.sort();
    assert!(
        !entries.is_empty(),
        "fuzz corpus directory {} must contain at least one seed",
        corpus_dir.display()
    );

    let mut total_lanes = 0usize;
    for path in entries {
        let data = std::fs::read(&path).expect("read corpus seed");
        for &chunk in data.as_chunks::<8>().0.iter().take(64) {
            let x = f64::from_le_bytes(chunk);
            check_oracle_f64(x);
            total_lanes += 1;
        }
    }
    assert!(total_lanes > 0, "corpus replay must exercise at least one lane");
}

#[test]
fn adversarial_f64_bit_patterns_and_boundaries() {
    let mut cases = vec![
        // Signed zeros & subnormals
        0.0_f64,
        -0.0_f64,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(2),
        -f64::from_bits(2),
        1.0e-320_f64,
        -1.0e-320_f64,
        f64::MIN_POSITIVE.next_down(),
        -f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        // Extreme Payne-Hanek exponents
        1.0e10,
        -1.0e10,
        1.0e20,
        -1.0e20,
        1.0e50,
        -1.0e50,
        1.0e100,
        -1.0e100,
        1.0e200,
        -1.0e200,
        1.0e300,
        -1.0e300,
        f64::MAX,
        -f64::MAX,
        // High-cancellation powers of two
        2.0_f64.powi(22),
        -2.0_f64.powi(22),
        2.0_f64.powi(50),
        -2.0_f64.powi(50),
        2.0_f64.powi(100),
        2.0_f64.powi(500),
        2.0_f64.powi(1023),
        // Infinities and quiet/signaling NaN bit patterns
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0000), // canonical qNaN
        f64::from_bits(0x7ff8_0000_0000_0001), // qNaN with payload
        f64::from_bits(0xfff8_0000_0000_dead), // negative qNaN with payload
        f64::from_bits(0x7ff0_0000_0000_0001), // signaling NaN
        f64::from_bits(0xfff0_0000_0000_0001), // negative signaling NaN
        f64::from_bits(0xffff_ffff_ffff_ffff), // all-ones NaN
    ];

    // Cody-Waite and mid-range crossover boundaries (+/- 16 ULPs)
    for &boundary in &[
        CODY_WAITE_LIMIT,
        -CODY_WAITE_LIMIT,
        MID_RANGE_LIMIT,
        -MID_RANGE_LIMIT,
    ] {
        for delta in -16_i64..=16_i64 {
            cases.push(offset_ulps_f64(boundary, delta));
        }
    }

    // Multiples of pi/2 +/- 0..8 ULPs across small, Cody-Waite, and mid-range scales
    let multiples = [
        -63_661_977_i64,
        -100_000,
        -637,
        -636,
        -16,
        -4,
        -3,
        -2,
        -1,
        1,
        2,
        3,
        4,
        16,
        636,
        637,
        100_000,
        63_661_977,
    ];
    for &k in &multiples {
        let base = k as f64 * std::f64::consts::FRAC_PI_2;
        for delta in -8_i64..=8_i64 {
            cases.push(offset_ulps_f64(base, delta));
        }
    }

    // 4,096 deterministic random IEEE-754 f64 bit patterns
    let mut rng = SplitMix64(0xfa57_dead_beef_c0de);
    for _ in 0..4096 {
        cases.push(f64::from_bits(rng.next_u64()));
    }

    for &x in &cases {
        check_oracle_f64(x);
    }
}

#[test]
fn adversarial_f32_bit_patterns_and_boundaries() {
    let mut cases = vec![
        0.0_f32,
        -0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.0e-42_f32,
        -1.0e-42_f32,
        f32::MIN_POSITIVE.next_down(),
        -f32::MIN_POSITIVE.next_down(),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        // Large arguments where f32 ULP > 2*pi (ULP >= 8 starts at 2^26 = 67_108_864)
        2.0_f32.powi(26),
        -2.0_f32.powi(26),
        2.0_f32.powi(30),
        -2.0_f32.powi(30),
        1.0e10_f32,
        -1.0e10_f32,
        1.0e20_f32,
        -1.0e20_f32,
        1.0e38_f32,
        -1.0e38_f32,
        f32::MAX,
        -f32::MAX,
        // Specials including quiet & signaling NaN payloads
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0000), // canonical qNaN
        f32::from_bits(0x7fc0_1234), // qNaN with payload
        f32::from_bits(0xffc0_beef), // negative qNaN
        f32::from_bits(0x7f80_0001), // signaling NaN
        f32::from_bits(0xff80_0001), // negative signaling NaN
        f32::from_bits(0xffff_ffff), // all-ones NaN
    ];

    for &boundary in &[1000.0_f32, -1000.0_f32] {
        for delta in -16_i32..=16_i32 {
            cases.push(offset_ulps_f32(boundary, delta));
        }
    }

    for &k in &[-637_i32, -636, -16, -3, -2, -1, 1, 2, 3, 16, 636, 637] {
        let base = k as f32 * std::f32::consts::FRAC_PI_2;
        for delta in -8_i32..=8_i32 {
            cases.push(offset_ulps_f32(base, delta));
        }
    }

    let mut rng = SplitMix64(0x3232_cafe_babe_1234);
    for _ in 0..4096 {
        cases.push(f32::from_bits(rng.next_u64() as u32));
    }

    for &x in &cases {
        check_oracle_f32(x);
    }
}

#[test]
fn adversarial_mixed_slice_tail_lengths() {
    let pool_f64 = [
        -0.0_f64,
        0.5,
        f64::NAN,
        1.0e-320,
        CODY_WAITE_LIMIT,
        CODY_WAITE_LIMIT.next_up(),
        f64::INFINITY,
        -1.0e20,
        std::f64::consts::FRAC_PI_2,
        -std::f64::consts::FRAC_PI_2,
        MID_RANGE_LIMIT,
        MID_RANGE_LIMIT.next_up(),
        f64::NEG_INFINITY,
        f64::MAX,
        -f64::MAX,
        f64::from_bits(0x7ff0_0000_0000_0001),
        -0.75,
    ];
    let pool_f32 = [
        -0.0_f32,
        0.5,
        f32::NAN,
        1.0e-42,
        1000.0,
        1000.0_f32.next_up(),
        f32::INFINITY,
        -1.0e20,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        2.0_f32.powi(27),
        -2.0_f32.powi(27),
        f32::NEG_INFINITY,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(0x7f80_0001),
        -0.75,
    ];

    for &len in &[0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        let in64 = &pool_f64[..len];
        let mut s64 = vec![0.0_f64; len];
        let mut c64 = vec![0.0_f64; len];
        let mut z64 = vec![Complex64::default(); len];
        let mut d64 = vec![Complex64::default(); len];
        sincos_f64_slice(in64, &mut s64, &mut c64);
        exp_i_slice(in64, &mut z64);
        exp_i_with_derivative_slice(in64, &mut z64, &mut d64);

        for (i, &x) in in64.iter().enumerate() {
            let (ws, wc) = sincos_f64(x);
            if ws.is_nan() {
                assert!(s64[i].is_nan() && c64[i].is_nan());
                assert!(z64[i].re.is_nan() && z64[i].im.is_nan());
                assert!(d64[i].re.is_nan() && d64[i].im.is_nan());
            } else {
                assert!((s64[i] - ws).abs() <= 8.0 * f64::EPSILON);
                assert!((c64[i] - wc).abs() <= 8.0 * f64::EPSILON);
                assert_eq!(z64[i].re.to_bits(), c64[i].to_bits());
                assert_eq!(z64[i].im.to_bits(), s64[i].to_bits());
                assert_eq!(d64[i].re.to_bits(), (-s64[i]).to_bits());
                assert_eq!(d64[i].im.to_bits(), c64[i].to_bits());
            }
        }

        let in32 = &pool_f32[..len];
        let mut s32 = vec![0.0_f32; len];
        let mut c32 = vec![0.0_f32; len];
        let mut z32 = vec![Complex32::default(); len];
        let mut d32 = vec![Complex32::default(); len];
        sincos_f32_slice(in32, &mut s32, &mut c32);
        exp_i_f32_slice(in32, &mut z32);
        exp_i_f32_with_derivative_slice(in32, &mut z32, &mut d32);

        for (i, &x) in in32.iter().enumerate() {
            let (ws, wc) = sincos_f32(x);
            if ws.is_nan() {
                assert!(s32[i].is_nan() && c32[i].is_nan());
                assert!(z32[i].re.is_nan() && z32[i].im.is_nan());
                assert!(d32[i].re.is_nan() && d32[i].im.is_nan());
            } else {
                assert!((s32[i] - ws).abs() <= 4.0 * f32::EPSILON);
                assert!((c32[i] - wc).abs() <= 4.0 * f32::EPSILON);
                assert_eq!(z32[i].re.to_bits(), c32[i].to_bits());
                assert_eq!(z32[i].im.to_bits(), s32[i].to_bits());
                assert_eq!(d32[i].re.to_bits(), (-s32[i]).to_bits());
                assert_eq!(d32[i].im.to_bits(), c32[i].to_bits());
            }
        }
    }
}
