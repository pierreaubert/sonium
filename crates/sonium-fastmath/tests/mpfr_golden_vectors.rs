//! Checked-in MPFR 4.2.2 (256-bit) sine/cosine references.
//!
//! Inputs and outputs are stored as IEEE-754 bit patterns so the test does
//! not depend on decimal-parser spelling or on the host C library.  The
//! boundary triplets include both exact floating-point neighbours of the
//! reduction points and the Cody–Waite cutover probes.

use sonium_fastmath::{sincos_f32, sincos_scalar};

#[path = "fixtures/mpfr_sincos.rs"]
mod mpfr_sincos;
use mpfr_sincos::{GOLDEN, Golden};

fn scaled_ulp_distance(actual: f64, expected: f64) -> f64 {
    if actual == expected {
        return 0.0;
    }
    if !actual.is_finite() || !expected.is_finite() {
        return f64::INFINITY;
    }
    (actual - expected).abs() / f64::EPSILON
}

fn assert_golden_output(index: usize, vector: Golden, actual_sin: f64, actual_cos: f64) {
    let expected_sin = f64::from_bits(vector.sin);
    let expected_cos = f64::from_bits(vector.cos);
    assert_eq!(
        actual_sin.is_sign_negative(),
        expected_sin.is_sign_negative(),
        "sine sign at vector {index}"
    );
    assert_eq!(
        actual_cos.is_sign_negative(),
        expected_cos.is_sign_negative(),
        "cosine sign at vector {index}"
    );
    let sin_error = scaled_ulp_distance(actual_sin, expected_sin);
    let cos_error = scaled_ulp_distance(actual_cos, expected_cos);
    assert!(
        sin_error <= vector.max_scaled_ulp,
        "MPFR sine vector {index}: {sin_error} > {}",
        vector.max_scaled_ulp
    );
    assert!(
        cos_error <= vector.max_scaled_ulp,
        "MPFR cosine vector {index}: {cos_error} > {}",
        vector.max_scaled_ulp
    );
}

#[test]
fn mpfr_vectors_preserve_specials_boundaries_and_huge_quadrants() {
    for (index, &vector) in GOLDEN.iter().enumerate() {
        let input = f64::from_bits(vector.input);
        let (sin, cos) = sincos_scalar(input);
        assert_golden_output(index, vector, sin, cos);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_matches_checked_in_mpfr_vectors() {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        if std::env::var_os("SONIUM_FASTMATH_REQUIRE_AVX2").is_some() {
            panic!("SONIUM_FASTMATH_REQUIRE_AVX2=1 but the runner lacks AVX2+FMA");
        }
        return;
    }
    use sonium_fastmath::avx2::sincos_f64x4;
    use std::arch::x86_64::*;

    for (base, chunk) in GOLDEN.chunks(4).enumerate() {
        let mut input = [0.0_f64; 4];
        for (lane, vector) in chunk.iter().enumerate() {
            input[lane] = f64::from_bits(vector.input);
        }
        let fill = input[0];
        for value in &mut input[chunk.len()..] {
            *value = fill;
        }
        // SAFETY: the feature checks above establish AVX2 + FMA support.
        let vector = unsafe { _mm256_loadu_pd(input.as_ptr()) };
        // SAFETY: the feature checks above establish AVX2 + FMA support.
        let (sin, cos) = unsafe { sincos_f64x4(vector) };
        let mut sins = [0.0; 4];
        let mut coss = [0.0; 4];
        // SAFETY: the output arrays have four f64 lanes.
        unsafe {
            _mm256_storeu_pd(sins.as_mut_ptr(), sin);
            _mm256_storeu_pd(coss.as_mut_ptr(), cos);
        }
        for lane in 0..chunk.len() {
            assert_golden_output(base * 4 + lane, chunk[lane], sins[lane], coss[lane]);
        }
    }
}

/// The f32 AVX2 kernel widens each lane and narrows exactly once. Exercise it
/// with the same deterministic MPFR corpus (rounded to f32 input semantics)
/// and require bit-for-bit agreement with the public scalar f32 path. The
/// f64 vectors remain the high-precision oracle; this test additionally
/// catches f32 lane packing, narrowing, signed-zero, and non-finite handling.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_f32_matches_scalar_on_the_mpfr_corpus() {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        if std::env::var_os("SONIUM_FASTMATH_REQUIRE_AVX2").is_some() {
            panic!("SONIUM_FASTMATH_REQUIRE_AVX2=1 but the runner lacks AVX2+FMA");
        }
        return;
    }
    use sonium_fastmath::avx2::sincos_f32x8;
    use std::arch::x86_64::*;

    let values: Vec<f32> = GOLDEN
        .iter()
        .map(|vector| f64::from_bits(vector.input) as f32)
        .chain([
            -0.0_f32,
            0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ])
        .collect();
    for chunk in values.chunks(8) {
        let mut input = [0.0_f32; 8];
        input[..chunk.len()].copy_from_slice(chunk);
        let fill = input[0];
        for value in &mut input[chunk.len()..] {
            *value = fill;
        }
        // SAFETY: the feature checks above establish AVX2 + FMA support.
        let vector = unsafe { _mm256_loadu_ps(input.as_ptr()) };
        // SAFETY: the feature checks above establish AVX2 + FMA support.
        let (sin, cos) = unsafe { sincos_f32x8(vector) };
        let mut sins = [0.0_f32; 8];
        let mut coss = [0.0_f32; 8];
        // SAFETY: the output arrays have eight f32 lanes.
        unsafe {
            _mm256_storeu_ps(sins.as_mut_ptr(), sin);
            _mm256_storeu_ps(coss.as_mut_ptr(), cos);
        }
        for lane in 0..chunk.len() {
            let (want_sin, want_cos) = sincos_f32(chunk[lane]);
            if want_sin.is_nan() {
                assert!(sins[lane].is_nan() && coss[lane].is_nan());
            } else {
                assert_eq!(sins[lane].to_bits(), want_sin.to_bits(), "sin lane {lane}");
                assert_eq!(coss[lane].to_bits(), want_cos.to_bits(), "cos lane {lane}");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_matches_checked_in_mpfr_vectors_when_required_hardware_is_present() {
    if !std::is_x86_feature_detected!("avx512f") {
        if std::env::var_os("SONIUM_FASTMATH_REQUIRE_AVX512").is_some() {
            panic!("SONIUM_FASTMATH_REQUIRE_AVX512=1 but the runner lacks AVX-512F");
        }
        return;
    }
    use sonium_fastmath::avx512::sincos_f64x8;
    use std::arch::x86_64::*;

    for (base, chunk) in GOLDEN.chunks(8).enumerate() {
        let mut input = [0.0_f64; 8];
        for (lane, vector) in chunk.iter().enumerate() {
            input[lane] = f64::from_bits(vector.input);
        }
        let fill = input[0];
        for value in &mut input[chunk.len()..] {
            *value = fill;
        }
        // SAFETY: the feature check above establishes AVX-512F support.
        let vector = unsafe { _mm512_loadu_pd(input.as_ptr()) };
        // SAFETY: the feature check above establishes AVX-512F support.
        let (sin, cos) = unsafe { sincos_f64x8(vector) };
        let mut sins = [0.0; 8];
        let mut coss = [0.0; 8];
        // SAFETY: the output arrays have eight f64 lanes.
        unsafe {
            _mm512_storeu_pd(sins.as_mut_ptr(), sin);
            _mm512_storeu_pd(coss.as_mut_ptr(), cos);
        }
        for lane in 0..chunk.len() {
            assert_golden_output(base * 8 + lane, chunk[lane], sins[lane], coss[lane]);
        }
    }
}

#[test]
fn pressure_error_stays_bounded_at_a_two_path_null() {
    use sonium_fastmath::sincos_f64_slice;

    // Summed at 100 decimal digits with mpmath using the exact binary64
    // inputs. The second pair cancels a Payne–Hanek lane against a fast lane.
    let cases = [
        (
            [1024.0, 1027.141_592_654_589_9],
            [-1.585_480_170_690_025_8e-10, -9.874_447_814_795_263e-10],
        ),
        (
            [1e20, 2.440_240_495_875_448],
            [-6.453_448_858_317_166e-13, -7.640_812_264_801_294e-13],
        ),
    ];
    for (phase, expected) in cases {
        // Fill eight lanes so the first pair is evaluated through SIMD on every
        // supported native f64 backend.
        let input = [phase[0], phase[1], 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let mut sin = [0.0; 8];
        let mut cos = [0.0; 8];
        sincos_f64_slice(&input, &mut sin, &mut cos);
        let re_error = cos[0] + cos[1] - expected[0];
        let im_error = sin[0] + sin[1] - expected[1];
        assert!(
            re_error.hypot(im_error) <= 8.0 * f64::EPSILON,
            "absolute complex pressure error exceeds budget for {phase:?}: {re_error:e} + i{im_error:e}"
        );
    }
}

#[test]
fn report_signed_ulp_by_phase_regime_and_quadrant() {
    use sonium_fastmath::{CODY_WAITE_LIMIT, MID_RANGE_LIMIT, selected_backend, sincos_f64_slice};
    use std::collections::BTreeMap;

    // The sign of ordered_float_bits(actual) - ordered_float_bits(expected)
    // identifies which side of the reference the implementation rounded to.
    fn ordered_float_bits(value: f64) -> i128 {
        let bits = value.to_bits();
        let ordered = if value.is_sign_negative() {
            !bits
        } else {
            bits | (1 << 63)
        };
        i128::from(ordered)
    }

    let input: Vec<_> = GOLDEN
        .iter()
        .map(|vector| f64::from_bits(vector.input))
        .collect();
    let mut sin = vec![0.0; input.len()];
    let mut cos = vec![0.0; input.len()];
    sincos_f64_slice(&input, &mut sin, &mut cos);

    let mut bins = BTreeMap::new();
    for (index, &vector) in GOLDEN.iter().enumerate() {
        assert_golden_output(index, vector, sin[index], cos[index]);
        let magnitude = input[index].abs();
        let regime = if magnitude <= CODY_WAITE_LIMIT {
            "fast"
        } else if magnitude <= MID_RANGE_LIMIT {
            "mid"
        } else {
            "payne_hanek"
        };
        let expected_sin = f64::from_bits(vector.sin);
        let expected_cos = f64::from_bits(vector.cos);
        let quadrant = match (
            expected_sin.is_sign_negative(),
            expected_cos.is_sign_negative(),
        ) {
            (false, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
            (true, false) => 4,
        };
        let (count, worst_sin, worst_cos) = bins
            .entry((regime, quadrant))
            .or_insert((0, 0_i128, 0_i128));
        *count += 1;
        for (actual, expected, worst) in [
            (sin[index], expected_sin, worst_sin),
            (cos[index], expected_cos, worst_cos),
        ] {
            let signed_error = ordered_float_bits(actual) - ordered_float_bits(expected);
            if signed_error.abs() > worst.abs() {
                *worst = signed_error;
            }
        }
    }

    for ((regime, quadrant), (count, sin_ulp, cos_ulp)) in bins {
        println!(
            "{} {regime} quadrant={quadrant} count={count} sine_ulp={sin_ulp:+} cosine_ulp={cos_ulp:+}",
            selected_backend().as_str()
        );
    }
}
