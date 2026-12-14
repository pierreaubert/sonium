//! Metamorphic property-based tests for `sonium-fastmath`.
//!
//! Uses `proptest` to verify algebraic identities, parity, angle addition,
//! double-angle, quarter-turn shift, derivative consistency, reference-profile
//! ULP agreement, and scalar-vs-SIMD slice parity across all IEEE-754
//! magnitude regimes for both `f64` and `f32`.

// Rust guideline compliant 2026-10-09

use num_complex::{Complex32, Complex64};
use proptest::prelude::*;
use sonium_fastmath::{
    AccuracyProfile, CODY_WAITE_LIMIT, MID_RANGE_LIMIT, exp_i, exp_i_f32, exp_i_f32_slice,
    exp_i_f32_with_derivative_slice, exp_i_f32_with_profile, exp_i_slice, exp_i_with_derivative,
    exp_i_with_derivative_profile, exp_i_with_derivative_slice,
    exp_i_with_derivative_slice_with_profile, exp_i_with_profile, sincos_f32, sincos_f32_slice,
    sincos_f32_with_derivatives, sincos_f64, sincos_f64_slice, sincos_with_derivatives,
    sincos_with_profile,
};

/// Offset a finite `f64` by `delta` ULPs in IEEE-754 order.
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

/// Offset a finite `f32` by `delta` ULPs in IEEE-754 order.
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

/// Strategy generating finite `f64` values across every magnitude regime:
/// signed zeros, subnormals, tiny normals, small/ordinary, Cody-Waite fast
/// path, transition boundaries (`±1e3`, `±1e8`), mid-range, Payne-Hanek up to
/// `1e300` / `f64::MAX`, and near-multiples of `pi/2`.
fn finite_f64_all_regimes() -> impl Strategy<Value = f64> {
    let signed_zero = prop_oneof![Just(0.0_f64), Just(-0.0_f64)];
    let subnormal = (any::<bool>(), 1_u64..(1_u64 << 52)).prop_map(|(neg, mant)| {
        let sign = if neg { 1_u64 << 63 } else { 0 };
        f64::from_bits(sign | mant)
    });
    let tiny = (any::<bool>(), -308.0_f64..-12.0_f64).prop_map(|(neg, exp)| {
        let v = 10.0_f64.powf(exp);
        if neg { -v } else { v }
    });
    let small = -10.0_f64..=10.0_f64;
    let cody_waite = -CODY_WAITE_LIMIT..=CODY_WAITE_LIMIT;
    let boundaries = (
        prop_oneof![
            Just(CODY_WAITE_LIMIT),
            Just(-CODY_WAITE_LIMIT),
            Just(MID_RANGE_LIMIT),
            Just(-MID_RANGE_LIMIT),
        ],
        -32_i64..=32_i64,
    )
        .prop_map(|(base, delta)| offset_ulps_f64(base, delta));
    let mid_range = (any::<bool>(), 3.0_f64..=8.0_f64).prop_map(|(neg, exp)| {
        let v = 10.0_f64.powf(exp).clamp(CODY_WAITE_LIMIT, MID_RANGE_LIMIT);
        if neg { -v } else { v }
    });
    let payne_hanek = (any::<bool>(), 8.0_f64..=300.0_f64).prop_map(|(neg, exp)| {
        let v = 10.0_f64.powf(exp);
        if neg { -v } else { v }
    });
    let near_pi_over_2 = (
        prop_oneof![-64_i64..=64_i64, -640_i64..=640_i64, -100_000_i64..=100_000_i64],
        -8_i64..=8_i64,
    )
        .prop_map(|(k, delta)| offset_ulps_f64(k as f64 * std::f64::consts::FRAC_PI_2, delta));

    prop_oneof![
        1 => signed_zero,
        2 => subnormal,
        2 => tiny,
        4 => small,
        4 => cody_waite,
        3 => boundaries,
        3 => mid_range,
        3 => payne_hanek,
        4 => near_pi_over_2,
    ]
}

/// Strategy generating finite `f32` values across every magnitude regime:
/// signed zeros, subnormals, tiny normals, Cody-Waite range, `±1000.0`
/// boundary, large angles up to `f32::MAX` (where `f32` ULP > `2*pi`), and
/// near-multiples of `pi/2`.
fn finite_f32_all_regimes() -> impl Strategy<Value = f32> {
    let signed_zero = prop_oneof![Just(0.0_f32), Just(-0.0_f32)];
    let subnormal = (any::<bool>(), 1_u32..(1_u32 << 23)).prop_map(|(neg, mant)| {
        let sign = if neg { 1_u32 << 31 } else { 0 };
        f32::from_bits(sign | mant)
    });
    let tiny = (any::<bool>(), -37.0_f32..-6.0_f32).prop_map(|(neg, exp)| {
        let v = 10.0_f32.powf(exp);
        if neg { -v } else { v }
    });
    let cody_waite = -1000.0_f32..=1000.0_f32;
    let boundaries = (
        prop_oneof![Just(1000.0_f32), Just(-1000.0_f32)],
        -16_i32..=16_i32,
    )
        .prop_map(|(base, delta)| offset_ulps_f32(base, delta));
    let large = (any::<bool>(), 3.0_f32..=38.0_f32).prop_map(|(neg, exp)| {
        let v = 10.0_f32.powf(exp);
        if neg { -v } else { v }
    });
    let near_pi_over_2 = (-640_i32..=640_i32, -8_i32..=8_i32)
        .prop_map(|(k, delta)| offset_ulps_f32(k as f32 * std::f32::consts::FRAC_PI_2, delta));

    prop_oneof![
        1 => signed_zero,
        2 => subnormal,
        2 => tiny,
        4 => cody_waite,
        3 => boundaries,
        3 => large,
        4 => near_pi_over_2,
    ]
}

/// Strategy generating `f64` values including non-finite specials for slice
/// parity tests.
fn any_f64_with_specials() -> impl Strategy<Value = f64> {
    prop_oneof![
        10 => finite_f64_all_regimes(),
        1 => prop_oneof![
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(f64::NAN),
            Just(f64::from_bits(0x7ff8_0000_0000_1234)), // quiet NaN with payload
            Just(f64::from_bits(0xfff8_0000_0000_5678)), // negative quiet NaN
            Just(f64::MAX),
            Just(-f64::MAX),
        ],
    ]
}

/// Strategy generating `f32` values including non-finite specials for slice
/// parity tests.
fn any_f32_with_specials() -> impl Strategy<Value = f32> {
    prop_oneof![
        10 => finite_f32_all_regimes(),
        1 => prop_oneof![
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
            Just(f32::NAN),
            Just(f32::from_bits(0x7fc0_1234)), // quiet NaN with payload
            Just(f32::from_bits(0xffc0_5678)), // negative quiet NaN
            Just(f32::MAX),
            Just(-f32::MAX),
        ],
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn f64_pythagorean_identity_all_regimes(x in finite_f64_all_regimes()) {
        let (s, c) = sincos_f64(x);
        prop_assert!(s.is_finite() && c.is_finite(), "non-finite output at x={x:e}");
        let norm_sq = s.mul_add(s, c * c);
        prop_assert!(
            (norm_sq - 1.0).abs() <= 16.0 * f64::EPSILON,
            "sin^2 + cos^2 drifted at x={x:e}: {norm_sq:.17e}"
        );
    }

    #[test]
    fn f64_odd_even_parity_all_regimes(x in finite_f64_all_regimes()) {
        let (s, c) = sincos_f64(x);
        let (s_neg, c_neg) = sincos_f64(-x);
        if x == 0.0 {
            prop_assert_eq!(s.to_bits(), x.to_bits());
            prop_assert_eq!(s_neg.to_bits(), (-x).to_bits());
            prop_assert_eq!(c.to_bits(), 1.0_f64.to_bits());
            prop_assert_eq!(c_neg.to_bits(), 1.0_f64.to_bits());
        } else {
            prop_assert!(
                (s_neg + s).abs() <= 4.0 * f64::EPSILON,
                "odd sine parity failed at x={x:e}: sin(x)={s:e}, sin(-x)={s_neg:e}"
            );
            prop_assert!(
                (c_neg - c).abs() <= 4.0 * f64::EPSILON,
                "even cosine parity failed at x={x:e}: cos(x)={c:e}, cos(-x)={c_neg:e}"
            );
        }
    }

    #[test]
    fn f64_double_angle_identity_all_regimes(x in finite_f64_all_regimes()) {
        // `2.0 * x` is exact in IEEE-754 (no rounding error) whenever it does
        // not overflow, making double-angle an exact metamorphic check across
        // all magnitude regimes including Payne-Hanek.
        let two_x = 2.0 * x;
        prop_assume!(two_x.is_finite());

        let (s, c) = sincos_f64(x);
        let (s2, c2) = sincos_f64(two_x);
        let expected_s2 = 2.0 * s * c;
        let expected_c2 = c.mul_add(c, -(s * s));

        let tol = if two_x.abs() <= MID_RANGE_LIMIT {
            16.0 * f64::EPSILON
        } else {
            64.0 * f64::EPSILON
        };
        prop_assert!(
            (s2 - expected_s2).abs() <= tol,
            "sin(2x) mismatch at x={x:e}: got {s2:e}, 2*s*c={expected_s2:e}"
        );
        prop_assert!(
            (c2 - expected_c2).abs() <= tol,
            "cos(2x) mismatch at x={x:e}: got {c2:e}, c^2-s^2={expected_c2:e}"
        );
    }

    #[test]
    fn f64_angle_addition_phasor_identity(
        a in -1000.0_f64..=1000.0_f64,
        b in -1000.0_f64..=1000.0_f64,
    ) {
        let sum = a + b;
        let lhs = exp_i(sum);
        let rhs = exp_i(a) * exp_i(b);
        // Account for the single rounding error in computing `a + b` in f64.
        let sum_round_err = (a.abs() + b.abs()) * f64::EPSILON;
        let tol = sum_round_err + 24.0 * f64::EPSILON;
        prop_assert!(
            (lhs.re - rhs.re).abs() <= tol && (lhs.im - rhs.im).abs() <= tol,
            "exp(i*(a+b)) != exp(ia)*exp(ib) for a={a:e}, b={b:e}: lhs={lhs:?}, rhs={rhs:?}"
        );
    }

    #[test]
    fn f64_quarter_turn_shift(x in (-CODY_WAITE_LIMIT + 2.0)..=(CODY_WAITE_LIMIT - 2.0)) {
        let (s, c) = sincos_f64(x);
        let (s_shift, c_shift) = sincos_f64(x + std::f64::consts::FRAC_PI_2);
        // Account for floating-point rounding of `x + pi/2`.
        let shift_round_err = (x.abs() + std::f64::consts::FRAC_PI_2) * f64::EPSILON;
        let tol = shift_round_err + 16.0 * f64::EPSILON;
        prop_assert!(
            (s_shift - c).abs() <= tol,
            "sin(x + pi/2) != cos(x) at x={x:e}: {s_shift:e} vs {c:e}"
        );
        prop_assert!(
            (c_shift + s).abs() <= tol,
            "cos(x + pi/2) != -sin(x) at x={x:e}: {c_shift:e} vs {:e}",
            -s
        );
    }

    #[test]
    fn f64_agreement_with_reference_all_regimes(x in finite_f64_all_regimes()) {
        let (s_fast, c_fast) = sincos_with_profile(x, AccuracyProfile::Fast);
        let (s_ref, c_ref) = sincos_with_profile(x, AccuracyProfile::Reference);
        let budget = if x.abs() <= MID_RANGE_LIMIT {
            8.0 * f64::EPSILON
        } else {
            64.0 * f64::EPSILON
        };
        prop_assert!(
            (s_fast - s_ref).abs() <= budget,
            "sin Fast vs Reference exceeded budget at x={x:e}: {s_fast:e} vs {s_ref:e}"
        );
        prop_assert!(
            (c_fast - c_ref).abs() <= budget,
            "cos Fast vs Reference exceeded budget at x={x:e}: {c_fast:e} vs {c_ref:e}"
        );
        // Sign preservation away from roots.
        if s_ref.abs() > budget {
            prop_assert_eq!(s_fast.is_sign_negative(), s_ref.is_sign_negative());
        }
        if c_ref.abs() > budget {
            prop_assert_eq!(c_fast.is_sign_negative(), c_ref.is_sign_negative());
        }
    }

    #[test]
    fn f64_derivative_identity_all_regimes(x in finite_f64_all_regimes()) {
        for profile in [AccuracyProfile::Fast, AccuracyProfile::Reference] {
            let (val, deriv) = exp_i_with_derivative_profile(x, profile);
            let direct = exp_i_with_profile(x, profile);
            prop_assert_eq!(val.re.to_bits(), direct.re.to_bits());
            prop_assert_eq!(val.im.to_bits(), direct.im.to_bits());
            prop_assert_eq!(deriv.re.to_bits(), (-val.im).to_bits());
            prop_assert_eq!(deriv.im.to_bits(), val.re.to_bits());
        }
        let (fast_val, fast_deriv) = exp_i_with_derivative(x);
        let (fast_val_p, fast_deriv_p) = exp_i_with_derivative_profile(x, AccuracyProfile::Fast);
        prop_assert_eq!(fast_val.re.to_bits(), fast_val_p.re.to_bits());
        prop_assert_eq!(fast_val.im.to_bits(), fast_val_p.im.to_bits());
        prop_assert_eq!(fast_deriv.re.to_bits(), fast_deriv_p.re.to_bits());
        prop_assert_eq!(fast_deriv.im.to_bits(), fast_deriv_p.im.to_bits());
        let d = sincos_with_derivatives(x);
        let (s, c) = sincos_f64(x);
        prop_assert_eq!(d.sin.to_bits(), s.to_bits());
        prop_assert_eq!(d.cos.to_bits(), c.to_bits());
        prop_assert_eq!(d.d_sin.to_bits(), c.to_bits());
        prop_assert_eq!(d.d_cos.to_bits(), (-s).to_bits());
    }

    #[test]
    fn f32_pythagorean_parity_and_reference_all_regimes(x in finite_f32_all_regimes()) {
        let (s, c) = sincos_f32(x);
        prop_assert!(s.is_finite() && c.is_finite(), "non-finite f32 output at x={x:e}");

        // Pythagorean identity
        let norm_sq = s.mul_add(s, c * c);
        prop_assert!(
            (norm_sq - 1.0).abs() <= 4.0 * f32::EPSILON,
            "f32 sin^2 + cos^2 drifted at x={x:e}: {norm_sq:.9e}"
        );

        // Odd/even parity
        let (s_neg, c_neg) = sincos_f32(-x);
        if x == 0.0 {
            prop_assert_eq!(s.to_bits(), x.to_bits());
            prop_assert_eq!(s_neg.to_bits(), (-x).to_bits());
            prop_assert_eq!(c.to_bits(), 1.0_f32.to_bits());
            prop_assert_eq!(c_neg.to_bits(), 1.0_f32.to_bits());
        } else {
            prop_assert!(
                (s_neg + s).abs() <= 2.0 * f32::EPSILON,
                "f32 odd sine parity failed at x={x:e}"
            );
            prop_assert!(
                (c_neg - c).abs() <= 2.0 * f32::EPSILON,
                "f32 even cosine parity failed at x={x:e}"
            );
        }

        // Reference agreement
        let (s_ref, c_ref) = x.sin_cos();
        prop_assert!(
            (s - s_ref).abs() <= 2.0 * f32::EPSILON,
            "f32 sin mismatch at x={x:e}: {s:e} vs {s_ref:e}"
        );
        prop_assert!(
            (c - c_ref).abs() <= 2.0 * f32::EPSILON,
            "f32 cos mismatch at x={x:e}: {c:e} vs {c_ref:e}"
        );

        // Derivative and phasor consistency
        let (ds, dc, d_sin, d_cos) = sincos_f32_with_derivatives(x);
        prop_assert_eq!(ds.to_bits(), s.to_bits());
        prop_assert_eq!(dc.to_bits(), c.to_bits());
        prop_assert_eq!(d_sin.to_bits(), c.to_bits());
        prop_assert_eq!(d_cos.to_bits(), (-s).to_bits());

        let phasor = exp_i_f32(x);
        prop_assert_eq!(phasor.re.to_bits(), c.to_bits());
        prop_assert_eq!(phasor.im.to_bits(), s.to_bits());

        let ref_phasor = exp_i_f32_with_profile(x, AccuracyProfile::Reference);
        prop_assert_eq!(ref_phasor.re.to_bits(), c_ref.to_bits());
        prop_assert_eq!(ref_phasor.im.to_bits(), s_ref.to_bits());
    }

    #[test]
    fn f64_slice_matches_scalar_arbitrary_lengths(
        input in prop::collection::vec(any_f64_with_specials(), 0..=67)
    ) {
        let len = input.len();
        let mut sins = vec![f64::NAN; len];
        let mut coss = vec![f64::NAN; len];
        let mut phasors = vec![Complex64::new(f64::NAN, f64::NAN); len];
        let mut values = vec![Complex64::new(f64::NAN, f64::NAN); len];
        let mut derivs = vec![Complex64::new(f64::NAN, f64::NAN); len];
        let mut ref_values = vec![Complex64::new(f64::NAN, f64::NAN); len];
        let mut ref_derivs = vec![Complex64::new(f64::NAN, f64::NAN); len];

        sincos_f64_slice(&input, &mut sins, &mut coss);
        exp_i_slice(&input, &mut phasors);
        exp_i_with_derivative_slice(&input, &mut values, &mut derivs);
        exp_i_with_derivative_slice_with_profile(
            &input,
            &mut ref_values,
            &mut ref_derivs,
            AccuracyProfile::Reference,
        );

        for (i, &x) in input.iter().enumerate() {
            let (s_ref, c_ref) = sincos_f64(x);
            let (ref_val, ref_der) = exp_i_with_derivative_profile(x, AccuracyProfile::Reference);
            if s_ref.is_nan() {
                prop_assert!(sins[i].is_nan() && coss[i].is_nan());
                prop_assert!(phasors[i].re.is_nan() && phasors[i].im.is_nan());
                prop_assert!(values[i].re.is_nan() && values[i].im.is_nan());
                prop_assert!(derivs[i].re.is_nan() && derivs[i].im.is_nan());
                prop_assert!(ref_values[i].re.is_nan() && ref_values[i].im.is_nan());
                prop_assert!(ref_derivs[i].re.is_nan() && ref_derivs[i].im.is_nan());
            } else {
                if x == 0.0 {
                    prop_assert_eq!(sins[i].to_bits(), s_ref.to_bits());
                    prop_assert_eq!(coss[i].to_bits(), c_ref.to_bits());
                } else {
                    prop_assert!(
                        (sins[i] - s_ref).abs() <= 8.0 * f64::EPSILON,
                        "f64 slice sin mismatch at idx={i}, x={x:e}"
                    );
                    prop_assert!(
                        (coss[i] - c_ref).abs() <= 8.0 * f64::EPSILON,
                        "f64 slice cos mismatch at idx={i}, x={x:e}"
                    );
                }
                prop_assert_eq!(phasors[i].re.to_bits(), coss[i].to_bits());
                prop_assert_eq!(phasors[i].im.to_bits(), sins[i].to_bits());
                prop_assert_eq!(values[i].re.to_bits(), coss[i].to_bits());
                prop_assert_eq!(values[i].im.to_bits(), sins[i].to_bits());
                prop_assert_eq!(derivs[i].re.to_bits(), (-sins[i]).to_bits());
                prop_assert_eq!(derivs[i].im.to_bits(), coss[i].to_bits());

                prop_assert_eq!(ref_values[i].re.to_bits(), ref_val.re.to_bits());
                prop_assert_eq!(ref_values[i].im.to_bits(), ref_val.im.to_bits());
                prop_assert_eq!(ref_derivs[i].re.to_bits(), ref_der.re.to_bits());
                prop_assert_eq!(ref_derivs[i].im.to_bits(), ref_der.im.to_bits());
            }
        }
    }

    #[test]
    fn f32_slice_matches_scalar_arbitrary_lengths(
        input in prop::collection::vec(any_f32_with_specials(), 0..=67)
    ) {
        let len = input.len();
        let mut sins = vec![f32::NAN; len];
        let mut coss = vec![f32::NAN; len];
        let mut phasors = vec![Complex32::new(f32::NAN, f32::NAN); len];
        let mut values = vec![Complex32::new(f32::NAN, f32::NAN); len];
        let mut derivs = vec![Complex32::new(f32::NAN, f32::NAN); len];

        sincos_f32_slice(&input, &mut sins, &mut coss);
        exp_i_f32_slice(&input, &mut phasors);
        exp_i_f32_with_derivative_slice(&input, &mut values, &mut derivs);

        for (i, &x) in input.iter().enumerate() {
            let (s_ref, c_ref) = sincos_f32(x);
            if s_ref.is_nan() {
                prop_assert!(sins[i].is_nan() && coss[i].is_nan());
                prop_assert!(phasors[i].re.is_nan() && phasors[i].im.is_nan());
                prop_assert!(values[i].re.is_nan() && values[i].im.is_nan());
                prop_assert!(derivs[i].re.is_nan() && derivs[i].im.is_nan());
            } else {
                if x == 0.0 {
                    prop_assert_eq!(sins[i].to_bits(), s_ref.to_bits());
                    prop_assert_eq!(coss[i].to_bits(), c_ref.to_bits());
                } else {
                    prop_assert!(
                        (sins[i] - s_ref).abs() <= 4.0 * f32::EPSILON,
                        "f32 slice sin mismatch at idx={i}, x={x:e}: {} vs {s_ref}",
                        sins[i]
                    );
                    prop_assert!(
                        (coss[i] - c_ref).abs() <= 4.0 * f32::EPSILON,
                        "f32 slice cos mismatch at idx={i}, x={x:e}: {} vs {c_ref}",
                        coss[i]
                    );
                }
                prop_assert_eq!(phasors[i].re.to_bits(), coss[i].to_bits());
                prop_assert_eq!(phasors[i].im.to_bits(), sins[i].to_bits());
                prop_assert_eq!(values[i].re.to_bits(), coss[i].to_bits());
                prop_assert_eq!(values[i].im.to_bits(), sins[i].to_bits());
                prop_assert_eq!(derivs[i].re.to_bits(), (-sins[i]).to_bits());
                prop_assert_eq!(derivs[i].im.to_bits(), coss[i].to_bits());
            }
        }
    }
}

#[test]
fn slice_apis_handle_empty_inputs_without_panicking() {
    let empty_f64: [f64; 0] = [];
    let mut s64: [f64; 0] = [];
    let mut c64: [f64; 0] = [];
    let mut z64: [Complex64; 0] = [];
    let mut d64: [Complex64; 0] = [];
    sincos_f64_slice(&empty_f64, &mut s64, &mut c64);
    exp_i_slice(&empty_f64, &mut z64);
    exp_i_with_derivative_slice(&empty_f64, &mut z64, &mut d64);
    exp_i_with_derivative_slice_with_profile(
        &empty_f64,
        &mut z64,
        &mut d64,
        AccuracyProfile::Reference,
    );

    let empty_f32: [f32; 0] = [];
    let mut s32: [f32; 0] = [];
    let mut c32: [f32; 0] = [];
    let mut z32: [Complex32; 0] = [];
    let mut d32: [Complex32; 0] = [];
    sincos_f32_slice(&empty_f32, &mut s32, &mut c32);
    exp_i_f32_slice(&empty_f32, &mut z32);
    exp_i_f32_with_derivative_slice(&empty_f32, &mut z32, &mut d32);
}

#[test]
#[should_panic(expected = "sine output length mismatch")]
fn sincos_f64_slice_panics_on_mismatched_sin_length() {
    let input = [0.0_f64; 4];
    let mut sins = [0.0_f64; 3];
    let mut coss = [0.0_f64; 4];
    sincos_f64_slice(&input, &mut sins, &mut coss);
}

#[test]
#[should_panic(expected = "cosine output length mismatch")]
fn sincos_f64_slice_panics_on_mismatched_cos_length() {
    let input = [0.0_f64; 4];
    let mut sins = [0.0_f64; 4];
    let mut coss = [0.0_f64; 5];
    sincos_f64_slice(&input, &mut sins, &mut coss);
}

#[test]
#[should_panic(expected = "sine output length mismatch")]
fn sincos_f32_slice_panics_on_mismatched_sin_length() {
    let input = [0.0_f32; 4];
    let mut sins = [0.0_f32; 2];
    let mut coss = [0.0_f32; 4];
    sincos_f32_slice(&input, &mut sins, &mut coss);
}

#[test]
#[should_panic(expected = "phasor output length mismatch")]
fn exp_i_slice_panics_on_mismatched_length() {
    let input = [0.0_f64; 4];
    let mut out = [Complex64::default(); 2];
    exp_i_slice(&input, &mut out);
}

#[test]
#[should_panic(expected = "phasor derivative output length mismatch")]
fn exp_i_with_derivative_slice_panics_on_mismatched_derivative_length() {
    let input = [0.0_f64; 4];
    let mut vals = [Complex64::default(); 4];
    let mut derivs = [Complex64::default(); 3];
    exp_i_with_derivative_slice(&input, &mut vals, &mut derivs);
}

#[test]
#[should_panic(expected = "phasor derivative output length mismatch")]
fn exp_i_f32_with_derivative_slice_panics_on_mismatched_derivative_length() {
    let input = [0.0_f32; 4];
    let mut vals = [Complex32::default(); 4];
    let mut derivs = [Complex32::default(); 5];
    exp_i_f32_with_derivative_slice(&input, &mut vals, &mut derivs);
}
