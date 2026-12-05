//! Shared signed oracle for the local and workspace fuzz entry points.

#[path = "../../tests/fixtures/mpfr_sincos.rs"]
mod mpfr_sincos;

use sonium_fastmath::{exp_i, sincos_f32, sincos_f64, sincos_with_derivatives};

fn reference(x: f64) -> (f64, f64, f64) {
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
    (sin, cos, 64.0 * f64::EPSILON)
}

fn assert_component(actual: f64, expected: f64, tolerance: f64, x: f64, name: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{name}: x={x:?}, got {actual:?}");
        return;
    }
    assert_eq!(
        actual.is_sign_negative(),
        expected.is_sign_negative(),
        "{name} sign: x={x:?}, got {actual:?}, expected {expected:?}"
    );
    assert!(
        (actual - expected).abs() <= tolerance,
        "{name}: x={x:?}, got {actual:?}, expected {expected:?}"
    );
}

pub fn check(data: &[u8]) {
    for chunk in data.chunks_exact(8).take(64) {
        let x = f64::from_le_bytes(chunk.try_into().expect("eight-byte lane"));
        let (sin, cos) = sincos_f64(x);
        let phasor = exp_i(x);
        let derivative = sincos_with_derivatives(x);
        let (want_sin, want_cos, tolerance) = reference(x);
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
            assert!((sin.mul_add(sin, cos * cos) - 1.0).abs() <= 8.0e-14);
        }

        // Reference the rounded input, including binary64 inputs whose
        // binary32 conversion overflows to infinity.
        let rounded = x as f32;
        let (sin, cos) = sincos_f32(rounded);
        let (want_sin, want_cos, _) = reference(f64::from(rounded));
        let tolerance = 2.0 * f64::from(f32::EPSILON);
        assert_component(
            f64::from(sin),
            f64::from(want_sin as f32),
            tolerance,
            x,
            "f32 sin",
        );
        assert_component(
            f64::from(cos),
            f64::from(want_cos as f32),
            tolerance,
            x,
            "f32 cos",
        );
    }
}
