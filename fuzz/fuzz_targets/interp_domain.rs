#![no_main]

// Rust guideline compliant 2026-10-09

use libfuzzer_sys::fuzz_target;
use sonium_materials::{
    ComplexModulusCurve, ComplexModulusPoint, MaterialError, TemperatureInterpolation,
};

// Derives a valid single-frequency, strictly temperature-increasing
// complex-modulus curve from bytes, then checks the documented domain
// policy of `ComplexModulusCurve`:
// - in-domain queries return values within [min, max] of the table values
//   and the prepared-table fast path agrees with the direct evaluator;
// - out-of-domain temperatures and frequencies (including NaN/Inf) are
//   rejected with `MaterialError::OutOfDomain` from both evaluators.
fuzz_target!(|bytes: &[u8]| {
    if bytes.len() < 14 {
        return;
    }

    let n = 2 + usize::from(bytes[0]) % 3;
    let freq = 100.0 + f64::from(bytes[1]) / 2.0;
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        // Jitter < 1/256 against 50 K spacing: temperatures strictly increase.
        let temp = 200.0 + 50.0 * i as f64 + f64::from(bytes[2 + i]) / 256.0;
        let storage = 1.0e3 + f64::from(bytes[6 + i]) * 1.0e3;
        let loss = f64::from(bytes[10 + i]) / 8.0;
        points.push(ComplexModulusPoint {
            frequency_hz: freq,
            temperature_k: temp,
            storage_pa: storage,
            loss_pa: loss,
        });
    }

    let t_min = points[0].temperature_k;
    let t_max = points[n - 1].temperature_k;
    let s_min = points.iter().map(|p| p.storage_pa).fold(f64::MAX, f64::min);
    let s_max = points.iter().map(|p| p.storage_pa).fold(f64::MIN, f64::max);
    let l_min = points.iter().map(|p| p.loss_pa).fold(f64::MAX, f64::min);
    let l_max = points.iter().map(|p| p.loss_pa).fold(f64::MIN, f64::max);

    for policy in [
        TemperatureInterpolation::Nearest,
        TemperatureInterpolation::Linear,
    ] {
        let curve = ComplexModulusCurve {
            points: points.clone(),
            temperature_interpolation: policy,
        };
        curve
            .validate("fuzz-curve")
            .expect("byte-derived curve must satisfy the validation contract");
        let table = curve
            .prepare("fuzz-curve")
            .expect("byte-derived curve must prepare");

        for frac in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let t = t_min + frac * (t_max - t_min);
            let v = curve
                .interpolate("fuzz-curve", freq, t)
                .expect("in-domain temperature must interpolate");
            let vt = table
                .interpolate(freq, t)
                .expect("in-domain temperature must interpolate (table)");
            assert!(
                v.re >= s_min - 1e-9 && v.re <= s_max + 1e-9,
                "storage {policy:?} at t={t}: {} outside table range [{s_min}, {s_max}]",
                v.re
            );
            assert!(
                v.im >= l_min - 1e-12 && v.im <= l_max + 1e-12,
                "loss {policy:?} at t={t}: {} outside table range [{l_min}, {l_max}]",
                v.im
            );
            assert!(
                (v.re - vt.re).abs() <= 1e-9 && (v.im - vt.im).abs() <= 1e-12,
                "direct vs prepared disagreement {policy:?} at t={t}: {v:?} vs {vt:?}"
            );
        }

        for t_out in [
            t_min - 1.0,
            t_max + 1.0,
            t_min - 1000.0,
            t_max + 1000.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let e = curve
                .interpolate("fuzz-curve", freq, t_out)
                .expect_err("out-of-domain temperature must be rejected");
            assert!(
                matches!(e, MaterialError::OutOfDomain { .. }),
                "out-of-domain t={t_out} gave wrong variant: {e:?}"
            );
            let e2 = table
                .interpolate(freq, t_out)
                .expect_err("out-of-domain temperature must be rejected (table)");
            assert!(
                matches!(e2, MaterialError::OutOfDomain { .. }),
                "out-of-domain t={t_out} gave wrong variant (table): {e2:?}"
            );
        }

        for f_out in [
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            freq / 2.0,
            freq * 2.0,
        ] {
            let e = curve
                .interpolate("fuzz-curve", f_out, t_min)
                .expect_err("out-of-domain frequency must be rejected");
            assert!(
                matches!(e, MaterialError::OutOfDomain { .. }),
                "out-of-domain f={f_out} gave wrong variant: {e:?}"
            );
            let e2 = table
                .interpolate(f_out, t_min)
                .expect_err("out-of-domain frequency must be rejected (table)");
            assert!(
                matches!(e2, MaterialError::OutOfDomain { .. }),
                "out-of-domain f={f_out} gave wrong variant (table): {e2:?}"
            );
        }
    }
});
