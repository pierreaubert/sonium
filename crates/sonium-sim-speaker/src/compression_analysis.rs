//! Product dynamic compression versus frequency and drive level.
//!
//! [`crate::power_compression`] estimates lumped thermal loss at one
//! frequency. This module evaluates the paper's product observable from
//! solved complex receiver responses at several drive voltages:
//!
//! ```text
//! C(f, V) = L(f, Vref) + 20·log10(V/Vref) − L(f, V)
//! ```
//!
//! Positive `C` is compression (output below linear extrapolation);
//! negative values (expansion) are preserved, never clamped. The signed
//! hot-minus-extrapolated difference `−C` is reported alongside for APIs
//! using that convention. Levels `L` are `20·log10(|p_rms|/p_ref)` with a
//! caller-declared reference pressure; the reference cancels in `C`, so
//! only the voltage ratio and the two pressures matter.
//!
//! The caller owns the level protocol: stimulus, calibration band,
//! dwell/thermal history and whether each curve is a fixed-voltage sweep
//! or a per-frequency level-controlled solve must be recorded with the
//! responses. This postprocessor adds no thermal or nonlinear physics.

// Rust guideline compliant 2026-02-21

pub use sonium_speaker_contract::compression_result::{CompressionCurve, CompressionSample};

/// Computes compression per frequency between a baseline and a test curve.
///
/// `baseline_pressure_rms_pa` and `test_pressure_rms_pa` are complex RMS
/// receiver pressures on the shared `frequencies_hz` grid, solved at
/// `baseline_voltage_rms_v` and `test_voltage_rms_v` respectively. A
/// sample with zero magnitude on either curve yields `None` (no finite
/// level exists there); it is never replaced by a floor value.
///
/// # Errors
/// Rejects mismatched/empty grids, non-positive or unordered frequencies,
/// non-finite pressures, and non-positive voltages or reference pressure.
pub fn compression_vs_frequency(
    frequencies_hz: &[f64],
    baseline_pressure_rms_pa: &[[f64; 2]],
    baseline_voltage_rms_v: f64,
    test_pressure_rms_pa: &[[f64; 2]],
    test_voltage_rms_v: f64,
    reference_pressure_pa: f64,
) -> Result<Vec<Option<CompressionSample>>, String> {
    validate_grid(
        frequencies_hz,
        baseline_pressure_rms_pa,
        test_pressure_rms_pa,
    )?;
    for (name, value) in [
        ("baseline_voltage_rms_v", baseline_voltage_rms_v),
        ("test_voltage_rms_v", test_voltage_rms_v),
        ("reference_pressure_pa", reference_pressure_pa),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(format!("{name} must be finite and positive"));
        }
    }
    let voltage_gain_db = 20.0 * (test_voltage_rms_v / baseline_voltage_rms_v).log10();
    if !voltage_gain_db.is_finite() {
        return Err("voltage ratio overflowed the finite range".into());
    }
    let level = |pressure: [f64; 2]| -> Option<f64> {
        let magnitude = pressure[0].hypot(pressure[1]);
        if magnitude > 0.0 && magnitude.is_finite() {
            Some(20.0 * (magnitude / reference_pressure_pa).log10())
        } else {
            None
        }
    };
    let mut samples = Vec::with_capacity(frequencies_hz.len());
    for ((&frequency, &baseline), &test) in frequencies_hz
        .iter()
        .zip(baseline_pressure_rms_pa)
        .zip(test_pressure_rms_pa)
    {
        let sample = match (level(baseline), level(test)) {
            (Some(baseline_db), Some(test_db)) => {
                let extrapolated = baseline_db + voltage_gain_db;
                let compression = extrapolated - test_db;
                if compression.is_finite() && extrapolated.is_finite() && test_db.is_finite() {
                    Some(CompressionSample {
                        frequency_hz: frequency,
                        compression_db: compression,
                        signed_difference_db: -compression,
                        test_level_db: test_db,
                        extrapolated_level_db: extrapolated,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        samples.push(sample);
    }
    Ok(samples)
}

/// Computes compression curves for several test voltages against one baseline.
///
/// Each entry of `test_curves` is `(test_voltage_rms_v, pressures)` on the
/// shared grid. The output preserves the input order.
///
/// # Errors
/// Propagates the first [`compression_vs_frequency`] validation error and
/// rejects an empty curve list.
pub fn compression_sweep(
    frequencies_hz: &[f64],
    baseline_pressure_rms_pa: &[[f64; 2]],
    baseline_voltage_rms_v: f64,
    test_curves: &[(f64, Vec<[f64; 2]>)],
    reference_pressure_pa: f64,
) -> Result<Vec<Vec<Option<CompressionSample>>>, String> {
    if test_curves.is_empty() {
        return Err("at least one test curve is required".into());
    }
    test_curves
        .iter()
        .map(|(voltage, pressures)| {
            compression_vs_frequency(
                frequencies_hz,
                baseline_pressure_rms_pa,
                baseline_voltage_rms_v,
                pressures,
                *voltage,
                reference_pressure_pa,
            )
        })
        .collect()
}

/// Computes one validated portable [`CompressionCurve`] for worker/UI
/// transport. Identical arithmetic to [`compression_vs_frequency`].
///
/// # Errors
/// Propagates grid/voltage validation and contract consistency errors.
pub fn compression_curve(
    frequencies_hz: &[f64],
    baseline_pressure_rms_pa: &[[f64; 2]],
    baseline_voltage_rms_v: f64,
    test_pressure_rms_pa: &[[f64; 2]],
    test_voltage_rms_v: f64,
    reference_pressure_pa: f64,
) -> Result<CompressionCurve, String> {
    let samples = compression_vs_frequency(
        frequencies_hz,
        baseline_pressure_rms_pa,
        baseline_voltage_rms_v,
        test_pressure_rms_pa,
        test_voltage_rms_v,
        reference_pressure_pa,
    )?;
    let curve = CompressionCurve {
        schema_version: 1,
        method: CompressionCurve::METHOD.to_owned(),
        frequencies_hz: frequencies_hz.to_vec(),
        baseline_voltage_v: baseline_voltage_rms_v,
        test_voltage_v: test_voltage_rms_v,
        reference_pressure_pa,
        samples,
        assumptions: vec![
            "Caller owns stimulus, dwell and thermal-history protocol; this reduction adds none.".into(),
            "Voltages enter only as a ratio; both must share one RMS/peak convention recorded by the parent.".into(),
        ],
    };
    curve.validate()?;
    Ok(curve)
}

fn validate_grid(
    frequencies_hz: &[f64],
    baseline: &[[f64; 2]],
    test: &[[f64; 2]],
) -> Result<(), String> {
    if frequencies_hz.is_empty()
        || frequencies_hz.len() != baseline.len()
        || frequencies_hz.len() != test.len()
    {
        return Err("frequency and pressure grids must be non-empty and matched".into());
    }
    if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err("frequencies must be strictly increasing and positive".into());
    }
    if baseline
        .iter()
        .chain(test)
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err("pressures must be finite".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const P_REF: f64 = 20e-6;

    fn pressure(magnitude: f64) -> [f64; 2] {
        [magnitude, 0.0]
    }

    #[test]
    fn linear_system_has_exactly_zero_compression_at_any_voltage_ratio() {
        let frequencies = [50.0, 100.0, 200.0];
        let baseline = [pressure(0.1), pressure(0.2), pressure(0.05)];
        // Ten times the voltage, ten times the pressure: perfectly linear.
        let test = [pressure(1.0), pressure(2.0), pressure(0.5)];
        let samples =
            compression_vs_frequency(&frequencies, &baseline, 1.0, &test, 10.0, P_REF).unwrap();
        for sample in samples.iter().map(|sample| sample.unwrap()) {
            assert!(sample.compression_db.abs() < 1e-12);
            assert!(sample.signed_difference_db.abs() < 1e-12);
        }
    }

    #[test]
    fn known_gain_reduction_and_expansion_are_signed_and_unclamped() {
        let frequencies = [100.0, 200.0];
        let baseline = [pressure(1.0), pressure(1.0)];
        // Same voltage: half pressure → +6.0206 dB compression;
        // double pressure → −6.0206 dB (expansion, preserved).
        let test = [pressure(0.5), pressure(2.0)];
        let samples =
            compression_vs_frequency(&frequencies, &baseline, 2.83, &test, 2.83, P_REF).unwrap();
        let first = samples[0].unwrap();
        let second = samples[1].unwrap();
        assert!((first.compression_db - 6.020599913279624).abs() < 1e-12);
        assert!((first.signed_difference_db + 6.020599913279624).abs() < 1e-12);
        assert!((second.compression_db + 6.020599913279624).abs() < 1e-12);
        assert!(second.compression_db < 0.0);
    }

    #[test]
    fn complex_phase_does_not_change_level_and_zeros_stay_missing() {
        let frequencies = [100.0, 200.0, 400.0];
        let baseline = [pressure(1.0), pressure(1.0), pressure(0.0)];
        // Rotated phasor with the same magnitude at 4× voltage.
        let test = [[0.0, 4.0], [0.0, 0.0], pressure(1.0)];
        let samples =
            compression_vs_frequency(&frequencies, &baseline, 1.0, &test, 4.0, P_REF).unwrap();
        assert!(samples[0].unwrap().compression_db.abs() < 1e-12);
        assert_eq!(samples[1], None);
        assert_eq!(samples[2], None);
    }

    #[test]
    fn sweep_preserves_order_and_invalid_inputs_are_named() {
        let frequencies = [100.0];
        let baseline = [pressure(0.5)];
        let curves = vec![(1.0, vec![pressure(0.5)]), (2.0, vec![pressure(0.8)])];
        let sweep = compression_sweep(&frequencies, &baseline, 1.0, &curves, P_REF).unwrap();
        assert!(sweep[0][0].unwrap().compression_db.abs() < 1e-12);
        // Expected 1.0 Pa linearly, actual 0.8 → 20·log10(1/0.8) dB.
        assert!((sweep[1][0].unwrap().compression_db - 1.938200260161128).abs() < 1e-12);

        assert!(
            compression_vs_frequency(&frequencies, &baseline, 0.0, &baseline, 1.0, P_REF)
                .unwrap_err()
                .contains("baseline_voltage")
        );
        assert!(
            compression_vs_frequency(
                &[100.0, 100.0],
                &[pressure(1.0); 2],
                1.0,
                &[pressure(1.0); 2],
                1.0,
                P_REF
            )
            .unwrap_err()
            .contains("increasing")
        );
        assert!(compression_sweep(&frequencies, &baseline, 1.0, &[], P_REF).is_err());
    }
}
