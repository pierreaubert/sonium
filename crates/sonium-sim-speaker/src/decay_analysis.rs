//! Finite-band receiver impulses and cumulative-tail transfer spectra.
//!
//! Transfer samples use exp(+i omega t): a delay has negative phase. The
//! inverse DFT uses exp(+i 2pi kn/N)/N. RMS pressure divided by RMS voltage
//! is the transfer; neither sqrt(2) nor a one-sided amplitude factor applies.
//! Missing DC, Nyquist and out-of-band bins are explicitly zero, never fitted.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_fft::{FftDirection, FftPlanner};
use sonium_speaker_contract::decay_result::{DecayAnalysis, DecayConfig};

/// Computes discrete receiver impulse coefficients and cumulative-tail spectra.
///
/// Each tail is the original impulse from its cutoff to one fixed endpoint.
/// Its start is rectangular and its fixed end has the requested half-cosine
/// fall. This is a cumulative-tail transform, not a centered STFT or an
/// independent decay-time estimate. Raw transfer magnitudes remain unfloored.
///
/// # Errors
/// Rejects malformed/nonuniform acquisition, invalid windows, nonfinite input,
/// zero responses, FFT failures and failed numerical reconstruction.
pub fn analyze_decay(
    frequencies: &[f64],
    pressure_rms_pa: &[[f64; 2]],
    voltage_rms_v: f64,
    config: &DecayConfig,
) -> Result<DecayAnalysis, String> {
    analyze_decay_with_control(frequencies, pressure_rms_pa, voltage_rms_v, config, None)
}

/// Computes receiver decay with cooperative cancellation between transforms.
///
/// # Errors
/// Returns analysis validation, transform or caller-cancellation errors.
pub fn analyze_decay_with_control(
    frequencies: &[f64],
    pressure_rms_pa: &[[f64; 2]],
    voltage_rms_v: f64,
    config: &DecayConfig,
    control: Option<&crate::simulation::SimulationControl>,
) -> Result<DecayAnalysis, String> {
    let check = || {
        if control.is_some_and(crate::simulation::SimulationControl::is_cancelled) {
            Err("Receiver decay analysis cancelled".to_owned())
        } else {
            Ok(())
        }
    };
    check()?;
    let (spacing, bins) = config.spectral_bins(frequencies)?;
    if pressure_rms_pa.len() != frequencies.len()
        || !voltage_rms_v.is_finite()
        || voltage_rms_v <= 0.
        || pressure_rms_pa.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("Decay processing requires matched finite complex RMS pressure and positive RMS voltage".into());
    }
    let n = config.fft_len;
    let sample_rate = spacing * n as f64;
    let mut spectrum = vec![Complex64::new(0., 0.); n];
    let band_weights: Vec<_> = (0..bins.len())
        .map(|i| {
            let distance = i.min(bins.len() - 1 - i);
            if config.band_taper_bins > 0 && distance < config.band_taper_bins {
                0.5 * (1.
                    - (std::f64::consts::PI * distance as f64 / config.band_taper_bins as f64)
                        .cos())
            } else {
                1.
            }
        })
        .collect();
    for ((&bin, pressure), &weight) in bins.iter().zip(pressure_rms_pa).zip(&band_weights) {
        let h = Complex64::new(pressure[0], pressure[1]) * (weight / voltage_rms_v);
        if !h.re.is_finite() || !h.im.is_finite() {
            return Err("Nonfinite receiver transfer after voltage normalization".into());
        }
        spectrum[bin] = h;
        spectrum[n - bin] = h.conj();
    }
    let planner = FftPlanner::<f64>::new();
    let inverse = planner
        .try_plan(n, FftDirection::Inverse)
        .map_err(|e| e.to_string())?;
    let forward = planner
        .try_plan(n, FftDirection::Forward)
        .map_err(|e| e.to_string())?;
    let mut buffer = spectrum.clone();
    inverse
        .try_process(&mut buffer)
        .map_err(|e| e.to_string())?;
    let impulse: Vec<_> = buffer.iter().map(|z| z.re / n as f64).collect();
    let energy = impulse.iter().map(|x| x * x).sum::<f64>();
    if !energy.is_finite() || energy <= f64::MIN_POSITIVE {
        return Err("Receiver impulse is zero or outside the finite numeric range".into());
    }
    for (b, &x) in buffer.iter_mut().zip(&impulse) {
        *b = Complex64::new(x, 0.);
    }
    forward
        .try_process(&mut buffer)
        .map_err(|e| e.to_string())?;
    let denominator = spectrum.iter().map(|z| z.norm_sqr()).sum::<f64>();
    if !denominator.is_finite() || denominator <= f64::MIN_POSITIVE {
        return Err("Receiver transfer energy is outside the finite numeric range".into());
    }
    let error = (buffer
        .iter()
        .zip(&spectrum)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        / denominator)
        .sqrt();
    if !error.is_finite() || error > 1e-10 {
        return Err(format!("Impulse transform reconstruction failed: {error}"));
    }
    let mut magnitudes = Vec::with_capacity(config.tail_start_samples.len());
    for &offset in &config.tail_start_samples {
        check()?;
        buffer.fill(Complex64::new(0., 0.));
        let start = config.reference_sample + offset;
        for i in start..config.record_end_sample {
            let remaining = config.record_end_sample - 1 - i;
            let weight = if config.end_taper_samples > 0 && remaining < config.end_taper_samples {
                0.5 * (1.
                    - (std::f64::consts::PI * remaining as f64
                        / (config.end_taper_samples - 1) as f64)
                        .cos())
            } else {
                1.
            };
            buffer[i].re = impulse[i] * weight;
        }
        forward
            .try_process(&mut buffer)
            .map_err(|e| e.to_string())?;
        magnitudes.push(
            bins.iter()
                .map(|&bin| buffer[bin].norm())
                .collect::<Vec<_>>(),
        );
    }
    let normalization = magnitudes[0].iter().copied().fold(0., f64::max);
    if !normalization.is_finite() || normalization <= f64::MIN_POSITIVE {
        return Err("First cumulative tail has no finite nonzero normalization".into());
    }
    if magnitudes.iter().flatten().any(|x| !x.is_finite()) {
        return Err("Nonfinite cumulative transfer magnitude".into());
    }
    let levels = magnitudes
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| {
                    if *v == 0. {
                        config.floor_db
                    } else {
                        (20. * (v.log10() - normalization.log10())).max(config.floor_db)
                    }
                })
                .collect()
        })
        .collect();
    let result=DecayAnalysis {schema_version:1,method:"hermitian_ifft_1_over_n_then_fixed_end_cumulative_tail_fft_v1".into(),config:config.clone(),
        sample_rate_hz:sample_rate,frequency_spacing_hz:spacing,frequencies_hz:frequencies.to_vec(),band_weights,
        impulse_pa_per_v:impulse.clone(),tail_times_s:config.tail_start_samples.iter().map(|s|*s as f64/sample_rate).collect(),
        tail_magnitude_pa_per_v:magnitudes,tail_level_db:levels,normalization_pa_per_v:normalization,transform_relative_error:error,
        pre_reference_energy_fraction:impulse[..config.reference_sample].iter().map(|x|x*x).sum::<f64>()/energy,
        late_record_energy_fraction:impulse[n-n/10..].iter().map(|x|x*x).sum::<f64>()/energy,
        assumptions:vec![
            "Finite acquired band only: DC, Nyquist and all unacquired bins are explicitly zero; edge weights are retained. No complex interpolation or out-of-band extrapolation.".into(),
            "The inverse transform is one periodic record of duration 1/df. Finite bandwidth/windowing can create pre-ringing and long tails; record and frequency refinement are still required.".into(),
            "Impulse units are discrete transfer coefficients Pa/V for a one-volt one-sample pulse. No continuous-time Dirac scaling or tone-amplitude/window-gain correction is applied.".into(),
            "Cumulative tails have a rectangular moving start and the configured fixed-end taper. Changing either changes the apparent decay; a centered STFT is a different observable.".into(),
            "The reference sample is caller-selected processing time zero, not an inferred physical arrival. Reference/late energy fractions are diagnostics, not causality or convergence gates.".into(),
            "CSD levels share the first tail's global spectral-peak reference. The dB floor affects display only; raw magnitudes retain zeros and later constructive growth.".into(),
            "Processing adds no missing panel/cavity/nonlinear physics and does not establish measured-speaker or paper-example agreement.".into(),
        ]};
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(n: usize) -> DecayConfig {
        DecayConfig {
            fft_len: n,
            reference_sample: 0,
            tail_start_samples: vec![0, 4, 12],
            record_end_sample: n,
            end_taper_samples: 0,
            band_taper_bins: 0,
            floor_db: -120.,
        }
    }

    #[test]
    fn delayed_gain_has_correct_phase_inverse_scale_and_parseval_energy() {
        let n = 64;
        let gain = 2.5;
        let delay = 7;
        let f: Vec<_> = (1..n / 2).map(|k| 2. * k as f64).collect();
        let p: Vec<_> = (1..n / 2)
            .map(|k| {
                let h = Complex64::from_polar(
                    gain * 3.,
                    -std::f64::consts::TAU * k as f64 * delay as f64 / n as f64,
                );
                [h.re, h.im]
            })
            .collect();
        let result = analyze_decay(&f, &p, 3., &config(n)).unwrap();
        assert_eq!(result.sample_rate_hz, 128.);
        for (i, x) in result.impulse_pa_per_v.iter().enumerate() {
            // A delayed Kronecker impulse with the two unacquired endpoint
            // Fourier components (DC and Nyquist) removed analytically.
            let expected = gain
                * ((if i == delay { 1. } else { 0. })
                    - (1.
                        + if (i as i64 - delay as i64) % 2 == 0 {
                            1.
                        } else {
                            -1.
                        })
                        / n as f64);
            assert!(
                (x - expected).abs() < 1e-13,
                "sample {i}: {x} != {expected}"
            );
        }
        assert!(
            result.tail_magnitude_pa_per_v[0]
                .iter()
                .all(|x| (x - gain).abs() < 1e-13)
        );
        assert!(result.tail_level_db[0].iter().all(|x| x.abs() < 1e-12));
        let energy = result.impulse_pa_per_v.iter().map(|x| x * x).sum::<f64>();
        assert!((energy - gain * gain * (n - 2) as f64 / n as f64).abs() < 1e-12);
        assert!(result.transform_relative_error < 1e-13);
    }

    #[test]
    fn damped_mode_and_cumulative_windows_match_independent_direct_transforms() {
        let n = 256;
        let a = 0.96_f64;
        let omega = std::f64::consts::TAU * 19. / n as f64;
        let h: Vec<_> = (0..n)
            .map(|i| a.powi(i as i32) * (omega * i as f64).cos())
            .collect();
        let transfer = |k: usize| {
            let x = std::f64::consts::TAU * k as f64 / n as f64;
            let geometric = |angle: f64| {
                let z = Complex64::from_polar(a, angle);
                (Complex64::new(1., 0.) - z.powu(n as u32)) / (Complex64::new(1., 0.) - z)
            };
            (geometric(omega - x) + geometric(-omega - x)) * 0.5
        };
        let dc = transfer(0).re;
        let nyquist = transfer(n / 2).re;
        let corrected: Vec<_> = h
            .iter()
            .enumerate()
            .map(|(i, x)| x - (dc + nyquist * if i % 2 == 0 { 1. } else { -1. }) / n as f64)
            .collect();
        let f: Vec<_> = (1..n / 2).map(|k| k as f64 * 10.).collect();
        let p: Vec<_> = (1..n / 2)
            .map(|k| {
                let z = transfer(k);
                [z.re, z.im]
            })
            .collect();
        let mut settings = config(n);
        settings.reference_sample = 2;
        settings.tail_start_samples = vec![0, 8, 24, 64];
        settings.record_end_sample = 240;
        settings.end_taper_samples = 16;
        let result = analyze_decay(&f, &p, 1., &settings).unwrap();
        for (a, b) in result.impulse_pa_per_v.iter().zip(&corrected) {
            assert!((a - b).abs() < 1e-13);
        }
        for (row, &offset) in result
            .tail_magnitude_pa_per_v
            .iter()
            .zip(&settings.tail_start_samples)
        {
            for (column, actual) in row.iter().enumerate() {
                let expected: Complex64 = corrected
                    .iter()
                    .enumerate()
                    .take(240)
                    .skip(2 + offset)
                    .map(|(i, &value)| {
                        let w = if i < 224 {
                            1.
                        } else {
                            (1. - (std::f64::consts::PI * (239 - i) as f64 / 15.).cos()) / 2.
                        };
                        Complex64::from_polar(
                            value * w,
                            -std::f64::consts::TAU * (column + 1) as f64 * i as f64 / n as f64,
                        )
                    })
                    .sum();
                assert!((actual - expected.norm()).abs() < 1e-11);
            }
        }
        let doubled: Vec<_> = p.iter().map(|x| [x[0] * 2., x[1] * 2.]).collect();
        let same = analyze_decay(&f, &doubled, 2., &settings).unwrap();
        assert_eq!(same.impulse_pa_per_v, result.impulse_pa_per_v);
        assert_eq!(same.tail_magnitude_pa_per_v, result.tail_magnitude_pa_per_v);
    }

    #[test]
    fn frequency_taper_is_explicit_and_uniform_grid_or_window_errors_are_rejected() {
        let f: Vec<_> = (1..32).map(|k| k as f64).collect();
        let p = vec![[1., 0.]; f.len()];
        let mut settings = config(64);
        settings.band_taper_bins = 2;
        let result = analyze_decay(&f, &p, 1., &settings).unwrap();
        assert_eq!(&result.band_weights[..3], &[0., 0.49999999999999994, 1.]);
        assert_eq!(result.band_weights[30], 0.);
        assert!(result.tail_magnitude_pa_per_v[0][0] < 1e-14);
        assert!(analyze_decay(&[1., 2., 4.], &[[1., 0.]; 3], 1., &config(64)).is_err());
        assert!(analyze_decay(&[1.5, 2.5, 3.5], &[[1., 0.]; 3], 1., &config(64)).is_err());
        assert!(analyze_decay(&[0., 1., 2.], &[[1., 0.]; 3], 1., &config(64)).is_err());
        assert!(analyze_decay(&f, &vec![[0., 0.]; f.len()], 1., &settings).is_err());
        assert!(analyze_decay(&f, &p, 0., &settings).is_err());
        for mutate in [
            |c: &mut DecayConfig| c.fft_len = 63,
            |c: &mut DecayConfig| c.reference_sample = 64,
            |c: &mut DecayConfig| c.tail_start_samples = vec![1, 2],
            |c: &mut DecayConfig| c.tail_start_samples = vec![0, 4, 4],
            |c: &mut DecayConfig| c.record_end_sample = 65,
            |c: &mut DecayConfig| c.end_taper_samples = 1,
            |c: &mut DecayConfig| c.floor_db = f64::NAN,
            |c: &mut DecayConfig| c.band_taper_bins = 20,
        ] {
            let mut invalid = settings.clone();
            mutate(&mut invalid);
            assert!(analyze_decay(&f, &p, 1., &invalid).is_err());
        }
    }

    #[test]
    fn cancellation_and_saved_artifact_shape_or_normalization_errors_are_explicit() {
        let f: Vec<_> = (1..32).map(|k| k as f64).collect();
        let p = vec![[1., 0.]; f.len()];
        let settings = config(64);
        let control = crate::simulation::SimulationControl::new(1);
        control.cancel();
        assert!(
            analyze_decay_with_control(&f, &p, 1., &settings, Some(&control))
                .unwrap_err()
                .contains("cancelled")
        );
        let result = analyze_decay(&f, &p, 1., &settings).unwrap();
        result.validate().unwrap();
        let wide_f: Vec<_> = (1..128).map(|k| k as f64).collect();
        let mut extreme = vec![[0., 0.]; wide_f.len()];
        extreme[19] = [1e155, 0.];
        assert!(
            analyze_decay(&wide_f, &extreme, 1., &config(256))
                .unwrap_err()
                .contains("finite numeric range")
        );
        for mutate in [
            |r: &mut DecayAnalysis| r.impulse_pa_per_v.pop().map(|_| ()).unwrap(),
            |r: &mut DecayAnalysis| r.tail_level_db[0].pop().map(|_| ()).unwrap(),
            |r: &mut DecayAnalysis| r.tail_level_db[0][0] = 1.,
            |r: &mut DecayAnalysis| r.normalization_pa_per_v *= 2.,
            |r: &mut DecayAnalysis| r.band_weights[0] = f64::NAN,
            |r: &mut DecayAnalysis| r.tail_times_s[0] = 1.,
            |r: &mut DecayAnalysis| r.schema_version = 2,
        ] {
            let mut invalid = result.clone();
            mutate(&mut invalid);
            assert!(invalid.validate().is_err());
        }
    }
}
