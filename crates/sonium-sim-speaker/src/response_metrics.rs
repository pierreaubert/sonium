//! Reference-band sensitivity, fractional-octave smoothing, cutoffs and
//! terminal-impedance extrema for paper-style product reports.
//!
//! Every function states its averaging domain and reference explicitly:
//! band averages are energy averages (`10·log10(mean(|p|²))`-equivalent),
//! never arithmetic means of decibels. Smoothing is a display operation on
//! retained complex data; callers keep the unsmoothed curve and must not
//! present a smoothed metric as if the underlying grid resolved narrower
//! features than it sampled.
//!
//! Sensitivity here is the level of the supplied curve at its stated
//! drive voltage and distance. Converting between voltages/distances
//! (e.g. 2.83 V at 2 m corrected to 1 m, `+6.0206 dB`) stays with the
//! caller's acquisition contract; 2.83 V is never relabelled 1 W.

// Rust guideline compliant 2026-02-21

/// Energy-average sensitivity (dB) over an inclusive reference band.
///
/// `spl_db` are receiver levels on `frequencies_hz`. The result is
/// `10·log10(mean(10^(L/10)))` over samples inside
/// `[band_low_hz, band_high_hz]`.
///
/// # Errors
/// Rejects mismatched/empty grids, non-finite levels, an invalid band, or
/// a band containing no samples.
pub fn reference_band_sensitivity_db(
    frequencies_hz: &[f64],
    spl_db: &[f64],
    band_low_hz: f64,
    band_high_hz: f64,
) -> Result<f64, String> {
    validate_curve(frequencies_hz, spl_db)?;
    if !band_low_hz.is_finite()
        || !band_high_hz.is_finite()
        || band_low_hz <= 0.0
        || band_high_hz < band_low_hz
    {
        return Err("reference band must satisfy 0 < low <= high".into());
    }
    let mut power_sum = 0.0;
    let mut count = 0usize;
    for (&frequency, &level) in frequencies_hz.iter().zip(spl_db) {
        if (band_low_hz..=band_high_hz).contains(&frequency) {
            power_sum += 10.0f64.powf(level / 10.0);
            count += 1;
        }
    }
    if count == 0 {
        return Err("reference band contains no samples".into());
    }
    let mean = power_sum / count as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return Err("reference-band energy overflowed the finite range".into());
    }
    Ok(10.0 * mean.log10())
}

/// Fractional-octave energy smoothing of linear magnitudes.
///
/// For each sample at `f`, averages `|p|²` over samples in
/// `[f·2^(−1/(2N)), f·2^(+1/(2N))]` for a `1/N`-octave window (`N = 48`
/// reproduces the paper's display smoothing) and returns levels in dB re
/// `reference` (same units as the input magnitudes). Windows truncate at
/// the grid edges without extrapolation; a window containing only zeros
/// yields `None`.
///
/// # Errors
/// Rejects mismatched/empty grids, negative or non-finite magnitudes, a
/// non-positive reference, and `octave_denominator == 0`.
pub fn fractional_octave_smooth_db(
    frequencies_hz: &[f64],
    magnitudes: &[f64],
    octave_denominator: u32,
    reference: f64,
) -> Result<Vec<Option<f64>>, String> {
    if frequencies_hz.is_empty() || frequencies_hz.len() != magnitudes.len() {
        return Err("frequency and magnitude grids must be non-empty and matched".into());
    }
    if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err("frequencies must be strictly increasing and positive".into());
    }
    if magnitudes
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("magnitudes must be finite and non-negative".into());
    }
    if octave_denominator == 0 {
        return Err("octave_denominator must be positive".into());
    }
    if !reference.is_finite() || reference <= 0.0 {
        return Err("reference must be finite and positive".into());
    }
    let half_window = 1.0 / (2.0 * octave_denominator as f64);
    let ratio = 2.0f64.powf(half_window);
    let mut smoothed = Vec::with_capacity(frequencies_hz.len());
    for &center in frequencies_hz {
        let (low, high) = (center / ratio, center * ratio);
        let mut power_sum = 0.0;
        let mut count = 0usize;
        for (&frequency, &magnitude) in frequencies_hz.iter().zip(magnitudes) {
            if (low..=high).contains(&frequency) {
                power_sum += magnitude * magnitude;
                count += 1;
            }
        }
        // The center sample always lies in its own window.
        debug_assert!(count >= 1);
        let mean_power = power_sum / count as f64;
        if mean_power > 0.0 && mean_power.is_finite() {
            // Compute in log domain to avoid overflow/underflow in `reference * reference`.
            let db = 10.0 * mean_power.log10() - 20.0 * reference.log10();
            if db.is_finite() {
                smoothed.push(Some(db));
            } else {
                smoothed.push(None);
            }
        } else {
            smoothed.push(None);
        }
    }
    Ok(smoothed)
}

/// Which band edge a cutoff search walks toward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutoffSide {
    /// Search downward from the first in-band sample (low-frequency cutoff).
    Low,
    /// Search upward from the last in-band sample (high-frequency cutoff).
    High,
}

/// Interpolated `−drop_db` cutoff frequency relative to a reference level.
///
/// Starting from the samples inside `[band_low_hz, band_high_hz]`, walks
/// toward the requested side and returns the first crossing of
/// `reference_db − drop_db`, linearly interpolated in
/// `(log2 frequency, level)`. Returns `Ok(None)` when the curve never
/// falls to the threshold on that side within the grid — the cutoff is
/// then below/above the measured range, never extrapolated.
///
/// # Errors
/// Rejects invalid grids/bands and a non-positive `drop_db`.
pub fn cutoff_frequency_hz(
    frequencies_hz: &[f64],
    spl_db: &[f64],
    band_low_hz: f64,
    band_high_hz: f64,
    reference_db: f64,
    drop_db: f64,
    side: CutoffSide,
) -> Result<Option<f64>, String> {
    validate_curve(frequencies_hz, spl_db)?;
    if !band_low_hz.is_finite()
        || !band_high_hz.is_finite()
        || band_low_hz <= 0.0
        || band_high_hz < band_low_hz
    {
        return Err("reference band must satisfy 0 < low <= high".into());
    }
    if !reference_db.is_finite() || !drop_db.is_finite() || drop_db <= 0.0 {
        return Err("reference level must be finite and drop_db positive".into());
    }
    let threshold = reference_db - drop_db;
    let in_band: Vec<usize> = frequencies_hz
        .iter()
        .enumerate()
        .filter(|(_, frequency)| (band_low_hz..=band_high_hz).contains(frequency))
        .map(|(index, _)| index)
        .collect();
    if in_band.is_empty() {
        return Err("reference band contains no samples".into());
    }
    let crossing = |inner: usize, outer: usize| -> Option<f64> {
        let (f_in, l_in) = (frequencies_hz[inner], spl_db[inner]);
        let (f_out, l_out) = (frequencies_hz[outer], spl_db[outer]);
        if l_out > threshold {
            return None;
        }
        if (l_in - l_out).abs() <= f64::EPSILON {
            return Some(f_out);
        }
        let fraction = (l_in - threshold) / (l_in - l_out);
        if !(0.0..=1.0).contains(&fraction) {
            return Some(f_out);
        }
        let log_frequency = f_in.log2() + fraction * (f_out.log2() - f_in.log2());
        Some(2.0f64.powf(log_frequency))
    };
    match side {
        CutoffSide::Low => {
            let mut index = in_band[0];
            loop {
                if spl_db[index] <= threshold {
                    return Ok(Some(frequencies_hz[index]));
                }
                if index == 0 {
                    return Ok(None);
                }
                if let Some(frequency) = crossing(index, index - 1) {
                    return Ok(Some(frequency));
                }
                index -= 1;
            }
        }
        CutoffSide::High => {
            let mut index = *in_band.last().unwrap();
            loop {
                if spl_db[index] <= threshold {
                    return Ok(Some(frequencies_hz[index]));
                }
                if index + 1 >= frequencies_hz.len() {
                    return Ok(None);
                }
                if let Some(frequency) = crossing(index, index + 1) {
                    return Ok(Some(frequency));
                }
                index += 1;
            }
        }
    }
}

/// Sampled terminal-impedance minimum and its frequency.
///
/// Returns `(frequency_hz, |Z|_ohm, phase_degrees)` at the sampled
/// magnitude minimum. No interpolation is performed: denser sampling is
/// required to locate a sharper minimum.
///
/// # Errors
/// Rejects mismatched/empty grids and non-finite impedances.
pub fn impedance_minimum(
    frequencies_hz: &[f64],
    impedance_ohm: &[[f64; 2]],
) -> Result<(f64, f64, f64), String> {
    if frequencies_hz.is_empty() || frequencies_hz.len() != impedance_ohm.len() {
        return Err("frequency and impedance grids must be non-empty and matched".into());
    }
    if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err("frequencies must be strictly increasing and positive".into());
    }
    if impedance_ohm
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err("impedances must be finite".into());
    }
    let mut best: Option<(f64, f64, f64)> = None;
    for (&frequency, impedance) in frequencies_hz.iter().zip(impedance_ohm) {
        let magnitude = impedance[0].hypot(impedance[1]);
        if !magnitude.is_finite() {
            return Err("impedance magnitude overflowed the finite range".into());
        }
        let phase_degrees = impedance[1].atan2(impedance[0]).to_degrees();
        if best.is_none_or(|(_, best_magnitude, _)| magnitude < best_magnitude) {
            best = Some((frequency, magnitude, phase_degrees));
        }
    }
    best.ok_or_else(|| "no impedance samples".to_owned())
}

/// Linearity extrema of a level curve relative to a reference sensitivity.
///
/// Returns `(minimum_db, maximum_db)` of `spl_db − reference_db` over the
/// inclusive evaluation band, matching the paper's neutral-linearity form
/// (e.g. −1.39/+1.07 dB). The caller chooses smoothed or unsmoothed input
/// and must label which one the numbers describe.
///
/// # Errors
/// Rejects invalid grids/bands and bands without samples.
pub fn linearity_extrema_db(
    frequencies_hz: &[f64],
    spl_db: &[f64],
    band_low_hz: f64,
    band_high_hz: f64,
    reference_db: f64,
) -> Result<(f64, f64), String> {
    validate_curve(frequencies_hz, spl_db)?;
    if !band_low_hz.is_finite()
        || !band_high_hz.is_finite()
        || band_low_hz <= 0.0
        || band_high_hz < band_low_hz
        || !reference_db.is_finite()
    {
        return Err("band must satisfy 0 < low <= high with a finite reference".into());
    }
    let mut extrema: Option<(f64, f64)> = None;
    for (&frequency, &level) in frequencies_hz.iter().zip(spl_db) {
        if (band_low_hz..=band_high_hz).contains(&frequency) {
            let deviation = level - reference_db;
            extrema = Some(match extrema {
                None => (deviation, deviation),
                Some((low, high)) => (low.min(deviation), high.max(deviation)),
            });
        }
    }
    extrema.ok_or_else(|| "evaluation band contains no samples".to_owned())
}

fn validate_curve(frequencies_hz: &[f64], spl_db: &[f64]) -> Result<(), String> {
    if frequencies_hz.is_empty() || frequencies_hz.len() != spl_db.len() {
        return Err("frequency and level grids must be non-empty and matched".into());
    }
    if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err("frequencies must be strictly increasing and positive".into());
    }
    if spl_db.iter().any(|level| !level.is_finite()) {
        return Err("levels must be finite".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitivity_is_an_energy_average_not_a_decibel_average() {
        let frequencies = [100.0, 200.0, 400.0, 800.0];
        let levels = [80.0, 90.0, 90.0, 70.0];
        // Band 150–500 keeps two 90 dB samples → exactly 90 dB.
        assert!(
            (reference_band_sensitivity_db(&frequencies, &levels, 150.0, 500.0).unwrap() - 90.0)
                .abs()
                < 1e-12
        );
        // 80 and 90 dB energy-average to 10·log10((10^8+10^9)/2) ≈ 87.4036,
        // not the arithmetic 85 dB.
        let mixed = reference_band_sensitivity_db(&frequencies, &levels, 100.0, 200.0).unwrap();
        assert!((mixed - 87.40362689494244).abs() < 1e-9, "mixed={mixed}");
        assert!(reference_band_sensitivity_db(&frequencies, &levels, 10.0, 50.0).is_err());
    }

    #[test]
    fn smoothing_preserves_flat_curves_and_averages_energy_in_window() {
        // 1/1-octave windows on an octave grid: flat magnitude 2 re 1 → 6.0206 dB.
        let frequencies: Vec<f64> = (0..8).map(|k| 100.0 * 2.0f64.powi(k)).collect();
        let flat = vec![2.0; frequencies.len()];
        let smoothed = fractional_octave_smooth_db(&frequencies, &flat, 48, 1.0).unwrap();
        for value in smoothed.iter().map(|value| value.unwrap()) {
            assert!((value - 6.020599913279624).abs() < 1e-12);
        }
        // A single spike spreads by energy: neighbors inside a wide window
        // rise. Half-octave spacing puts immediate neighbors (×√2) inside
        // the 1-octave window (half-width ×√2).
        let dense: Vec<f64> = (0..12)
            .map(|k| 100.0 * std::f64::consts::SQRT_2.powi(k))
            .collect();
        let mut spiked = vec![1.0; dense.len()];
        spiked[6] = 10.0;
        let wide = fractional_octave_smooth_db(&dense, &spiked, 1, 1.0).unwrap();
        assert!(wide[5].unwrap() > 0.0 && wide[7].unwrap() > 0.0);
        assert!(wide[6].unwrap() < 20.0);
        // All-zero inputs stay missing.
        let zeros = vec![0.0; frequencies.len()];
        assert!(
            fractional_octave_smooth_db(&frequencies, &zeros, 48, 1.0)
                .unwrap()
                .iter()
                .all(Option::is_none)
        );
        assert!(fractional_octave_smooth_db(&frequencies, &flat, 0, 1.0).is_err());
    }

    #[test]
    fn cutoffs_interpolate_in_log_frequency_and_never_extrapolate() {
        // Flat 90 dB in 100–1000 Hz, falling 12 dB/octave below 100 Hz.
        let frequencies = [25.0, 50.0, 100.0, 200.0, 400.0, 800.0];
        let levels = [66.0, 78.0, 90.0, 90.0, 90.0, 90.0];
        // −6 dB (84 dB) sits halfway in log-f between 50 (78) and 100 (90):
        // f = 50·√2 ≈ 70.71 Hz.
        let low = cutoff_frequency_hz(
            &frequencies,
            &levels,
            100.0,
            800.0,
            90.0,
            6.0,
            CutoffSide::Low,
        )
        .unwrap()
        .unwrap();
        assert!(
            (low - 50.0 * std::f64::consts::SQRT_2).abs() < 1e-9,
            "low={low}"
        );
        // No high-side fall inside the grid → None.
        assert_eq!(
            cutoff_frequency_hz(
                &frequencies,
                &levels,
                100.0,
                800.0,
                90.0,
                6.0,
                CutoffSide::High
            )
            .unwrap(),
            None
        );
        // Already below threshold at the band edge returns that sample.
        let drooping = [80.0, 80.0, 90.0, 90.0, 90.0, 90.0];
        assert_eq!(
            cutoff_frequency_hz(
                &frequencies,
                &drooping,
                25.0,
                800.0,
                90.0,
                6.0,
                CutoffSide::Low
            )
            .unwrap(),
            Some(25.0)
        );
    }

    #[test]
    fn impedance_minimum_reports_sampled_magnitude_and_phase() {
        let frequencies = [100.0, 1_000.0, 5_800.0, 10_000.0];
        let impedance = [[6.0, 2.0], [4.0, -1.0], [2.95, 0.0], [5.0, 3.0]];
        let (frequency, magnitude, phase) = impedance_minimum(&frequencies, &impedance).unwrap();
        assert_eq!(frequency, 5_800.0);
        assert!((magnitude - 2.95).abs() < 1e-12);
        assert!(phase.abs() < 1e-12);
        assert!(impedance_minimum(&frequencies, &[[f64::NAN, 0.0]; 4]).is_err());
    }

    #[test]
    fn linearity_extrema_are_relative_to_the_declared_reference() {
        let frequencies = [50.0, 100.0, 1_000.0, 10_000.0, 20_000.0];
        let levels = [70.0, 88.61, 90.07, 89.0, 60.0];
        let (low, high) =
            linearity_extrema_db(&frequencies, &levels, 50.0, 14_000.0, 90.0).unwrap();
        assert!((low + 20.0).abs() < 1e-12);
        assert!((high - 0.07).abs() < 1e-12);
        // Excluding the 50 Hz sample reproduces a −1.39/+0.07-style window.
        let (low, _) = linearity_extrema_db(&frequencies, &levels, 100.0, 14_000.0, 90.0).unwrap();
        assert!((low + 1.39).abs() < 1e-12);
    }
}
