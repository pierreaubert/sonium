//! Reproducible finite-band impulse and cumulative-tail spectral analysis contracts.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

/// Explicit sampled-record and cumulative-tail window choices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecayConfig {
    /// Even power-of-two inverse-DFT length, at most 65536 samples.
    pub fft_len: usize,
    /// Record sample defining time zero for displayed tail starts.
    /// This is a processing reference, not an inferred physical arrival.
    pub reference_sample: usize,
    /// Increasing tail cutoffs relative to the reference, beginning with zero.
    pub tail_start_samples: Vec<usize>,
    /// Exclusive record endpoint; no tail wraps into the next DFT period.
    pub record_end_sample: usize,
    /// Half-cosine fall to zero over this many samples at the fixed endpoint.
    /// Zero requests an explicit rectangular endpoint.
    pub end_taper_samples: usize,
    /// Half-cosine frequency taper at each acquired-band edge; zero disables it.
    pub band_taper_bins: usize,
    /// Display-only floor relative to the first tail's spectral peak, in dB.
    pub floor_db: f64,
}

impl DecayConfig {
    /// Resolves exact positive Fourier bins on a uniform acquired frequency axis.
    ///
    /// DC, Nyquist and every bin outside the acquired band are explicitly zero.
    /// The acquired band must lie strictly below Nyquist; no interpolation occurs.
    ///
    /// # Errors
    /// Rejects invalid windows, irregular/off-bin frequencies and Nyquist overflow.
    pub fn spectral_bins(&self, frequencies: &[f64]) -> Result<(f64, Vec<usize>), String> {
        self.validate(frequencies.len())?;
        let spacing = frequencies[1] - frequencies[0];
        if !spacing.is_finite() || spacing <= 0. {
            return Err("Decay analysis requires uniform positive Fourier-bin acquisition".into());
        }
        let mut bins = Vec::with_capacity(frequencies.len());
        for (i, f) in frequencies.iter().enumerate() {
            let index = (f / spacing).round();
            if !f.is_finite()
                || *f <= 0.
                || !index.is_finite()
                || index < 1.
                || index >= (self.fft_len / 2) as f64
                || (f - index * spacing).abs() > 1e-8 * spacing
                || i > 0 && ((*f - frequencies[i - 1]) - spacing).abs() > 1e-8 * spacing
            {
                return Err("Decay analysis requires consecutive uniform Fourier bins strictly between DC and Nyquist; complex interpolation is unavailable".into());
            }
            bins.push(index as usize);
        }
        if !(spacing * self.fft_len as f64).is_finite() {
            return Err("Decay sample rate is not finite".into());
        }
        Ok((spacing, bins))
    }

    /// Checks window bounds and bounded processing/display work.
    ///
    /// # Errors
    /// Rejects invalid FFT sizes, windows, time order, floors or output budgets.
    pub fn validate(&self, frequency_count: usize) -> Result<(), String> {
        if !(16..=65536).contains(&self.fft_len)
            || !self.fft_len.is_power_of_two()
            || frequency_count < 3
            || self.tail_start_samples.is_empty()
            || self.tail_start_samples.len() > 256
            || self.tail_start_samples[0] != 0
            || self.tail_start_samples.windows(2).any(|w| w[0] >= w[1])
            || self.reference_sample >= self.record_end_sample
            || self.record_end_sample > self.fft_len
            || self
                .tail_start_samples
                .iter()
                .any(|s| *s >= self.record_end_sample - self.reference_sample)
            || self.end_taper_samples > self.record_end_sample - self.reference_sample
            || self.end_taper_samples == 1
            || self.band_taper_bins > frequency_count / 2
            || !self.floor_db.is_finite()
            || !(-300. ..0.).contains(&self.floor_db)
            || frequency_count
                .checked_mul(self.tail_start_samples.len())
                .is_none_or(|n| n > 1_048_576)
        {
            return Err(
                "Invalid or over-budget impulse/cumulative-decay window configuration".into(),
            );
        }
        Ok(())
    }
}

/// Finite-band discrete impulse coefficients and cumulative-tail transfer magnitudes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecayAnalysis {
    /// Algorithm/contract version.
    pub schema_version: u32,
    /// Exact transform and window interpretation.
    pub method: String,
    /// Original processing choices.
    pub config: DecayConfig,
    /// Sample rate derived from FFT length times acquired frequency spacing.
    pub sample_rate_hz: f64,
    /// Acquired spacing; one periodic inverse-transform record lasts 1/spacing.
    pub frequency_spacing_hz: f64,
    /// Preserved positive-frequency acquisition bins; no complex interpolation.
    pub frequencies_hz: Vec<f64>,
    /// Applied frequency-band edge weights, including explicit zero edges.
    pub band_weights: Vec<f64>,
    /// Transfer coefficients for a one-volt, one-sample input pulse, in Pa/V.
    /// The inverse DFT includes 1/N; these are not continuous-time Dirac units.
    pub impulse_pa_per_v: Vec<f64>,
    /// Tail cutoffs in seconds relative to the configured processing reference.
    pub tail_times_s: Vec<f64>,
    /// Tail by acquired frequency: magnitude of partial transfer, in Pa/V.
    /// No tone-amplitude, RMS, factor-of-two or window-gain correction applies.
    pub tail_magnitude_pa_per_v: Vec<Vec<f64>>,
    /// Display levels relative to the first tail's global peak, with floor only.
    /// Positive values from later interference are retained.
    pub tail_level_db: Vec<Vec<f64>>,
    /// First tail's global spectral peak, in Pa/V.
    pub normalization_pa_per_v: f64,
    /// Numerical inverse/forward transform reconstruction error, not convergence.
    pub transform_relative_error: f64,
    /// Energy before the requested processing reference, divided by record energy.
    pub pre_reference_energy_fraction: f64,
    /// Energy in the final tenth of the periodic record, divided by total energy.
    /// A diagnostic only; it is not a causality or record-convergence gate.
    pub late_record_energy_fraction: f64,
    /// Explicit bandwidth, periodicity, window and physical-model limitations.
    pub assumptions: Vec<String>,
}

impl DecayAnalysis {
    /// Validates bounded saved arrays and their declared processing/display references.
    ///
    /// This checks an artifact's structure and consistency, not its physics or
    /// agreement with the parent complex response.
    ///
    /// # Errors
    /// Rejects unsupported methods, malformed axes/arrays and inconsistent levels.
    pub fn validate(&self) -> Result<(), String> {
        let (spacing, _) = self.config.spectral_bins(&self.frequencies_hz)?;
        let nf = self.frequencies_hz.len();
        let nt = self.config.tail_start_samples.len();
        if self.schema_version != 1
            || self.method != "hermitian_ifft_1_over_n_then_fixed_end_cumulative_tail_fft_v1"
            || self.impulse_pa_per_v.len() != self.config.fft_len
            || self.impulse_pa_per_v.iter().any(|v| !v.is_finite())
            || !self.sample_rate_hz.is_finite()
            || self.sample_rate_hz <= 0.
            || (self.sample_rate_hz - spacing * self.config.fft_len as f64).abs()
                > 1e-10 * self.sample_rate_hz
            || self.frequency_spacing_hz != spacing
            || self.band_weights.len() != nf
            || self
                .band_weights
                .iter()
                .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
            || self.tail_times_s.len() != nt
            || self.tail_magnitude_pa_per_v.len() != nt
            || self.tail_level_db.len() != nt
            || !self.normalization_pa_per_v.is_finite()
            || self.normalization_pa_per_v <= 0.
            || !self.transform_relative_error.is_finite()
            || !(0. ..=1e-10).contains(&self.transform_relative_error)
            || [
                self.pre_reference_energy_fraction,
                self.late_record_energy_fraction,
            ]
            .iter()
            .any(|v| !v.is_finite() || !(0. ..=1. + 1e-12).contains(v))
        {
            return Err("Malformed or unsupported receiver decay artifact".into());
        }
        let peak = self.tail_magnitude_pa_per_v[0]
            .iter()
            .copied()
            .fold(0., f64::max);
        if (peak - self.normalization_pa_per_v).abs() > 1e-10 * self.normalization_pa_per_v {
            return Err("Receiver decay normalization differs from its first tail peak".into());
        }
        for (row, (&time, &offset)) in self
            .tail_times_s
            .iter()
            .zip(&self.config.tail_start_samples)
            .enumerate()
        {
            if !time.is_finite()
                || (time - offset as f64 / self.sample_rate_hz).abs() > 1e-12
                || self.tail_magnitude_pa_per_v[row].len() != nf
                || self.tail_level_db[row].len() != nf
            {
                return Err("Receiver decay axes and array shapes disagree".into());
            }
            for (&m, &db) in self.tail_magnitude_pa_per_v[row]
                .iter()
                .zip(&self.tail_level_db[row])
            {
                let expected = if m == 0. {
                    self.config.floor_db
                } else {
                    (20. * (m.log10() - self.normalization_pa_per_v.log10()))
                        .max(self.config.floor_db)
                };
                if !m.is_finite() || m < 0. || !db.is_finite() || (db - expected).abs() > 1e-8 {
                    return Err(
                        "Receiver decay magnitude/level data is invalid or inconsistent".into(),
                    );
                }
            }
        }
        Ok(())
    }
}
