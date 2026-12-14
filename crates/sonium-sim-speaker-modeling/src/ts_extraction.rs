//! Thiele-Small extraction from measured electrical impedance sweeps.
//!
//! This is the Tier C characterization step of
//! `crates/sonium-sim-speaker/fixtures/tierc/PROTOCOL.md`: free-air
//! (and optionally added-mass) impedance sweeps of the *actual unit
//! under test* are reduced to `Re`, `Fs`, `Qms/Qes/Qts`, `Le`, and —
//! with an added-mass sweep — `Mms`, `Cms`, `Vas`, `BL`, and `Rms`,
//! using the standard peak/bandwidth method. The lumped impedance
//! reconstructed from the estimate is compared against the sweep so
//! a bad extraction is visible as a fit residual, never silently
//! trusted.
//!
//! Method (all interpolations in log frequency):
//!
//! - `Fs` is the frequency of maximum `|Z|`, refined by a parabola
//!   through the peak and its neighbours.
//! - `Re` is the mean real part of `Z` over the five lowest swept
//!   frequencies: the motional real part vanishes as `ω²` toward DC,
//!   while `|Z|` keeps a motional-reactance bias of several percent
//!   even at `Fs/4`. If a DC resistance was measured with a
//!   multimeter, prefer it via [`ExtractionInputs::re_dc_ohm`].
//! - With `r0 = Zmax/Re`, the frequencies `f1 < Fs < f2` where
//!   `|Z| = Re·√r0` give `Qms = Fs·√r0/(f2−f1)`,
//!   `Qes = Qms/(r0−1)`, `Qts = Qms·Qes/(Qms+Qes)`.
//! - `Le` is a simple inductance (no semi-inductance/eddy model —
//!   the fit residual shows the cost). When `Mms` is known it is the
//!   median of `Im(Z_measured − BL²/Z_mech)/(2πf)` over
//!   500 Hz–2 kHz; otherwise it is the apparent inductance
//!   `Im(Z)/(2πf)` at a reference frequency above resonance, which
//!   retains motional contamination and must be read as such.
//! - Added mass `Δm` shifting resonance to `Fsa` gives
//!   `Mms = Δm/((Fs/Fsa)²−1)`, `Cms = 1/((2πFs)²·Mms)`,
//!   `Vas = ρc²·Sd²·Cms`, `BL = √(2π·Fs·Mms·Re/Qes)`,
//!   `Rms = 2π·Fs·Mms/Qms`.
//!
//! Failure behaviour is closed: sweeps that are too sparse, lack a
//! interior resonance peak, never cross the bandwidth level, or have
//! an added-mass peak at/above the free-air peak are errors.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// One measured impedance sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImpedancePoint {
    /// Frequency in Hz.
    pub frequency_hz: f64,
    /// Impedance magnitude in ohms.
    pub magnitude_ohm: f64,
    /// Impedance phase in degrees.
    pub phase_deg: f64,
}

impl ImpedancePoint {
    /// Complex impedance in ohms (`e^{+jωt}` convention).
    pub fn complex(&self) -> Complex64 {
        Complex64::from_polar(self.magnitude_ohm, self.phase_deg.to_radians())
    }
}

/// One parsed impedance sweep on a strictly increasing grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpedanceSweep {
    /// Samples in increasing frequency order.
    pub points: Vec<ImpedancePoint>,
}

impl ImpedanceSweep {
    /// Parse a REW/DATS-style text export.
    ///
    /// Data rows carry three numeric fields separated by tabs,
    /// commas, or spaces: frequency (Hz), magnitude (Ω), phase (deg).
    /// Comment lines starting with `*` or `#` and non-numeric header
    /// lines before the first data row are skipped; a malformed row
    /// after data has started is an error.
    ///
    /// # Errors
    /// Returns an error for fewer than 20 data rows, non-positive or
    /// non-finite values, or a grid that is not strictly increasing
    /// after sorting by frequency.
    pub fn parse_text_export(text: &str) -> Result<Self, String> {
        let mut points = Vec::new();
        let mut seen_data = false;
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim().trim_start_matches('*').trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = trimmed
                .split(|c: char| c == '\t' || c == ',' || c.is_whitespace())
                .filter(|field| !field.is_empty())
                .collect();
            if fields.len() < 3 {
                if seen_data {
                    return Err(format!("impedance row {} has too few fields", index + 1));
                }
                continue;
            }
            let parsed = (
                fields[0].parse::<f64>(),
                fields[1].parse::<f64>(),
                fields[2].parse::<f64>(),
            );
            let (Ok(frequency_hz), Ok(magnitude_ohm), Ok(phase_deg)) = parsed else {
                if seen_data {
                    return Err(format!("impedance row {} is not numeric", index + 1));
                }
                continue;
            };
            seen_data = true;
            if !frequency_hz.is_finite()
                || frequency_hz <= 0.0
                || !magnitude_ohm.is_finite()
                || magnitude_ohm <= 0.0
                || !phase_deg.is_finite()
            {
                return Err(format!(
                    "impedance row {} is not positive and finite",
                    index + 1
                ));
            }
            points.push(ImpedancePoint {
                frequency_hz,
                magnitude_ohm,
                phase_deg,
            });
        }
        points.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
        if points.len() < 20 {
            return Err("impedance sweep needs at least 20 data rows".into());
        }
        if points
            .windows(2)
            .any(|pair| pair[1].frequency_hz <= pair[0].frequency_hz)
        {
            return Err("impedance sweep frequencies must be strictly increasing".into());
        }
        Ok(Self { points })
    }

    /// Interpolated magnitude in ohms (log frequency).
    ///
    /// # Errors
    /// Returns an error outside the swept range; no extrapolation.
    pub fn magnitude_at(&self, target_hz: f64) -> Result<f64, String> {
        Ok(self.complex_at(target_hz)?.norm())
    }

    /// Interpolated complex impedance (log frequency, unwrapped phase).
    ///
    /// # Errors
    /// Returns an error for empty/malformed sweeps or outside the swept range; no extrapolation.
    pub fn complex_at(&self, target_hz: f64) -> Result<Complex64, String> {
        let first = self
            .points
            .first()
            .ok_or_else(|| "impedance sweep is empty".to_owned())?;
        let last = self
            .points
            .last()
            .ok_or_else(|| "impedance sweep is empty".to_owned())?;
        if !first.frequency_hz.is_finite()
            || first.frequency_hz <= 0.0
            || !last.frequency_hz.is_finite()
            || last.frequency_hz <= 0.0
        {
            return Err("impedance sweep endpoints must be finite and positive".into());
        }
        if !target_hz.is_finite() || target_hz < first.frequency_hz || target_hz > last.frequency_hz
        {
            return Err(format!(
                "frequency {target_hz} Hz outside swept {}-{} Hz range",
                first.frequency_hz, last.frequency_hz
            ));
        }
        let upper = self
            .points
            .partition_point(|point| point.frequency_hz <= target_hz);
        if upper == 0 {
            let z = first.complex();
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err("impedance sample is non-finite".into());
            }
            return Ok(z);
        }
        if upper >= self.points.len() {
            let z = last.complex();
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err("impedance sample is non-finite".into());
            }
            return Ok(z);
        }
        let lo = self.points[upper - 1];
        let hi = self.points[upper];
        if !lo.frequency_hz.is_finite()
            || lo.frequency_hz <= 0.0
            || !hi.frequency_hz.is_finite()
            || hi.frequency_hz <= lo.frequency_hz
            || !lo.magnitude_ohm.is_finite()
            || !hi.magnitude_ohm.is_finite()
            || !lo.phase_deg.is_finite()
            || !hi.phase_deg.is_finite()
        {
            return Err("impedance sweep contains malformed or unsorted samples".into());
        }
        let log_span = hi.frequency_hz.ln() - lo.frequency_hz.ln();
        let weight = (target_hz.ln() - lo.frequency_hz.ln()) / log_span;
        let magnitude = lo.magnitude_ohm + (hi.magnitude_ohm - lo.magnitude_ohm) * weight;
        // Unwrap the phase step in O(1) so large phase values never spin in a loop.
        let raw_delta = hi.phase_deg - lo.phase_deg;
        if !raw_delta.is_finite() {
            return Err("impedance phase difference overflowed".into());
        }
        let mut delta_phase = (raw_delta + 180.0).rem_euclid(360.0) - 180.0;
        if delta_phase == -180.0 && raw_delta > 0.0 {
            delta_phase = 180.0;
        }
        let phase = lo.phase_deg + delta_phase * weight;
        let z = Complex64::from_polar(magnitude, phase.to_radians());
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err("interpolated impedance is non-finite".into());
        }
        Ok(z)
    }

    /// Resonance peak: (frequency Hz, magnitude Ω), parabola-refined.
    ///
    /// # Errors
    /// Returns an error when the sweep is empty/malformed or the magnitude
    /// maximum sits on a sweep edge (resonance not captured interior to the sweep).
    pub fn resonance_peak(&self) -> Result<(f64, f64), String> {
        if self.points.len() < 3 {
            return Err("impedance sweep needs at least 3 points for resonance peak".into());
        }
        if self.points.iter().any(|p| {
            !p.frequency_hz.is_finite()
                || p.frequency_hz <= 0.0
                || !p.magnitude_ohm.is_finite()
                || p.magnitude_ohm <= 0.0
                || !p.phase_deg.is_finite()
        }) || self
            .points
            .windows(2)
            .any(|pair| pair[1].frequency_hz <= pair[0].frequency_hz)
        {
            return Err("impedance sweep must be finite, positive, and strictly increasing".into());
        }
        let peak_index = self
            .points
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.magnitude_ohm.total_cmp(&b.magnitude_ohm))
            .map(|(index, _)| index)
            .ok_or_else(|| "impedance sweep is empty".to_owned())?;
        if peak_index == 0 || peak_index + 1 >= self.points.len() {
            return Err("impedance peak is on a sweep edge; resonance not captured".into());
        }
        // Parabola through (ln f, |Z|) at the peak and its neighbours.
        let (x0, y0) = (
            self.points[peak_index - 1].frequency_hz.ln(),
            self.points[peak_index - 1].magnitude_ohm,
        );
        let (x1, y1) = (
            self.points[peak_index].frequency_hz.ln(),
            self.points[peak_index].magnitude_ohm,
        );
        let (x2, y2) = (
            self.points[peak_index + 1].frequency_hz.ln(),
            self.points[peak_index + 1].magnitude_ohm,
        );
        let denominator = (x0 - x1) * (x0 - x2) * (x1 - x2);
        if denominator == 0.0 || !denominator.is_finite() {
            return Ok((self.points[peak_index].frequency_hz, y1));
        }
        let a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator;
        let b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denominator;
        if !a.is_finite() || !b.is_finite() || a >= 0.0 {
            return Ok((self.points[peak_index].frequency_hz, y1));
        }
        let x_vertex = -b / (2.0 * a);
        let refined_hz = x_vertex.exp().clamp(
            self.points[peak_index - 1].frequency_hz,
            self.points[peak_index + 1].frequency_hz,
        );
        Ok((refined_hz, self.magnitude_at(refined_hz)?))
    }

    fn crossing(&self, level_ohm: f64, from_hz: f64, upward: bool) -> Result<f64, String> {
        // Walk from the peak outward to find the bracketing segment.
        let mut previous = (from_hz, self.magnitude_at(from_hz)?);
        let steps = 4000;
        let (start, end) = if upward {
            (from_hz, self.points.last().expect("non-empty").frequency_hz)
        } else {
            (
                from_hz,
                self.points.first().expect("non-empty").frequency_hz,
            )
        };
        for step in 1..=steps {
            let fraction = step as f64 / steps as f64;
            let frequency = (start.ln() + (end.ln() - start.ln()) * fraction).exp();
            let magnitude = self.magnitude_at(frequency)?;
            if (previous.1 - level_ohm) * (magnitude - level_ohm) <= 0.0
                && (previous.1 - magnitude).abs() > f64::EPSILON
            {
                let weight = (level_ohm - previous.1) / (magnitude - previous.1);
                return Ok((previous.0.ln() + (frequency.ln() - previous.0.ln()) * weight).exp());
            }
            previous = (frequency, magnitude);
        }
        Err("impedance never crosses the bandwidth level".into())
    }
}

/// Added-mass companion measurement for Vas/Mms extraction.
#[derive(Debug, Clone, PartialEq)]
pub struct AddedMassSweep {
    /// Mass added to the cone/dome in kilograms.
    pub added_mass_kg: f64,
    /// Impedance sweep with the mass attached, same conditions.
    pub sweep: ImpedanceSweep,
}

/// Inputs to one Thiele-Small extraction.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionInputs {
    /// Free-air sweep of the unit under test.
    pub free_air: ImpedanceSweep,
    /// Effective piston area in m² (needed for `Vas`).
    pub sd_m2: f64,
    /// Multimeter DC resistance when available (preferred over the
    /// sweep-plateau estimate).
    pub re_dc_ohm: Option<f64>,
    /// Added-mass sweep, when performed.
    pub added_mass: Option<AddedMassSweep>,
    /// Air density in kg/m³.
    pub air_density_kg_per_m3: f64,
    /// Sound speed in m/s.
    pub sound_speed_m_per_s: f64,
}

/// Extracted Thiele-Small parameters with fit quality.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThieleSmallEstimate {
    /// Voice-coil DC resistance in Ω.
    pub re_ohm: f64,
    /// Free-air resonance in Hz.
    pub fs_hz: f64,
    /// Mechanical Q.
    pub qms: f64,
    /// Electrical Q.
    pub qes: f64,
    /// Total Q.
    pub qts: f64,
    /// Voice-coil inductance in H (simple model; see module docs
    /// for the motional-contamination caveat without added mass).
    pub le_h: f64,
    /// Moving mass in kg (requires the added-mass sweep).
    pub mms_kg: Option<f64>,
    /// Suspension compliance in m/N (requires added mass).
    pub cms_m_per_n: Option<f64>,
    /// Equivalent compliance volume in m³ (requires added mass).
    pub vas_m3: Option<f64>,
    /// Force factor in T·m (requires added mass).
    pub bl_tm: Option<f64>,
    /// Mechanical resistance in kg/s (requires added mass).
    pub rms_kg_per_s: Option<f64>,
    /// Largest `|Z_model − Z_measured| / |Z_measured|` over
    /// 10–500 Hz reconstructed samples, when `Mms` is known.
    pub fit_residual_max_fraction_10_500hz: Option<f64>,
}

/// Lumped free-air impedance reconstructed from an estimate.
///
/// `Z(f) = Re + jωLe + BL² / (Rms + j(ωMms − 1/(ωCms)))`; radiation
/// loading is excluded (it is part of the enclosure/baffle model,
/// not the driver characterization).
///
/// # Errors
/// Returns an error when the estimate lacks added-mass parameters.
pub fn model_free_air_impedance(
    estimate: &ThieleSmallEstimate,
    frequency_hz: f64,
) -> Result<Complex64, String> {
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err("frequency must be finite and positive".into());
    }
    if !estimate.re_ohm.is_finite()
        || estimate.re_ohm <= 0.0
        || !estimate.le_h.is_finite()
        || estimate.le_h < 0.0
    {
        return Err("voice-coil resistance and inductance must be finite and physical".into());
    }
    let (Some(mms), Some(cms), Some(bl), Some(rms)) = (
        estimate.mms_kg,
        estimate.cms_m_per_n,
        estimate.bl_tm,
        estimate.rms_kg_per_s,
    ) else {
        return Err("estimate lacks added-mass parameters".into());
    };
    if !mms.is_finite()
        || mms <= 0.0
        || !cms.is_finite()
        || cms <= 0.0
        || !bl.is_finite()
        || !rms.is_finite()
        || rms < 0.0
    {
        return Err("mechanical Thiele-Small parameters must be finite and physical".into());
    }
    let omega = std::f64::consts::TAU * frequency_hz;
    let mechanical = Complex64::new(rms, omega * mms - 1.0 / (omega * cms));
    let z = Complex64::new(estimate.re_ohm, omega * estimate.le_h) + bl.powi(2) / mechanical;
    if !z.re.is_finite() || !z.im.is_finite() {
        return Err("modeled free-air impedance is non-finite".into());
    }
    Ok(z)
}

/// Extract Thiele-Small parameters from measured sweep(s).
///
/// # Errors
/// Returns an error for invalid inputs (non-positive `Sd`, air
/// properties, or added mass), an uncaptured resonance, missing
/// bandwidth crossings, an added-mass peak not below the free-air
/// peak, or a non-finite intermediate value.
pub fn estimate_thiele_small(inputs: &ExtractionInputs) -> Result<ThieleSmallEstimate, String> {
    if inputs.sd_m2 <= 0.0
        || !inputs.sd_m2.is_finite()
        || inputs.air_density_kg_per_m3 <= 0.0
        || !inputs.air_density_kg_per_m3.is_finite()
        || inputs.sound_speed_m_per_s <= 0.0
        || !inputs.sound_speed_m_per_s.is_finite()
    {
        return Err("extraction inputs must be positive and finite".into());
    }
    let (fs_hz, zmax_ohm) = inputs.free_air.resonance_peak()?;
    let re_ohm = match inputs.re_dc_ohm {
        Some(re) if re > 0.0 && re.is_finite() => re,
        Some(_) => return Err("supplied DC resistance is invalid".into()),
        None => {
            let lowest = &inputs.free_air.points[..5.min(inputs.free_air.points.len())];
            lowest.iter().map(|point| point.complex().re).sum::<f64>() / lowest.len() as f64
        }
    };
    if !re_ohm.is_finite() || re_ohm <= 0.0 || zmax_ohm <= re_ohm {
        return Err("could not establish Re below the impedance peak".into());
    }
    let r0 = zmax_ohm / re_ohm;
    let level = re_ohm * r0.sqrt();
    let f1 = inputs.free_air.crossing(level, fs_hz, false)?;
    let f2 = inputs.free_air.crossing(level, fs_hz, true)?;
    if f2 <= f1 {
        return Err("bandwidth crossings are inverted".into());
    }
    let qms = fs_hz * r0.sqrt() / (f2 - f1);
    let qes = qms / (r0 - 1.0);
    let qts = qms * qes / (qms + qes);
    // Provisional apparent inductance; refined below once the
    // motional parameters are known (added-mass path).
    let le_h = {
        let f_max = inputs
            .free_air
            .points
            .last()
            .expect("validated non-empty")
            .frequency_hz;
        let f_ref = (5.0 * fs_hz).max(1000.0).min(0.95 * f_max);
        let z_ref = inputs.free_air.complex_at(f_ref)?;
        let le = z_ref.im / (std::f64::consts::TAU * f_ref);
        if le.is_finite() && le > 0.0 { le } else { 0.0 }
    };

    let mut estimate = ThieleSmallEstimate {
        re_ohm,
        fs_hz,
        qms,
        qes,
        qts,
        le_h,
        mms_kg: None,
        cms_m_per_n: None,
        vas_m3: None,
        bl_tm: None,
        rms_kg_per_s: None,
        fit_residual_max_fraction_10_500hz: None,
    };
    if let Some(added) = &inputs.added_mass {
        if added.added_mass_kg <= 0.0 || !added.added_mass_kg.is_finite() {
            return Err("added mass must be positive and finite".into());
        }
        let (fsa_hz, _) = added.sweep.resonance_peak()?;
        if fsa_hz >= fs_hz {
            return Err("added-mass resonance is not below the free-air resonance".into());
        }
        let ratio = fs_hz / fsa_hz;
        let mms = added.added_mass_kg / (ratio * ratio - 1.0);
        let cms = 1.0 / ((std::f64::consts::TAU * fs_hz).powi(2) * mms);
        let vas = inputs.air_density_kg_per_m3
            * inputs.sound_speed_m_per_s.powi(2)
            * inputs.sd_m2.powi(2)
            * cms;
        let bl = (std::f64::consts::TAU * fs_hz * mms * re_ohm / qes).sqrt();
        let rms = std::f64::consts::TAU * fs_hz * mms / qms;
        estimate.mms_kg = Some(mms);
        estimate.cms_m_per_n = Some(cms);
        estimate.vas_m3 = Some(vas);
        estimate.bl_tm = Some(bl);
        estimate.rms_kg_per_s = Some(rms);
        // Refine Le from the motional residual now that the
        // mechanical side is known (median over 500 Hz-2 kHz).
        estimate.le_h = 0.0;
        let mut le_samples: Vec<f64> = Vec::new();
        for step in 0..=24 {
            let frequency =
                (500.0_f64.ln() + (2000.0_f64.ln() - 500.0_f64.ln()) * (step as f64 / 24.0)).exp();
            let measured = inputs.free_air.complex_at(frequency)?;
            let without_le = model_free_air_impedance(&estimate, frequency)?;
            let le = (measured - without_le).im / (std::f64::consts::TAU * frequency);
            if le.is_finite() && le > 0.0 {
                le_samples.push(le);
            }
        }
        if !le_samples.is_empty() {
            le_samples.sort_by(f64::total_cmp);
            estimate.le_h = le_samples[le_samples.len() / 2];
        }
        let mut worst = 0.0_f64;
        for step in 0..=60 {
            let frequency =
                (10.0_f64.ln() + (500.0_f64.ln() - 10.0_f64.ln()) * (step as f64 / 60.0)).exp();
            let measured = inputs.free_air.complex_at(frequency)?;
            let model = model_free_air_impedance(&estimate, frequency)?;
            worst = worst.max((model - measured).norm() / measured.norm());
        }
        estimate.fit_residual_max_fraction_10_500hz = Some(worst);
    }
    if ![
        estimate.re_ohm,
        estimate.fs_hz,
        estimate.qms,
        estimate.qes,
        estimate.qts,
    ]
    .iter()
    .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err("extraction produced a non-physical parameter".into());
    }
    Ok(estimate)
}

/// SHA-256 hex of `bytes` (session-file freezing, Tier C protocol).
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesize a free-air sweep from known lumped parameters.
    fn synthetic_sweep(
        re: f64,
        le: f64,
        bl: f64,
        mms: f64,
        cms: f64,
        rms: f64,
        added_mass_kg: f64,
    ) -> ImpedanceSweep {
        let mut points = Vec::new();
        for step in 0..=240 {
            let frequency =
                (5.0_f64.ln() + (4_000.0_f64.ln() - 5.0_f64.ln()) * step as f64 / 240.0).exp();
            let omega = std::f64::consts::TAU * frequency;
            let mechanical =
                Complex64::new(rms, omega * (mms + added_mass_kg) - 1.0 / (omega * cms));
            let z = Complex64::new(re, omega * le) + bl.powi(2) / mechanical;
            points.push(ImpedancePoint {
                frequency_hz: frequency,
                magnitude_ohm: z.norm(),
                phase_deg: z.arg().to_degrees(),
            });
        }
        ImpedanceSweep { points }
    }

    #[test]
    fn round_trip_recovers_known_thiele_small_parameters() {
        // DSA135-8-class synthetic truth (labelled synthetic fixture;
        // this tests extraction math, not a physical driver).
        let (re, le, bl, mms, cms): (f64, f64, f64, f64, f64) =
            (5.9, 0.78e-3, 6.22, 9.5e-3, 0.99e-3);
        let fs_true = 1.0 / (std::f64::consts::TAU * (mms * cms).sqrt());
        let rms_true = std::f64::consts::TAU * fs_true * mms / 2.04;
        let free_air = synthetic_sweep(re, le, bl, mms, cms, rms_true, 0.0);
        let added = synthetic_sweep(re, le, bl, mms, cms, rms_true, 10.0e-3);
        let estimate = estimate_thiele_small(&ExtractionInputs {
            free_air,
            sd_m2: 75.4e-4,
            re_dc_ohm: None,
            added_mass: Some(AddedMassSweep {
                added_mass_kg: 10.0e-3,
                sweep: added,
            }),
            air_density_kg_per_m3: 1.204,
            sound_speed_m_per_s: 343.0,
        })
        .unwrap();
        let rel = |a: f64, b: f64| (a - b).abs() / b;
        assert!(rel(estimate.re_ohm, re) < 0.03, "Re {}", estimate.re_ohm);
        assert!(rel(estimate.fs_hz, fs_true) < 0.01, "Fs {}", estimate.fs_hz);
        assert!(rel(estimate.qms, 2.04) < 0.06, "Qms {}", estimate.qms);
        let qes_true = std::f64::consts::TAU * fs_true * mms * re / bl.powi(2);
        assert!(rel(estimate.qes, qes_true) < 0.06, "Qes {}", estimate.qes);
        assert!(
            rel(estimate.mms_kg.unwrap(), mms) < 0.03,
            "Mms {:?}",
            estimate.mms_kg
        );
        assert!(
            rel(estimate.bl_tm.unwrap(), bl) < 0.04,
            "BL {:?}",
            estimate.bl_tm
        );
        let vas_true = 1.204 * 343.0_f64.powi(2) * 75.4e-4_f64.powi(2) * cms;
        assert!(
            rel(estimate.vas_m3.unwrap(), vas_true) < 0.05,
            "Vas {:?}",
            estimate.vas_m3
        );
        assert!(
            rel(estimate.le_h, le) < 0.15,
            "Le {} vs {le}",
            estimate.le_h
        );
        let residual = estimate.fit_residual_max_fraction_10_500hz.unwrap();
        assert!(residual < 0.05, "fit residual {residual}");
    }

    #[test]
    fn text_export_round_trip_and_fail_closed() {
        let sweep = synthetic_sweep(5.9, 0.78e-3, 6.22, 9.5e-3, 0.99e-3, 1.5, 0.0);
        let mut text = String::from("* Measurement data\nFreq[Hz]\t[Ohm]\tPhase[Deg]\n");
        for point in &sweep.points {
            text.push_str(&format!(
                "{:.3}\t{:.4}\t{:.2}\n",
                point.frequency_hz, point.magnitude_ohm, point.phase_deg
            ));
        }
        let parsed = ImpedanceSweep::parse_text_export(&text).unwrap();
        assert_eq!(parsed.points.len(), sweep.points.len());
        assert!(ImpedanceSweep::parse_text_export("1 2 3\n").is_err());
        assert!(parsed.magnitude_at(2.0).is_err());
        // Peak on the edge (monotonic sweep) is rejected.
        let edge = ImpedanceSweep {
            points: (0..30)
                .map(|i| ImpedancePoint {
                    frequency_hz: 10.0 + i as f64,
                    magnitude_ohm: 5.0 + i as f64,
                    phase_deg: 0.0,
                })
                .collect(),
        };
        assert!(edge.resonance_peak().is_err());
    }
}
