//! Portable receiver-pressure harmonic distortion results.
//!
//! Phasors are RMS with `exp(+i omega t)`. Missing orders (above the
//! declared bandwidth or without source inputs) stay `None`; THD over a
//! truncated order set is a lower bound flagged by `thd_complete`.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

/// Receiver-pressure distortion at one fundamental frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureDistortionPoint {
    /// Result schema version, independent of solver schemas.
    pub schema_version: u32,
    /// Exact propagation/reduction method identifier.
    pub method: String,
    /// Fundamental frequency (Hz).
    pub fundamental_hz: f64,
    /// Declared propagation/measurement bandwidth limit (Hz).
    pub bandwidth_hz: f64,
    /// Highest harmonic order requested (≥ 2); vector index 0 is H1.
    pub max_order: usize,
    /// Coherent receiver RMS pressure per order (Pa), `None` when the
    /// order exceeds the bandwidth or a source input is absent.
    pub receiver_pressure_rms_pa: Vec<Option<[f64; 2]>>,
    /// Per-order level relative to the fundamental (dB); H1 is `Some(0)`.
    pub harmonic_db_re_fundamental: Vec<Option<f64>>,
    /// `sqrt(Σ|p_k|²)/|p_1|` over covered orders `k ≥ 2`.
    pub thd_fraction: f64,
    /// THD in percent (`100 · thd_fraction`).
    pub thd_percent: f64,
    /// `true` only when every order `2..=max_order` is covered.
    pub thd_complete: bool,
    /// Covered harmonic orders in the THD sum (ascending, ≥ 2).
    pub covered_orders: Vec<usize>,
    /// Limits preventing treatment as measured-speaker qualification.
    pub assumptions: Vec<String>,
}

impl PressureDistortionPoint {
    /// The only method identifier this schema version accepts.
    pub const METHOD: &'static str = "per_harmonic_transfer_coherent_sum_v1";

    /// Validates shapes and recomputes every derived value from the
    /// retained receiver pressures.
    ///
    /// # Errors
    /// Rejects unsupported schemas/methods, malformed axes, non-finite
    /// phasors, and THD/level/coverage values inconsistent with the
    /// pressures and bandwidth.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.method != Self::METHOD {
            return Err("unsupported pressure distortion schema or method".into());
        }
        if !self.fundamental_hz.is_finite()
            || self.fundamental_hz <= 0.0
            || !self.bandwidth_hz.is_finite()
            || self.bandwidth_hz < self.fundamental_hz
            || self.max_order < 2
            || self.receiver_pressure_rms_pa.len() != self.max_order
            || self.harmonic_db_re_fundamental.len() != self.max_order
        {
            return Err("malformed pressure distortion axes".into());
        }
        for (index, pressure) in self.receiver_pressure_rms_pa.iter().enumerate() {
            let frequency = self.fundamental_hz * (index + 1) as f64;
            if frequency > self.bandwidth_hz && pressure.is_some() {
                return Err("pressure retained above the declared bandwidth".into());
            }
            if let Some([re, im]) = pressure
                && (!re.is_finite() || !im.is_finite())
            {
                return Err("non-finite receiver pressure".into());
            }
        }
        let fundamental = self.receiver_pressure_rms_pa[0]
            .ok_or("fundamental receiver pressure is unavailable")?;
        let fundamental_magnitude = fundamental[0].hypot(fundamental[1]);
        if fundamental_magnitude <= 0.0 || !fundamental_magnitude.is_finite() {
            return Err("fundamental receiver pressure must be non-zero".into());
        }
        let mut covered: Vec<usize> = Vec::new();
        let mut harmonic_power = 0.0;
        for (index, (pressure, level)) in self
            .receiver_pressure_rms_pa
            .iter()
            .zip(&self.harmonic_db_re_fundamental)
            .enumerate()
        {
            match (pressure, level) {
                (Some([re, im]), db) => {
                    let ratio = re.hypot(*im) / fundamental_magnitude;
                    let consistent = if index == 0 {
                        *db == Some(0.0)
                    } else if ratio > 0.0 {
                        let expected = 20.0 * ratio.log10();
                        db.is_some_and(|value| {
                            value.is_finite()
                                && (value - expected).abs() <= 1e-9 * (1.0 + expected.abs())
                        })
                    } else {
                        // Zero pressure has no finite level; JSON cannot
                        // carry -infinity, so the level stays absent.
                        db.is_none()
                    };
                    if !consistent {
                        return Err("harmonic level inconsistent with receiver pressure".into());
                    }
                    if index >= 1 {
                        covered.push(index + 1);
                        harmonic_power += re * re + im * im;
                    }
                }
                (None, None) => {}
                (None, Some(_)) => {
                    return Err("pressure/level availability disagree".into());
                }
            }
        }
        let thd = harmonic_power.sqrt() / fundamental_magnitude;
        if !self.thd_fraction.is_finite()
            || (self.thd_fraction - thd).abs() > 1e-12 * (1.0 + thd)
            || (self.thd_percent - 100.0 * self.thd_fraction).abs()
                > 1e-9 * (1.0 + self.thd_percent.abs())
            || self.covered_orders != covered
            || self.thd_complete != (covered.len() == self.max_order - 1)
        {
            return Err("THD or coverage inconsistent with receiver pressures".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point() -> PressureDistortionPoint {
        PressureDistortionPoint {
            schema_version: 1,
            method: PressureDistortionPoint::METHOD.to_owned(),
            fundamental_hz: 100.0,
            bandwidth_hz: 20_000.0,
            max_order: 3,
            receiver_pressure_rms_pa: vec![Some([2.0, 0.0]), Some([0.0, 0.01]), Some([0.0, 0.0])],
            harmonic_db_re_fundamental: vec![Some(0.0), Some(20.0 * (0.005f64).log10()), None],
            thd_fraction: 0.005,
            thd_percent: 0.5,
            thd_complete: true,
            covered_orders: vec![2, 3],
            assumptions: vec!["assumed inputs".into()],
        }
    }

    #[test]
    fn valid_point_round_trips_and_tampering_is_refused() {
        let valid = point();
        valid.validate().unwrap();
        let json = serde_json::to_string(&valid).unwrap();
        let restored: PressureDistortionPoint = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, valid);
        restored.validate().unwrap();

        let mut tampered = valid.clone();
        tampered.thd_percent = 0.1;
        assert!(tampered.validate().is_err());
        let mut tampered = valid.clone();
        tampered.covered_orders = vec![2];
        assert!(tampered.validate().is_err());
        let mut tampered = valid.clone();
        tampered.bandwidth_hz = 250.0; // H3 at 300 Hz retained above band
        assert!(tampered.validate().is_err());
        let mut tampered = valid;
        tampered.harmonic_db_re_fundamental[1] = Some(-20.0);
        assert!(tampered.validate().is_err());
    }
}
