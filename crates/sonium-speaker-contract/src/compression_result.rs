//! Portable product compression curves versus frequency.
//!
//! Positive compression is `C = L_ref + 20·log10(V/Vref) − L` in dB;
//! negative values (expansion) are preserved. Samples without a finite
//! level on either curve stay `None`.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

/// Compression at one frequency for one test voltage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompressionSample {
    /// Frequency (Hz).
    pub frequency_hz: f64,
    /// Positive compression `C` (dB); negative means expansion.
    pub compression_db: f64,
    /// Signed hot-minus-extrapolated level (dB), equal to `−C`.
    pub signed_difference_db: f64,
    /// Test receiver level (dB re the curve reference pressure).
    pub test_level_db: f64,
    /// Linearly extrapolated level from the baseline curve (dB).
    pub extrapolated_level_db: f64,
}

/// One test-voltage compression curve against a declared baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompressionCurve {
    /// Result schema version, independent of solver schemas.
    pub schema_version: u32,
    /// Exact reduction method identifier.
    pub method: String,
    /// Shared frequency axis (Hz), strictly increasing.
    pub frequencies_hz: Vec<f64>,
    /// Baseline drive voltage (RMS V); only the ratio enters `C`, so a
    /// consistent peak pair gives identical results if labelled so in
    /// the parent provenance.
    pub baseline_voltage_v: f64,
    /// Test drive voltage in the same convention as the baseline.
    pub test_voltage_v: f64,
    /// Reference pressure for reported levels (Pa).
    pub reference_pressure_pa: f64,
    /// Per-frequency samples aligned with `frequencies_hz`.
    pub samples: Vec<Option<CompressionSample>>,
    /// Level-protocol limits (stimulus, dwell, thermal history owner).
    pub assumptions: Vec<String>,
}

impl CompressionCurve {
    /// The only method identifier this schema version accepts.
    pub const METHOD: &'static str = "voltage_ratio_level_difference_v1";

    /// Validates axes and recomputes compression from retained levels.
    ///
    /// # Errors
    /// Rejects unsupported schemas/methods, malformed axes, non-positive
    /// voltages/references, and samples inconsistent with their levels.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.method != Self::METHOD {
            return Err("unsupported compression schema or method".into());
        }
        if self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() != self.samples.len()
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.0)
            || self
                .frequencies_hz
                .windows(2)
                .any(|pair| pair[1] <= pair[0])
        {
            return Err("malformed compression frequency axis".into());
        }
        for value in [
            self.baseline_voltage_v,
            self.test_voltage_v,
            self.reference_pressure_pa,
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err("voltages and reference pressure must be positive".into());
            }
        }
        for (sample, &frequency) in self.samples.iter().zip(&self.frequencies_hz) {
            if let Some(sample) = sample {
                let consistent = sample.frequency_hz == frequency
                    && sample.compression_db.is_finite()
                    && sample.signed_difference_db.is_finite()
                    && sample.test_level_db.is_finite()
                    && sample.extrapolated_level_db.is_finite()
                    && (sample.compression_db
                        - (sample.extrapolated_level_db - sample.test_level_db))
                        .abs()
                        <= 1e-9 * (1.0 + sample.compression_db.abs())
                    && (sample.signed_difference_db + sample.compression_db).abs()
                        <= 1e-9 * (1.0 + sample.compression_db.abs());
                if !consistent {
                    return Err("compression sample inconsistent with its levels".into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_curve_round_trips_and_tampering_is_refused() {
        let curve = CompressionCurve {
            schema_version: 1,
            method: CompressionCurve::METHOD.to_owned(),
            frequencies_hz: vec![100.0, 200.0],
            baseline_voltage_v: 1.0,
            test_voltage_v: 2.0,
            reference_pressure_pa: 20e-6,
            samples: vec![
                Some(CompressionSample {
                    frequency_hz: 100.0,
                    compression_db: 1.5,
                    signed_difference_db: -1.5,
                    test_level_db: 90.0,
                    extrapolated_level_db: 91.5,
                }),
                None,
            ],
            assumptions: vec!["fixed-voltage sweeps".into()],
        };
        curve.validate().unwrap();
        let json = serde_json::to_string(&curve).unwrap();
        let restored: CompressionCurve = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, curve);

        let mut tampered = curve.clone();
        tampered.samples[0].unwrap().compression_db = 0.0;
        // CompressionSample is Copy; rebuild explicitly for mutation.
        tampered.samples[0] = Some(CompressionSample {
            compression_db: 0.0,
            ..curve.samples[0].unwrap()
        });
        assert!(tampered.validate().is_err());
        let mut tampered = curve;
        tampered.test_voltage_v = 0.0;
        assert!(tampered.validate().is_err());
    }
}
