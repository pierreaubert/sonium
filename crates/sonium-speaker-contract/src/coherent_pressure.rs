//! Coherent source sums and immutable receiver transfer samples.
//!
//! Aperture-average pressures are mechanical loading quantities. Receiver
//! pressures are observations at explicit coordinates; these types never
//! substitute one for the other. All amplitudes use RMS exp(+i omega t).

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// A coherent pressure sum with its natural source scale and cancellation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoherentPressureSum {
    /// Complex sum of the source contributions, RMS pascals.
    pub pressure_rms_pa: [f64; 2],
    /// Sum of source magnitudes, in pascals; distinct from coherent pressure.
    pub source_magnitude_sum_pa: f64,
    /// Sum-of-magnitudes divided by coherent magnitude; absent at zero/overflow.
    pub condition_number: Option<f64>,
    /// Twenty log10 of that ratio; absent at zero coherent pressure.
    pub cancellation_db: Option<f64>,
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0_f64;
    let mut correction = 0.;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

/// Sums finite coherent source pressures without inventing values at exact nulls.
///
/// Real/imaginary parts use compensated summation. Cancellation describes the
/// conditioning of this sum, not a numerical-error bound or an acceptance gate.
/// Zero signal and complete cancellation both have no finite condition number;
/// `source_magnitude_sum_pa` distinguishes them. No pressure/load is clipped.
///
/// # Errors
/// Rejects empty/oversized source sets, nonfinite inputs or unrepresentable sums.
pub fn sum_coherent_pressures(contributions: &[[f64; 2]]) -> Result<CoherentPressureSum, String> {
    if !(1..=64).contains(&contributions.len())
        || contributions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("coherent pressure requires 1..64 finite complex contributions".into());
    }
    let re = compensated_sum(contributions.iter().map(|p| p[0]));
    let im = compensated_sum(contributions.iter().map(|p| p[1]));
    let scale = compensated_sum(contributions.iter().map(|p| p[0].hypot(p[1])));
    let magnitude = re.hypot(im);
    if !re.is_finite() || !im.is_finite() || !scale.is_finite() || !magnitude.is_finite() {
        return Err("coherent pressure exceeds finite representation".into());
    }
    let (condition_number, cancellation_db) = if magnitude > 0. {
        let ratio = scale / magnitude;
        (
            ratio.is_finite().then_some(ratio),
            Some(20. * (scale.log10() - magnitude.log10())),
        )
    } else {
        (None, None)
    };
    Ok(CoherentPressureSum {
        pressure_rms_pa: [re, im],
        source_magnitude_sum_pa: scale,
        condition_number,
        cancellation_db,
    })
}

/// Content-addressed unit-volume-flow pressure at explicit exterior receivers.
///
/// This is a computed linear transfer sample, not a pre-solve operator-cache key
/// or physical/mesh qualification. Source order and coordinates are immutable
/// under its content hash; callers retain solver/input provenance separately.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExteriorReceiverTransfer {
    /// Wire schema, currently one.
    pub schema_version: u32,
    /// SHA-256 of frequency, ordered identities, coordinates and transfer values.
    pub content_sha256: String,
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// All physical source identities in transfer-column order.
    pub source_ids: Vec<String>,
    /// Physical observation coordinates, in meters.
    pub positions_m: Vec<[f64; 3]>,
    /// Source by receiver pressure per outward RMS volume flow, Pa s/m³.
    pub pressure_per_volume_flow_pa_s_per_m3: Vec<Vec<[f64; 2]>>,
}

impl ExteriorReceiverTransfer {
    /// Creates and fingerprints finite unit-source receiver responses.
    ///
    /// # Errors
    /// Rejects invalid frequency, duplicate/empty sources, malformed axes,
    /// nonfinite values or more than 64 sources/4096 receivers.
    pub fn new(
        frequency_hz: f64,
        source_ids: Vec<String>,
        positions_m: Vec<[f64; 3]>,
        pressure_per_volume_flow_pa_s_per_m3: Vec<Vec<[f64; 2]>>,
    ) -> Result<Self, String> {
        let mut result = Self {
            schema_version: 1,
            content_sha256: String::new(),
            frequency_hz,
            source_ids,
            positions_m,
            pressure_per_volume_flow_pa_s_per_m3,
        };
        result.check_axes()?;
        result.content_sha256 = result.fingerprint()?;
        Ok(result)
    }

    fn check_axes(&self) -> Result<(), String> {
        let sources = self.source_ids.len();
        let receivers = self.positions_m.len();
        if self.schema_version != 1
            || !self.frequency_hz.is_finite()
            || self.frequency_hz <= 0.
            || !(1..=64).contains(&sources)
            || !(1..=4096).contains(&receivers)
            || self.source_ids.iter().any(|s| s.trim().is_empty())
            || self.source_ids.iter().collect::<BTreeSet<_>>().len() != sources
            || self.positions_m.iter().flatten().any(|v| !v.is_finite())
            || self.pressure_per_volume_flow_pa_s_per_m3.len() != sources
            || self
                .pressure_per_volume_flow_pa_s_per_m3
                .iter()
                .any(|row| row.len() != receivers || row.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("receiver transfer requires valid frequency, exact finite axes and unique sources within 64/4096 bounds".into());
        }
        Ok(())
    }

    fn fingerprint(&self) -> Result<String, String> {
        let bytes = serde_json::to_vec(&(
            self.frequency_hz,
            &self.source_ids,
            &self.positions_m,
            &self.pressure_per_volume_flow_pa_s_per_m3,
        ))
        .map_err(|e| e.to_string())?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    /// Checks axes and exact content identity before reusing a sampled transfer.
    ///
    /// # Errors
    /// Rejects invalid axes, unsupported schema or changed content/identity.
    pub fn validate(&self) -> Result<(), String> {
        self.check_axes()?;
        if self.content_sha256 != self.fingerprint()? {
            return Err("receiver transfer content identity mismatch".into());
        }
        Ok(())
    }

    /// Composes signed complex source flows and returns each receiver's cancellation.
    ///
    /// Source identities must match exactly; no implicit reordering or omitted
    /// source is allowed. Flows are outward RMS m³/s in exp(+i omega t).
    ///
    /// # Errors
    /// Rejects altered transfers, mismatched source coverage, nonfinite flows
    /// and unrepresentable contributions or coherent sums.
    pub fn compose(
        &self,
        source_ids: &[String],
        flows_rms_m3_per_s: &[[f64; 2]],
    ) -> Result<Vec<CoherentPressureSum>, String> {
        self.validate()?;
        if source_ids != self.source_ids
            || flows_rms_m3_per_s.len() != self.source_ids.len()
            || flows_rms_m3_per_s.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(
                "receiver transfer requires exact ordered finite source-flow coverage".into(),
            );
        }
        (0..self.positions_m.len())
            .map(|r| {
                let terms: Vec<_> = flows_rms_m3_per_s
                    .iter()
                    .enumerate()
                    .map(|(s, q)| {
                        let h = self.pressure_per_volume_flow_pa_s_per_m3[s][r];
                        let p = Complex64::new(h[0], h[1]) * Complex64::new(q[0], q[1]);
                        [p.re, p.im]
                    })
                    .collect();
                sum_coherent_pressures(&terms)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherent_sums_preserve_nulls_phase_and_small_residuals() {
        let cancelled = sum_coherent_pressures(&[[1., 0.], [-1., 0.]]).expect("null");
        assert_eq!(cancelled.pressure_rms_pa, [0., 0.]);
        assert_eq!(cancelled.source_magnitude_sum_pa, 2.);
        assert!(cancelled.condition_number.is_none() && cancelled.cancellation_db.is_none());
        assert!(
            serde_json::to_string(&cancelled)
                .expect("finite JSON")
                .contains("null")
        );
        let stable =
            sum_coherent_pressures(&[[1e16, 0.], [1., 0.], [-1e16, 0.]]).expect("compensated");
        assert_eq!(stable.pressure_rms_pa, [1., 0.]);
        let partial = sum_coherent_pressures(&[[1., 0.], [-0.999, 0.]]).expect("partial");
        let rotated =
            sum_coherent_pressures(&[[3., 4.], [-2.997, -3.996]]).expect("scaled/rotated");
        assert!((partial.condition_number.expect("finite") - 1999.).abs() < 1e-8);
        assert!(
            (partial.cancellation_db.expect("finite") - rotated.cancellation_db.expect("finite"))
                .abs()
                < 1e-9
        );
        assert!(sum_coherent_pressures(&[]).is_err());
        assert!(sum_coherent_pressures(&[[f64::NAN, 0.]]).is_err());
        assert!(sum_coherent_pressures(&[[1e308, 0.], [1e308, 0.]]).is_err());
    }

    #[test]
    fn receiver_transfer_is_ordered_content_checked_and_linear() {
        let ids = vec!["driver".into(), "port".into()];
        let transfer = ExteriorReceiverTransfer::new(
            50.,
            ids.clone(),
            vec![[0., 0., 2.]],
            vec![vec![[1., 1.]], vec![[-1., -1.]]],
        )
        .expect("basis");
        let result = transfer
            .compose(&ids, &[[2., 0.], [1., 0.]])
            .expect("compose");
        assert_eq!(result[0].pressure_rms_pa, [1., 1.]);
        assert!((result[0].condition_number.expect("finite") - 3.).abs() < 1e-14);
        let mut altered = transfer.clone();
        altered.positions_m[0][2] = 3.;
        assert!(altered.validate().is_err());
        assert!(
            transfer
                .compose(&["port".into(), "driver".into()], &[[2., 0.], [1., 0.]])
                .is_err()
        );
        assert!(
            ExteriorReceiverTransfer::new(
                50.,
                vec!["a".into(), "a".into()],
                vec![[0., 0., 2.]],
                vec![vec![[1., 0.]]; 2]
            )
            .is_err()
        );
        let restored: ExteriorReceiverTransfer =
            serde_json::from_str(&serde_json::to_string(&transfer).expect("encode"))
                .expect("decode");
        restored.validate().expect("identity survives roundtrip");
    }
}
