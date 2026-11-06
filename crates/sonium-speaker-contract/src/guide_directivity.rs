//! On-axis normalized guide far fields and sampled minus-six-decibel beamwidth.

// Rust guideline compliant 2026-10-09

use crate::{angular_response::RelativePressure, guide::GuideRun};
use serde::{Deserialize, Serialize};

/// First outward minus-six-decibel crossing, or an explicit unavailable state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GuideBeamwidth {
    /// Full axisymmetric width from twice the interpolated polar half-angle.
    Crossing {
        full_degrees: f64,
        /// Saved polar samples bracketing entry below the threshold.
        half_angle_bracket_degrees: [f64; 2],
    },
    /// No sample below the threshold in the saved forward hemisphere.
    NoCrossingInHemisphere,
    /// On-axis coefficient is exactly zero, so the normalization is undefined.
    NoOnAxisReference,
}

/// One saved-frequency normalized polar row and explicit beam topology diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideDirectivityPoint {
    pub frequency_hz: f64,
    /// Unclipped on-axis relative pressure levels; exact nulls remain distinct.
    pub levels: Vec<RelativePressure>,
    pub beamwidth: GuideBeamwidth,
    /// Sampled above-threshold regions entered after the central region is left.
    /// Zero for a single sampled lobe; absent without an on-axis reference.
    pub additional_above_threshold_regions: Option<usize>,
    /// First sampled maximum angle; ties retain the smallest polar angle.
    pub peak_polar_angle_degrees: f64,
    /// Positive values expose off-axis maxima rather than renormalizing them away.
    pub peak_relative_db: Option<f64>,
}

/// Saved axisymmetric infinite-baffle far-field directivity, without finite-range SPL claims.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideDirectivity {
    pub schema_version: u32,
    /// Saved polar angles from the mouth normal; 0..90 degrees.
    pub polar_angles_degrees: Vec<f64>,
    pub points: Vec<GuideDirectivityPoint>,
    pub scope: String,
}

fn log_magnitude(p: [f64; 2]) -> Option<f64> {
    let scale = p[0].abs().max(p[1].abs());
    (scale > 0.).then(|| scale.log10() + (p[0] / scale).hypot(p[1] / scale).log10())
}

impl GuideDirectivity {
    /// Derives sampled angular metrics from an original validated saved guide run.
    ///
    /// # Errors
    /// Rejects invalid originals, missing infinite-baffle fields and inconsistent angle grids.
    pub fn from_run(run: &GuideRun) -> Result<Self, String> {
        run.validate()?;
        let mut angles = None;
        let mut frequencies = vec![];
        let mut values = vec![];
        for p in &run.result.points {
            let d = p
                .baffled_radiation
                .as_ref()
                .ok_or("Guide directivity requires retained infinite-baffle far fields")?;
            if angles
                .as_ref()
                .is_some_and(|a| a != &d.far_field_angles_degrees)
            {
                return Err("Saved guide angle grids differ".into());
            }
            angles = Some(d.far_field_angles_degrees.clone());
            frequencies.push(p.frequency_hz);
            values.push(d.far_field_pressure_radius_product_pa_m.clone());
        }
        Self::from_samples(
            &frequencies,
            &angles.ok_or("Missing guide angle grid")?,
            &values,
        )
    }

    /// Normalizes complex far coefficients and finds the first sampled threshold departure.
    ///
    /// Threshold is exactly −6 dB pressure relative to on-axis, not −3 dB power.
    /// A crossing enters a strictly below-threshold sample after the initial
    /// at-or-above region. Its angle interpolates linearly in pressure magnitude,
    /// never in dB. Exact zero endpoints remain usable. Extra sampled regions
    /// and an off-axis maximum remain explicit. No crossing is replaced by 180°.
    ///
    /// # Errors
    /// Rejects nonfinite coefficients, inconsistent shapes, unordered positive
    /// 1..128 frequencies or unordered 2..2881 polar angles not spanning 0..90°.
    pub fn from_samples(
        frequencies: &[f64],
        angles: &[f64],
        coefficients: &[Vec<[f64; 2]>],
    ) -> Result<Self, String> {
        if !(1..=128).contains(&frequencies.len())
            || coefficients.len() != frequencies.len()
            || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.)
            || frequencies.windows(2).any(|w| w[0] >= w[1])
            // Fourfold postprocessing refinement of the largest saved 720-interval grid.
            || !(2..=2881).contains(&angles.len())
            || angles[0] != 0.
            || angles[angles.len() - 1] != 90.
            || angles.iter().any(|a| !a.is_finite())
            || angles.windows(2).any(|w| w[0] >= w[1])
            || coefficients.iter().any(|row| {
                row.len() != angles.len() || row.iter().flatten().any(|p| !p.is_finite())
            })
        {
            return Err("Guide directivity requires ordered finite frequencies, a 0..90 degree polar grid and matching finite complex coefficients".into());
        }
        let mut points = vec![];
        for (&frequency_hz, row) in frequencies.iter().zip(coefficients) {
            let logs = row.iter().map(|&p| log_magnitude(p)).collect::<Vec<_>>();
            let reference = logs[0];
            let levels = logs
                .iter()
                .map(|value| match (reference, *value) {
                    (None, _) => RelativePressure::NoReference,
                    (Some(_), None) => RelativePressure::ZeroPressure,
                    (Some(r), Some(v)) => RelativePressure::Level(20. * (v - r)),
                })
                .collect::<Vec<_>>();
            let mut peak = 0;
            for i in 1..logs.len() {
                if logs[i] > logs[peak] {
                    peak = i
                }
            }
            let (beamwidth, additional) = if let Some(r) = reference {
                // −6 dB pressure is log10 magnitude r−6/20, not half power.
                let threshold = r - 6. / 20.;
                let above = logs
                    .iter()
                    .map(|v| v.is_some_and(|v| v >= threshold))
                    .collect::<Vec<_>>();
                let crossing = (1..above.len()).find(|&i| !above[i]);
                if let Some(i) = crossing {
                    let la = logs[i - 1].ok_or("Missing above-threshold coefficient")?;
                    let scale = la.max(threshold);
                    let a = 10_f64.powf(la - scale);
                    let b = logs[i].map_or(0., |v| 10_f64.powf(v - scale));
                    let t = 10_f64.powf(threshold - scale);
                    let fraction = ((a - t) / (a - b)).clamp(0., 1.);
                    let half = angles[i - 1] + fraction * (angles[i] - angles[i - 1]);
                    let extra = (i + 1..above.len())
                        .filter(|&j| above[j] && !above[j - 1])
                        .count();
                    (
                        GuideBeamwidth::Crossing {
                            full_degrees: 2. * half,
                            half_angle_bracket_degrees: [angles[i - 1], angles[i]],
                        },
                        Some(extra),
                    )
                } else {
                    (GuideBeamwidth::NoCrossingInHemisphere, Some(0))
                }
            } else {
                (GuideBeamwidth::NoOnAxisReference, None)
            };
            points.push(GuideDirectivityPoint {
                frequency_hz,
                levels,
                beamwidth,
                additional_above_threshold_regions: additional,
                peak_polar_angle_degrees: angles[peak],
                peak_relative_db: reference.map(|r| 20. * (logs[peak].unwrap_or(r) - r)),
            });
        }
        Ok(Self{schema_version:1,polar_angles_degrees:angles.to_vec(),points,scope:"Saved infinite-rigid-baffle axisymmetric asymptotic far coefficients, normalized to on-axis at each saved frequency. Mirroring a meridional cut does not provide independent horizontal/vertical or finite-cabinet results. Minus-six-decibel widths use first outward departure below threshold and linear magnitude interpolation within retained sample brackets; unresolved lobes between angles and behavior between saved frequencies remain unqualified. Extra sampled lobes and positive off-axis levels are retained. No angular/mesh convergence, absolute error bound, hardware agreement or new solver qualification.".into()})
    }
}
