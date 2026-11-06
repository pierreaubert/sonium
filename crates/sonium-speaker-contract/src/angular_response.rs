//! Unclipped angular response normalized to each cut's on-axis pressure.
//!
//! Reporting-distance amplitude factors cancel. Zero pressure and a missing
//! on-axis reference remain distinct; no display floor enters scientific data.

// Rust guideline compliant 2026-02-21

use crate::radiation_result::PassiveRadiationResult;
use serde::{Deserialize, Serialize};

/// One saved ten-degree great-circle cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AngularPlane {
    /// Horizontal receivers, indices zero through 35.
    Horizontal,
    /// Vertical receivers, indices 36 through 71.
    Vertical,
}

impl AngularPlane {
    /// Returns the first receiver index of this cut.
    pub fn receiver_offset(self) -> usize {
        match self {
            Self::Horizontal => 0,
            Self::Vertical => 36,
        }
    }
}

/// Relative pressure without inventing finite levels at exact nulls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "db", rename_all = "snake_case")]
pub enum RelativePressure {
    /// Twenty log10 of pressure magnitude relative to the cut's on-axis value.
    Level(f64),
    /// Exactly zero pressure with an available nonzero reference.
    ZeroPressure,
    /// On-axis pressure is zero; normalization is undefined for this frequency.
    NoReference,
}

/// Signed-angle data retaining all finite positive and negative relative levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedDirectivity {
    /// Selected cut.
    pub plane: AngularPlane,
    /// Actual saved frequencies, in hertz.
    pub frequencies_hz: Vec<f64>,
    /// Signed angles, -180 through +180 degrees in ten-degree steps.
    /// The two endpoints reference the same physical back receiver.
    pub angles_degrees: Vec<f64>,
    /// Angle by frequency levels; no smoothing, flooring or interpolation.
    pub levels: Vec<Vec<RelativePressure>>,
}

fn log_magnitude(p: [f64; 2]) -> Option<f64> {
    let scale = p[0].abs().max(p[1].abs());
    (scale > 0.).then(|| scale.log10() + (p[0] / scale).hypot(p[1] / scale).log10())
}

impl NormalizedDirectivity {
    /// Normalizes a saved angular field without modifying or rerunning it.
    ///
    /// # Errors
    /// Rejects unsupported versions/grids, malformed shapes, nonfinite pressure,
    /// or frequencies outside the ordered positive 2..512-sample envelope.
    pub fn from_result(
        result: &PassiveRadiationResult,
        plane: AngularPlane,
    ) -> Result<Self, String> {
        let n = result.frequencies_hz.len();
        if result.schema_version != 1
            || result.angle_step_degrees != 10
            || !(2..=512).contains(&n)
            || result.pressure_rms_pa.len() != n
            || result
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || result.frequencies_hz.windows(2).any(|w| w[0] >= w[1])
            || result
                .pressure_rms_pa
                .iter()
                .any(|row| row.len() != 72 || row.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("angular response requires schema 1, ordered finite frequencies and exact 72-receiver ten-degree fields".into());
        }
        let angles_degrees: Vec<_> = (-18..=18).map(|i| f64::from(i * 10)).collect();
        let levels = (-18_i32..=18)
            .map(|signed| {
                let receiver = plane.receiver_offset() + signed.rem_euclid(36) as usize;
                result
                    .pressure_rms_pa
                    .iter()
                    .map(|row| {
                        match (
                            log_magnitude(row[plane.receiver_offset()]),
                            log_magnitude(row[receiver]),
                        ) {
                            (None, _) => RelativePressure::NoReference,
                            (Some(_), None) => RelativePressure::ZeroPressure,
                            (Some(reference), Some(value)) => {
                                RelativePressure::Level(20. * (value - reference))
                            }
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            plane,
            frequencies_hz: result.frequencies_hz.clone(),
            angles_degrees,
            levels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> PassiveRadiationResult {
        let mut result: PassiveRadiationResult = serde_json::from_str(include_str!(
            "../../../../reference/speaker/validation/corrected-mesh-oneway.result.json"
        ))
        .unwrap();
        result.pressure_rms_pa = vec![vec![[1., 0.]; 72]; result.frequencies_hz.len()];
        result
    }

    #[test]
    fn angular_order_preserves_asymmetry_positive_levels_and_exact_nulls() {
        let mut r = fixture();
        r.pressure_rms_pa[0][35] = [0.5, 0.];
        r.pressure_rms_pa[0][1] = [2., 0.];
        r.pressure_rms_pa[0][37] = [0., 0.];
        r.pressure_rms_pa[1][36] = [0., 0.];
        let h = NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).unwrap();
        assert_eq!(h.angles_degrees[17], -10.);
        assert_eq!(
            h.levels[17][0],
            RelativePressure::Level(-20. * 2_f64.log10())
        );
        assert_eq!(
            h.levels[19][0],
            RelativePressure::Level(20. * 2_f64.log10())
        );
        assert_eq!(h.levels[0], h.levels[36]);
        let v = NormalizedDirectivity::from_result(&r, AngularPlane::Vertical).unwrap();
        assert_eq!(v.levels[19][0], RelativePressure::ZeroPressure);
        assert!(
            v.levels
                .iter()
                .all(|row| row[1] == RelativePressure::NoReference)
        );
        assert!(serde_json::to_string(&v).unwrap().contains("no_reference"));
    }

    #[test]
    fn angular_levels_are_scale_invariant_and_avoid_ratio_underflow() {
        let mut r = fixture();
        r.pressure_rms_pa[0][0] = [1e308, 1e308];
        r.pressure_rms_pa[0][1] = [1e-308, 0.];
        let a = NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).unwrap();
        assert!(
            matches!(a.levels[19][0], RelativePressure::Level(v) if v.is_finite() && v < -12000.)
        );
        r = fixture();
        r.pressure_rms_pa[0][1] = [0., 2.];
        let a = NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).unwrap();
        for row in &mut r.pressure_rms_pa {
            for p in row {
                *p = [-p[1] * 1e-100, p[0] * 1e-100];
            }
        }
        let b = NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).unwrap();
        for (aa, bb) in a.levels.iter().flatten().zip(b.levels.iter().flatten()) {
            match (aa, bb) {
                (RelativePressure::Level(x), RelativePressure::Level(y)) => {
                    assert!((x - y).abs() < 1e-11)
                }
                _ => assert_eq!(aa, bb),
            }
        }
    }

    #[test]
    fn angular_data_rejects_wrong_axes_and_nonfinite_pressure() {
        let mut r = fixture();
        r.pressure_rms_pa[0].pop();
        assert!(NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).is_err());
        r = fixture();
        r.pressure_rms_pa[0][4] = [f64::NAN, 0.];
        assert!(NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).is_err());
        r = fixture();
        r.frequencies_hz[1] = r.frequencies_hz[0];
        assert!(NormalizedDirectivity::from_result(&r, AngularPlane::Horizontal).is_err());
    }
}
