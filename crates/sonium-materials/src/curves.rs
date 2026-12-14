//! Tabulated curves: complex modulus vs (frequency, temperature) and B–H.
//!
//! Hot path: [`ComplexModulusCurve::interpolate`] and
//! [`BhCurveData::field_strength`] are allocation-free (binary search over a
//! borrowed slice, no `Vec` growth) so they can sit inside FEM assembly /
//! GMRES-adjacent evaluation loops without allocator pressure. All other
//! code in this crate is cold (I/O, validation, preflight).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::MaterialError;

/// One point of a tabulated complex modulus `E* = E' + i·E''`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ComplexModulusPoint {
    /// Frequency (Hz).
    pub frequency_hz: f64,
    /// Temperature (K).
    pub temperature_k: f64,
    /// Storage modulus E′ (Pa).
    pub storage_pa: f64,
    /// Loss modulus E″ (Pa).
    pub loss_pa: f64,
}

/// Interpolation across measured temperatures, within the closed tabulated domain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemperatureInterpolation {
    /// Select the nearest slice. Ties select the lower temperature.
    #[default]
    Nearest,
    /// Blend the two bracketing slices linearly in kelvin.
    Linear,
}

impl TemperatureInterpolation {
    fn is_nearest(&self) -> bool {
        *self == Self::Nearest
    }
}

/// Frequency/temperature tabulated complex modulus.
///
/// Points are sorted by temperature, then frequency. Both interpolators
/// reject extrapolation. Within a temperature slice interpolation is linear
/// in log frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexModulusCurve {
    /// Tabulated points, sorted as documented.
    pub points: Vec<ComplexModulusPoint>,
    /// Temperature interpolation rule. Legacy packs use nearest slice.
    #[serde(default, skip_serializing_if = "TemperatureInterpolation::is_nearest")]
    pub temperature_interpolation: TemperatureInterpolation,
}

/// Owned, validated lookup table for assembly and frequency sweeps.
#[derive(Debug, Clone)]
pub struct PreparedComplexModulus {
    material_id: String,
    curve: ComplexModulusCurve,
    starts: Vec<usize>,
    log_frequencies: Vec<f64>,
}

impl ComplexModulusCurve {
    /// Validate ordering, finiteness, and positivity domains.
    pub fn validate(&self, material_id: &str) -> Result<(), MaterialError> {
        let bad = |reason: String| MaterialError::InvalidField {
            material_id: material_id.to_owned(),
            field: "elastic.complex_modulus",
            reason,
        };
        if self.points.len() < 2 {
            return Err(bad("complex-modulus curve needs at least 2 points".into()));
        }
        for (i, p) in self.points.iter().enumerate() {
            if !p.frequency_hz.is_finite() || p.frequency_hz <= 0.0 {
                return Err(bad(format!("point {i}: frequency must be finite and > 0")));
            }
            if !p.temperature_k.is_finite() || p.temperature_k <= 0.0 {
                return Err(bad(format!(
                    "point {i}: temperature must be finite and > 0 K"
                )));
            }
            if !p.storage_pa.is_finite() || p.storage_pa <= 0.0 {
                return Err(bad(format!(
                    "point {i}: storage modulus must be finite and > 0"
                )));
            }
            if !p.loss_pa.is_finite() || p.loss_pa < 0.0 {
                return Err(bad(format!(
                    "point {i}: loss modulus must be finite and >= 0"
                )));
            }
        }
        // Strictly increasing (temperature, frequency) lexicographic order.
        for w in self.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let ordered = b.temperature_k > a.temperature_k
                || (b.temperature_k == a.temperature_k && b.frequency_hz > a.frequency_hz);
            if !ordered {
                return Err(bad(
                    "points must be sorted by (temperature_k, frequency_hz) with strictly increasing frequency per temperature".into(),
                ));
            }
        }
        Ok(())
    }

    /// Distinct sorted temperatures present in the table.
    pub fn temperatures(&self) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::new();
        for p in &self.points {
            if out.last() != Some(&p.temperature_k) {
                out.push(p.temperature_k);
            }
        }
        out
    }

    /// Validate and index a curve once before an assembly or frequency sweep.
    pub fn prepare(&self, material_id: &str) -> Result<PreparedComplexModulus, MaterialError> {
        self.validate(material_id)?;
        let starts = self
            .points
            .iter()
            .enumerate()
            .filter(|(i, p)| *i == 0 || self.points[i - 1].temperature_k != p.temperature_k)
            .map(|(i, _)| i)
            .collect();
        Ok(PreparedComplexModulus {
            material_id: material_id.into(),
            curve: self.clone(),
            starts,
            log_frequencies: self.points.iter().map(|p| p.frequency_hz.ln()).collect(),
        })
    }

    /// Evaluate the measured modulus using the curve's temperature policy.
    pub fn interpolate(
        &self,
        material_id: &str,
        frequency_hz: f64,
        temperature_k: f64,
    ) -> Result<Complex64, MaterialError> {
        evaluate(
            material_id,
            frequency_hz,
            temperature_k,
            self.temperature_interpolation,
            &self.points,
            |p| p.temperature_k,
            |index| {
                let temp = self.points[index].temperature_k;
                let start = self.points.partition_point(|p| p.temperature_k < temp);
                let end = self.points.partition_point(|p| p.temperature_k <= temp);
                sample_slice(material_id, frequency_hz, &self.points[start..end], None)
            },
        )
    }
}

impl PreparedComplexModulus {
    /// Evaluate with cached slice boundaries and log-frequency knots.
    pub fn interpolate(
        &self,
        frequency_hz: f64,
        temperature_k: f64,
    ) -> Result<Complex64, MaterialError> {
        let points = &self.curve.points;
        evaluate(
            &self.material_id,
            frequency_hz,
            temperature_k,
            self.curve.temperature_interpolation,
            &self.starts,
            |&start| points[start].temperature_k,
            |index| {
                let start = self.starts[index];
                let end = self.starts.get(index + 1).copied().unwrap_or(points.len());
                sample_slice(
                    &self.material_id,
                    frequency_hz,
                    &points[start..end],
                    Some(&self.log_frequencies[start..end]),
                )
            },
        )
    }
}

fn evaluate<K>(
    id: &str,
    frequency: f64,
    temperature: f64,
    policy: TemperatureInterpolation,
    keys: &[K],
    temp_of: impl Fn(&K) -> f64,
    sample: impl Fn(usize) -> Result<Complex64, MaterialError>,
) -> Result<Complex64, MaterialError> {
    let invalid = |detail: String| MaterialError::OutOfDomain {
        material_id: id.into(),
        detail,
    };
    if !frequency.is_finite() || frequency <= 0.0 {
        return Err(invalid(format!(
            "frequency {frequency} Hz must be finite and positive"
        )));
    }
    let Some((first, last)) = keys.first().zip(keys.last()) else {
        return Err(invalid("empty complex modulus table".into()));
    };
    let (min, max) = (temp_of(first), temp_of(last));
    if !temperature.is_finite() || temperature <= 0.0 || !(min..=max).contains(&temperature) {
        return Err(invalid(format!(
            "temperature {temperature} K outside measured [{min}, {max}] K"
        )));
    }
    let upper = keys.partition_point(|key| temp_of(key) < temperature);
    let hi = keys
        .get(upper)
        .map(&temp_of)
        .ok_or_else(|| invalid("unordered temperature slices".into()))?;
    if hi == temperature {
        return sample(upper);
    }
    let lower = upper
        .checked_sub(1)
        .ok_or_else(|| invalid("unordered temperature slices".into()))?;
    let lo = temp_of(&keys[lower]);
    match policy {
        TemperatureInterpolation::Nearest => sample(if temperature - lo <= hi - temperature {
            lower
        } else {
            upper
        }),
        TemperatureInterpolation::Linear => {
            let weight = (temperature - lo) / (hi - lo);
            Ok(sample(lower)? * (1.0 - weight) + sample(upper)? * weight)
        }
    }
}

fn sample_slice(
    id: &str,
    f: f64,
    points: &[ComplexModulusPoint],
    logs: Option<&[f64]>,
) -> Result<Complex64, MaterialError> {
    let upper = points.partition_point(|p| p.frequency_hz < f);
    let at = |p: &ComplexModulusPoint| Complex64::new(p.storage_pa, p.loss_pa);
    if let Some(p) = points.get(upper)
        && p.frequency_hz == f
    {
        return Ok(at(p));
    }
    if upper == 0 || upper >= points.len() {
        return Err(MaterialError::OutOfDomain {
            material_id: id.into(),
            detail: format!("frequency {f} Hz outside the selected temperature slice"),
        });
    }
    let (a, b) = (&points[upper - 1], &points[upper]);
    // Close knots can have identical rounded logarithms. Log1p retains
    // their relative spacing; subtraction of logs handles very wide bands.
    let t = if b.frequency_hz - a.frequency_hz < a.frequency_hz {
        ((f - a.frequency_hz) / a.frequency_hz).ln_1p()
            / ((b.frequency_hz - a.frequency_hz) / a.frequency_hz).ln_1p()
    } else {
        let (lo, hi) = logs.map_or_else(
            || (a.frequency_hz.ln(), b.frequency_hz.ln()),
            |log| (log[upper - 1], log[upper]),
        );
        (f.ln() - lo) / (hi - lo)
    };
    Ok(at(a) * (1.0 - t) + at(b) * t)
}

/// One `(B, H)` point of a magnetic B–H curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BhPoint {
    /// Flux density B (T).
    pub b_t: f64,
    /// Field strength H (A/m).
    pub h_a_per_m: f64,
}

/// First-quadrant monotone B–H data, mirroring `sonium-fem` `BhCurve`
/// semantics: starts at `(0, 0)`, both coordinates strictly increasing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BhCurveData {
    /// Curve points.
    pub points: Vec<BhPoint>,
}

impl BhCurveData {
    /// Validate exactly as `sonium_fem` `BhCurve::new` does.
    pub fn validate(&self, material_id: &str) -> Result<(), MaterialError> {
        let bad = |detail: String| MaterialError::InvalidBhCurve {
            material_id: material_id.to_owned(),
            detail,
        };
        if self.points.len() < 2 {
            return Err(bad("a B-H curve requires at least two points".into()));
        }
        if self.points[0].b_t != 0.0 || self.points[0].h_a_per_m != 0.0 {
            return Err(bad("a B-H curve must start at (0, 0)".into()));
        }
        for (i, p) in self.points.iter().enumerate() {
            if !p.b_t.is_finite() || !p.h_a_per_m.is_finite() || p.b_t < 0.0 || p.h_a_per_m < 0.0 {
                return Err(bad(format!(
                    "B-H point {i} is non-finite or outside the first quadrant"
                )));
            }
        }
        for i in 1..self.points.len() {
            if self.points[i].b_t <= self.points[i - 1].b_t {
                return Err(bad(format!(
                    "flux density must increase strictly at B-H point {i}"
                )));
            }
            if self.points[i].h_a_per_m <= self.points[i - 1].h_a_per_m {
                return Err(bad(format!(
                    "field strength must increase strictly at B-H point {i}"
                )));
            }
        }
        Ok(())
    }

    fn segment(&self, b: f64) -> usize {
        let ins = self.points.partition_point(|p| p.b_t <= b);
        ins.saturating_sub(1).min(self.points.len() - 2)
    }

    fn segment_slope(&self, seg: usize) -> f64 {
        let (a, b) = (self.points[seg], self.points[seg + 1]);
        (b.h_a_per_m - a.h_a_per_m) / (b.b_t - a.b_t)
    }

    /// Field magnitude `H(B)` (piecewise-linear, `|B|` symmetric).
    ///
    /// Beyond the last tabulated point this extrapolates linearly
    /// with the final segment's slope, without bound — the same
    /// contract as `sonium_fem` `BhCurve`, whose Newton solves may
    /// probe past saturation. Callers that must not extrapolate
    /// should range-check `|B|` against the final point first;
    /// tabulated data should extend into the saturated regime so
    /// the final slope approximates the `1/µ0` asymptote.
    pub fn field_strength(&self, flux_density_t: f64) -> f64 {
        if self.points.len() < 2 || !flux_density_t.is_finite() {
            return f64::NAN;
        }
        let b = flux_density_t.abs();
        let seg = self.segment(b);
        let p0 = self.points[seg];
        p0.h_a_per_m + self.segment_slope(seg) * (b - p0.b_t)
    }

    /// Secant reluctivity `ν = H/B` (origin defined by the first slope).
    pub fn reluctivity(&self, flux_density_t: f64) -> f64 {
        if self.points.len() < 2 || !flux_density_t.is_finite() {
            return f64::NAN;
        }
        let b = flux_density_t.abs();
        if b <= f64::EPSILON {
            self.segment_slope(0)
        } else {
            self.field_strength(b) / b
        }
    }

    /// Differential reluctivity `dH/dB` (Newton tangent).
    pub fn differential_reluctivity(&self, flux_density_t: f64) -> f64 {
        if self.points.len() < 2 || !flux_density_t.is_finite() {
            return f64::NAN;
        }
        self.segment_slope(self.segment(flux_density_t.abs()))
    }
}
