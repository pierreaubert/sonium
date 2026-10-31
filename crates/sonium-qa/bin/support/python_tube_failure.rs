//! Native ORTHSTRAIN integration-point damage for the original tube shell.
//!
//! The original STRDEF=1 uses the shell's strain measure. Engineering shear
//! enters as half its value. Damage scales nodal force contributions, rather
//! than mutating the underlying constitutive stress history.

// Rust guideline compliant 2026-02-21
use super::{Model, number};

#[derive(Debug, Clone, serde::Serialize)]
pub struct Failure {
    pub thickness_fraction: f64,
    pub reference_rate: f64,
    pub cutoff: f64,
    pub reference_length: f64,
    pub size_scale: f64,
    /// XX tension, YY tension, positive XY, XX compression, YY compression, negative XY.
    pub thresholds: [[f64; 2]; 6],
    pub rate_curves: [Vec<[f64; 2]>; 6],
    pub size_curve: Vec<[f64; 2]>,
}
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct State {
    pub filtered_rate: [f64; 3],
    pub damage: [f64; 6],
    pub size_factor: Option<f64>,
    pub failed_at: Option<f64>,
}
fn fields(row: &str) -> Result<Vec<f64>, String> {
    row.split_whitespace().map(number).collect()
}
fn curve(model: &Model, id: usize) -> Result<Vec<[f64; 2]>, String> {
    let rows = model
        .cards
        .get(&format!("/FUNCT/{id}"))
        .ok_or("missing failure function")?;
    let points = rows
        .iter()
        .skip(1)
        .map(|r| {
            fields(r)?
                .try_into()
                .map_err(|_| "invalid curve row".into())
        })
        .collect::<Result<Vec<[f64; 2]>, String>>()?;
    if points.len() < 2
        || points.iter().flatten().any(|v| !v.is_finite())
        || points.windows(2).any(|p| p[1][0] <= p[0][0])
    {
        return Err("invalid failure curve".into());
    }
    Ok(points)
}
fn interpolate(curve: &[[f64; 2]], x: f64) -> f64 {
    let hi = curve
        .partition_point(|p| p[0] < x)
        .clamp(1, curve.len() - 1);
    let a = curve[hi - 1];
    let b = curve[hi];
    a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
}
impl Failure {
    /// Reads the original shell failure controls and all active lookup tables.
    ///
    /// # Errors
    /// Rejects unsupported strain measures and malformed failure controls.
    pub fn original(model: &Model) -> Result<Self, String> {
        let rows = model
            .cards
            .get("/FAIL/ORTHSTRAIN/1")
            .ok_or("missing ORTHSTRAIN card")?;
        let header = fields(&rows[0])?;
        let rate = fields(&rows[1])?;
        let size = fields(&rows[2])?;
        if header != [0.8, 1.] || rate.len() != 2 || size.len() != 3 {
            return Err("unsupported original failure definition".into());
        }
        // Shell point updates use XX, YY and XY only; out-of-plane modes in
        // the same card belong to the solid implementation, not shell failure.
        let directional = [fields(&rows[3])?, fields(&rows[4])?, fields(&rows[6])?];
        if directional.iter().any(|r| r.len() != 6) {
            return Err("invalid directional thresholds".into());
        }
        let thresholds = std::array::from_fn(|m| {
            let d = &directional[m % 3];
            let i = if m < 3 { 0 } else { 3 };
            [d[i], d[i + 1]]
        });
        let rate_curves = (0..6)
            .map(|m| {
                let d = &directional[m % 3];
                curve(model, d[if m < 3 { 2 } else { 5 }] as usize)
            })
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "missing failure modes")?;
        let result = Self {
            thickness_fraction: header[0],
            reference_rate: rate[0],
            cutoff: rate[1],
            reference_length: size[2],
            size_scale: size[1],
            thresholds,
            rate_curves,
            size_curve: curve(model, size[0] as usize)?,
        };
        if result.thresholds.iter().any(|p| p[0] <= 0. || p[1] <= p[0])
            || [
                result.reference_rate,
                result.cutoff,
                result.reference_length,
                result.size_scale,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid failure parameters".into());
        }
        Ok(result)
    }
    /// Advances irreversible point damage and returns its nodal-force multiplier.
    ///
    /// `strain` and `rate` contain XX, YY and engineering XY components. The
    /// characteristic element length is cached on the first update, as upstream.
    ///
    /// # Errors
    /// Rejects invalid time, geometry, or nonfinite state without changing state.
    pub fn update(
        &self,
        state: &mut State,
        strain: [f64; 3],
        rate: [f64; 3],
        length: f64,
        time: f64,
        dt: f64,
    ) -> Result<f64, String> {
        if !dt.is_finite()
            || dt <= 0.
            || !time.is_finite()
            || time < 0.
            || !length.is_finite()
            || length <= 0.
            || strain
                .iter()
                .chain(&rate)
                .chain(&state.filtered_rate)
                .chain(&state.damage)
                .any(|x| !x.is_finite())
            || state.damage.iter().any(|d| !(0. ..=1.).contains(d))
            || state.filtered_rate.iter().any(|r| *r < 0.)
            || state.size_factor.is_some_and(|s| !s.is_finite() || s <= 0.)
            || state.failed_at.is_some_and(|t| !t.is_finite() || t < 0.)
        {
            return Err("invalid ORTHSTRAIN update".into());
        }
        if state.failed_at.is_some() {
            return Ok(0.);
        }
        let size = state.size_factor.unwrap_or_else(|| {
            self.size_scale * interpolate(&self.size_curve, length / self.reference_length)
        });
        if !size.is_finite() || size <= 0. {
            return Err("invalid size correction".into());
        }
        let mut next = state.clone();
        next.size_factor = Some(size);
        let alpha = (std::f64::consts::TAU * self.cutoff * dt).min(1.);
        let strain = [strain[0], strain[1], 0.5 * strain[2]];
        let rate = [rate[0], rate[1], 0.5 * rate[2]];
        for (filtered, rate) in next.filtered_rate.iter_mut().zip(rate) {
            *filtered = alpha * rate.abs() + (1. - alpha) * *filtered;
        }
        for mode in 0..6 {
            let axis = mode % 3;
            let scale = size
                * interpolate(
                    &self.rate_curves[mode],
                    next.filtered_rate[axis] / self.reference_rate,
                );
            let [start, end] = self.thresholds[mode].map(|v| v * scale);
            if !scale.is_finite() || scale <= 0. {
                return Err("invalid rate correction".into());
            }
            let value = if mode < 3 {
                strain[axis]
            } else {
                -strain[axis]
            };
            if value > start {
                let damage = end / value * (value - start) / (end - start);
                next.damage[mode] = next.damage[mode].max(damage).min(1.);
            }
        }
        let damage = next.damage.into_iter().fold(0_f64, f64::max);
        if damage >= 1. {
            next.failed_at = Some(time);
        }
        *state = next;
        Ok(1. - damage)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> Failure {
        Failure::original(&Model::original().unwrap()).unwrap()
    }
    #[test]
    fn original_controls_and_mesh_size_scaling() {
        let f = model();
        assert_eq!(
            f.thresholds,
            [
                [0.01, 0.05],
                [0.02, 0.04],
                [0.005, 0.026],
                [0.075, 0.13],
                [0.072, 0.145],
                [0.003, 0.035]
            ]
        );
        assert_eq!(f.thickness_fraction, 0.8);
        let mut s = State::default();
        assert_eq!(
            f.update(&mut s, [0.; 3], [0.; 3], 5., 0., 1e-7).unwrap(),
            1.
        );
        assert!((s.size_factor.unwrap() - 3.78).abs() < 1e-14);
        f.update(&mut s, [0.; 3], [0.; 3], 10., 1e-7, 1e-7).unwrap();
        assert!((s.size_factor.unwrap() - 3.78).abs() < 1e-14);
    }
    #[test]
    fn each_signed_mode_softens_and_unloading_cannot_heal() {
        let f = model();
        let size = 3.78;
        for mode in 0..6 {
            let mut s = State::default();
            let [a, b] = f.thresholds[mode].map(|v| v * size);
            let x = (a + b) / 2.;
            let mut strain = [0.; 3];
            strain[mode % 3] =
                x * if mode < 3 { 1. } else { -1. } * if mode % 3 == 2 { 2. } else { 1. };
            let multiplier = f.update(&mut s, strain, [0.; 3], 5., 0.1, 1e-7).unwrap();
            assert!((multiplier - (1. - b / x * (x - a) / (b - a))).abs() < 1e-14);
            for j in 0..6 {
                if j != mode {
                    assert_eq!(s.damage[j], 0.);
                }
            }
            assert_eq!(
                f.update(&mut s, [0.; 3], [0.; 3], 5., 0.2, 1e-7).unwrap(),
                multiplier
            );
            strain[mode % 3] *= 3.;
            assert_eq!(
                f.update(&mut s, strain, [0.; 3], 5., 0.3, 1e-7).unwrap(),
                0.
            );
            assert_eq!(s.failed_at, Some(0.3));
            assert_eq!(
                f.update(&mut s, [0.; 3], [0.; 3], 5., 0.4, 1e-7).unwrap(),
                0.
            );
        }
    }
    #[test]
    fn shear_rate_is_tensor_rate_and_filter_saturates() {
        let f = model();
        let mut s = State::default();
        f.update(&mut s, [0.; 3], [2., -4., 6.], 5., 0., 1.)
            .unwrap();
        assert_eq!(s.filtered_rate, [2., 4., 3.]);
        let dt = 1e-7;
        f.update(&mut s, [0.; 3], [0.; 3], 5., dt, dt).unwrap();
        let decay = 1. - std::f64::consts::TAU * f.cutoff * dt;
        for (actual, initial) in s.filtered_rate.into_iter().zip([2., 4., 3.]) {
            assert!((actual - decay * initial).abs() < 1e-14);
        }
    }
    #[test]
    fn nonfinite_input_does_not_mutate_history() {
        let f = model();
        let mut s = State::default();
        assert!(
            f.update(&mut s, [f64::NAN, 0., 0.], [0.; 3], 5., 0., 1e-7)
                .is_err()
        );
        assert!(s.size_factor.is_none());
        assert_eq!(s.damage, [0.; 6]);
    }

    #[test]
    fn rate_table_scales_onset_and_terminal_strain_together() {
        let f = model();
        let mut state = State::default();
        // At normalized rate one, function 1000 is exactly 1.25.
        // Size ratio .5 contributes 4.2 * .9; no external response is used.
        let factor = 3.78 * 1.25;
        let start = 0.01 * factor;
        let end = 0.05 * factor;
        let strain = (start + end) / 2.;
        let scale = f
            .update(&mut state, [strain, 0., 0.], [1.1, 0., 0.], 5., 1., 1.)
            .unwrap();
        assert!((scale - (1. - end / strain * (strain - start) / (end - start))).abs() < 1e-14);
        assert_eq!(state.filtered_rate[0], 1.1);
    }
}
