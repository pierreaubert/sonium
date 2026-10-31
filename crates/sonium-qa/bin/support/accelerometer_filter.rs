//! Original zero-skew accelerometer observation with a causal fourth-order low-pass filter.
//!
//! ACCEL1 integrates unfiltered acceleration into velocity, then filters only
//! acceleration. Its two biquads start at rest and recompute coefficients for
//! each integration step. This observation never feeds forces into the FEM model.

// Rust guideline compliant 2026-02-21
#[derive(Clone, Debug, Default)]
pub struct Accelerometer {
    input: [[f64; 2]; 3],
    first: [[f64; 2]; 3],
    second: [[f64; 2]; 3],
    pub velocity: [f64; 3],
    pub acceleration: [f64; 3],
}

fn coefficients(cutoff: f64, dt: f64, damping: f64) -> [f64; 5] {
    // Original ACCEL1 caps normalized cutoff at 0.4 cycles per sample.
    let tangent = (std::f64::consts::PI * (cutoff * dt).min(0.4)).tan();
    let square = tangent * tangent;
    let loss = 2. * tangent * damping;
    let inverse = 1. / (1. + square + loss);
    let b = square * inverse;
    [
        b,
        2. * b,
        b,
        2. * inverse - 2. * b,
        (loss - 1. - square) * inverse,
    ]
}

impl Accelerometer {
    /// Updates filtered acceleration and integrated unfiltered velocity.
    ///
    /// `dt` is the current force-step interval; `kick` is the velocity-update
    /// interval (half the sum of adjacent step lengths in central differences).
    /// A zero cutoff bypasses filtering, matching the original card semantics.
    ///
    /// # Errors
    /// Rejects nonfinite samples, negative cutoff, and nonpositive intervals.
    pub fn advance(
        &mut self,
        acceleration: [f64; 3],
        cutoff: f64,
        dt: f64,
        kick: f64,
    ) -> Result<(), String> {
        if !acceleration.iter().all(|v| v.is_finite())
            || !cutoff.is_finite()
            || cutoff < 0.
            || !dt.is_finite()
            || dt <= 0.
            || !kick.is_finite()
            || kick <= 0.
        {
            return Err("invalid native accelerometer input".into());
        }
        for (v, a) in self.velocity.iter_mut().zip(acceleration) {
            *v += a * kick;
        }
        if cutoff == 0. {
            self.acceleration = acceleration;
            return Ok(());
        }
        let c = coefficients(cutoff, dt, (std::f64::consts::PI / 8.).sin());
        let d = coefficients(cutoff, dt, (3. * std::f64::consts::PI / 8.).sin());
        // H(z) = b(1+z^-1)^2 / (1-c3*z^-1-c4*z^-2) per section.
        // The recurrence is causal, with its two poles inside the unit circle
        // for 0 < cutoff*dt <= 0.4. The cascade therefore has a stable ROC.
        for (axis, x) in acceleration.into_iter().enumerate() {
            let [x1, x2] = self.input[axis];
            let [y1, y2] = self.first[axis];
            let [z1, z2] = self.second[axis];
            let y = c[0] * x + c[1] * x1 + c[2] * x2 + c[3] * y1 + c[4] * y2;
            let z = d[0] * y + d[1] * y1 + d[2] * y2 + d[3] * z1 + d[4] * z2;
            self.input[axis] = [x, x1];
            self.first[axis] = [y, y1];
            self.second[axis] = [z, z1];
            self.acceleration[axis] = z;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impulse_has_unit_dc_gain_and_butterworth_cutoff() {
        let mut filter = Accelerometer::default();
        let dt = 0.001;
        let cutoff = 1.65;
        let mut dc = 0.;
        let mut response = [0.; 2];
        for n in 0..20000 {
            filter
                .advance([if n == 0 { 1. } else { 0. }, 0., 0.], cutoff, dt, dt)
                .unwrap();
            let y = filter.acceleration[0];
            let angle = 2. * std::f64::consts::PI * cutoff * dt * n as f64;
            dc += y;
            response[0] += y * angle.cos();
            response[1] -= y * angle.sin();
            assert_eq!(filter.acceleration[1..], [0., 0.]);
        }
        assert!((dc - 1.).abs() < 1e-10);
        assert!((response[0].hypot(response[1]) - 0.5_f64.sqrt()).abs() < 1e-10);
        assert_eq!(filter.velocity, [dt, 0., 0.]);
    }

    #[test]
    fn bypass_and_invalid_input_preserve_observation_contract() {
        let mut filter = Accelerometer::default();
        filter.advance([2., -3., 4.], 0., 0.1, 0.05).unwrap();
        assert_eq!(filter.acceleration, [2., -3., 4.]);
        assert_eq!(filter.velocity, [0.1, -0.15000000000000002, 0.2]);
        let before = filter.clone();
        for (a, c, dt, k) in [
            ([f64::NAN, 0., 0.], 1., 0.1, 0.1),
            ([0.; 3], -1., 0.1, 0.1),
            ([0.; 3], 1., 0., 0.1),
            ([0.; 3], 1., 0.1, f64::INFINITY),
        ] {
            assert!(filter.advance(a, c, dt, k).is_err());
            assert_eq!(filter.velocity, before.velocity);
            assert_eq!(filter.acceleration, before.acceleration);
        }
    }

    #[test]
    fn cutoff_clamp_and_variable_step_are_finite() {
        let mut clamped = Accelerometer::default();
        let mut explicit = Accelerometer::default();
        for n in 0..1000 {
            let dt = if n % 2 == 0 { 0.01 } else { 0.02 };
            let a = [(n as f64).sin(), 1., -1.];
            clamped.advance(a, 1e6, dt, 0.015).unwrap();
            explicit.advance(a, 0.4 / dt, dt, 0.015).unwrap();
            assert_eq!(clamped.acceleration, explicit.acceleration);
            assert!(clamped.acceleration.iter().all(|v| v.is_finite()));
        }
    }
}
