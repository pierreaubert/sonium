//! Native ordered-constraint integration of the original ROTA fixture.
//!
//! Both nodes have fixed translations while the rigid master carries an
//! imposed angular velocity of 2 rad/s. The vendor cycle applies the
//! translation constraint (zeroing nodal velocity) before the rigid
//! constraint supplies a chord velocity, so the exported slave
//! acceleration is a timestep-dependent constraint impulse, not the
//! centripetal acceleration of a free rigid link. This module
//! integrates that discrete ordered-constraint mechanism from the
//! vendor source contract (`rgbodv.F`, `velrot_explicit.F90`,
//! `accel1.F`); no sampled reference response enters the integration.

// Rust guideline compliant 2026-02-21

/// Imposed master angular velocity of the original deck (rad/s).
pub const OMEGA: f64 = 2.0;
/// Original run duration.
pub const END: f64 = 10.0;

/// One exported state of the slave node on the integration grid.
#[derive(Clone, Copy, Debug)]
pub struct State {
    /// Sample time.
    pub time: f64,
    /// Slave position in the rotation plane; starts at `(1, 0)`.
    pub position: [f64; 2],
    /// Unfiltered constrained acceleration exported by `accel1.F`.
    pub acceleration: [f64; 2],
}

fn acceleration(position: [f64; 2], h: f64, first: bool) -> [f64; 2] {
    let [x, y] = position;
    let interval = if first { 0.5 * h } else { h };
    let angle = OMEGA * interval;
    // Vendor branch selection: the finite chord velocity is used only
    // when both source thresholds are exceeded; otherwise the
    // cross-product (small-angle) form applies.
    let chord = if angle * angle > 1e-6 && angle * angle * (x * x + y * y) > 1e-8 {
        let (sine, cosine) = angle.sin_cos();
        [
            ((cosine - 1.0) * x - sine * y) / interval,
            (sine * x + (cosine - 1.0) * y) / interval,
        ]
    } else {
        [-OMEGA * y, OMEGA * x]
    };
    // Central-difference rotational correction of the chord velocity.
    [
        (chord[0] - 0.5 * h * OMEGA * chord[1]) / interval,
        (chord[1] + 0.5 * h * OMEGA * chord[0]) / interval,
    ]
}

/// Integrate the ordered-constraint update at fixed step `h`.
///
/// # Errors
///
/// Returns an error unless `h` is finite, within `1e-6..=0.01`, and
/// divides the original ten-second duration.
pub fn solve(h: f64) -> Result<Vec<State>, String> {
    if !h.is_finite() || !(1e-6..=0.01).contains(&h) {
        return Err("timestep must be finite and between 1e-6 and 0.01".into());
    }
    let count = (END / h).round() as usize;
    if (count as f64 * h - END).abs() > 1e-10 {
        return Err("timestep must divide the original duration".into());
    }
    let mut position = [1.0, 0.0];
    let mut run = Vec::with_capacity(count + 1);
    for i in 0..=count {
        let a = acceleration(position, h, i == 0);
        run.push(State {
            time: i as f64 * h,
            position,
            acceleration: a,
        });
        let interval = if i == 0 { 0.5 * h } else { h };
        for axis in 0..2 {
            position[axis] += h * interval * a[axis];
        }
    }
    Ok(run)
}

impl State {
    /// Original history channel value, or `None` for an unmapped name.
    #[must_use]
    pub fn channel(&self, name: &str) -> Option<f64> {
        Some(match name {
            "Node selection for time history 2 ~1" => self.position[0] - 1.0,
            "Node selection for time history 2 ~2" => self.position[1],
            "NULL 2 accelnod2 ~1" => self.acceleration[0],
            "NULL 2 accelnod2 ~2" => self.acceleration[1],
            "NULL 1 rbody ~9" => OMEGA * self.time,
            "ROTATION ENERGY" | "EXTERNAL WORK" => {
                if self.time == 0.0 {
                    0.0
                } else {
                    0.5 * OMEGA * OMEGA
                }
            }
            // The massless fixture receives the engine's 1e-20 mass floor.
            "MASS" => 1e-20,
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "INTERNAL ENERGY"
            | "KINETIC ENERGY"
            | "NO NAME"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "PLASTIC WORK"
            | "SPRING ENERGY"
            | "X-MOMENTUM"
            | "Y-MOMENTUM"
            | "Z-MOMENTUM"
            | "NULL 1 accelnod1 ~1"
            | "NULL 1 accelnod1 ~2"
            | "NULL 1 accelnod1 ~3"
            | "NULL 2 accelnod2 ~3"
            | "NULL 1 rbody ~1"
            | "NULL 1 rbody ~2"
            | "NULL 1 rbody ~3"
            | "NULL 1 rbody ~4"
            | "NULL 1 rbody ~5"
            | "NULL 1 rbody ~6"
            | "NULL 1 rbody ~7"
            | "NULL 1 rbody ~8"
            | "Node selection for time history 1 ~1"
            | "Node selection for time history 1 ~2"
            | "Node selection for time history 1 ~3"
            | "Node selection for time history 1 ~4"
            | "Node selection for time history 1 ~5"
            | "Node selection for time history 1 ~6"
            | "Node selection for time history 2 ~3"
            | "Node selection for time history 2 ~4"
            | "Node selection for time history 2 ~5"
            | "Node selection for time history 2 ~6" => 0.0,
            _ => return None,
        })
    }

    /// Distance of the slave node from the rotation center.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.position[0].hypot(self.position[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_chord_and_cross_product_have_distinct_radius_errors() {
        let chord = solve(0.001).unwrap();
        let cross = solve(0.0005).unwrap();
        assert!(chord.last().unwrap().radius() < 0.981);
        assert!((cross.last().unwrap().radius() - 1.0).abs() < 1e-7);
        // The constrained acceleration is an impulse, not centripetal.
        assert_eq!(chord[0].acceleration, [-4.0, 4000.0]);
        assert_eq!(cross[0].acceleration, [-4.0, 8000.0]);
    }

    #[test]
    fn invalid_steps_and_unmapped_channels_are_rejected() {
        for h in [0.0, -1.0, f64::NAN, f64::INFINITY, 0.003] {
            assert!(solve(h).is_err());
        }
        assert!(solve(0.001).unwrap()[0].channel("unexpected").is_none());
    }
}
