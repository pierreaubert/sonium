//! Frictionless nodal projection against a translating finite parallelogram.
//!
//! This is the unscaled explicit RGWALP path used by the onefile crash moving
//! wall. The master predictor and previous normal velocity are supplied once
//! per cycle by the caller. Reactions are accumulated separately through
//! [`super::kinematic_wall::MovingWallReaction`]. Rotation and friction are
//! outside this operation's contract.

// Rust guideline compliant 2026-02-21
use super::kinematic_wall::{WallProjection, WallStep};

/// Current geometry and predictor state of a translating finite wall.
#[derive(Debug, Clone, Copy)]
pub struct TranslatingParallelogram {
    /// Current master position, also the first parallelogram corner.
    pub origin: [f64; 3],
    /// Edge vectors; their cross product points toward the permitted side.
    pub edges: [[f64; 3]; 2],
    /// Predicted master velocity, including its current acceleration update.
    pub velocity: [f64; 3],
    /// Previous cycle's wall velocity projected on the fixed normal.
    pub previous_normal_velocity: f64,
    /// Previous position-update interval (DT1 in RGWALP), zero at startup.
    pub previous_dt: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl TranslatingParallelogram {
    /// Searches the predicted finite face and projects admitted nodal motion.
    ///
    /// The shallow-penetration band depends on the previous timestep, relative
    /// normal motion, and the change in wall normal velocity. Already penetrated
    /// admitted nodes receive a normal velocity correction that reaches the
    /// moving plane at the next position update. This differs from the infinite
    /// plane's release rule. Edge boundaries are included.
    ///
    /// # Errors
    /// Rejects nonfinite data, degenerate edges, invalid mass/time intervals,
    /// and arithmetic overflow before returning a projected state.
    pub fn project(self, step: WallStep) -> Result<WallProjection, &'static str> {
        if self
            .origin
            .iter()
            .chain(self.edges.iter().flatten())
            .chain(&self.velocity)
            .chain(&step.position)
            .chain(&step.velocity)
            .chain(&step.acceleration)
            .any(|v| !v.is_finite())
            || !self.previous_normal_velocity.is_finite()
            || !self.previous_dt.is_finite()
            || self.previous_dt < 0.
            || [step.dt, step.velocity_dt, step.mass]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid translating-wall input");
        }
        let area_vector = cross(self.edges[0], self.edges[1]);
        let area_squared = dot(area_vector, area_vector);
        if !area_squared.is_finite() || area_squared <= 0. {
            return Err("degenerate translating-wall geometry");
        }
        let normal = area_vector.map(|v| v / area_squared.sqrt());
        let offset = std::array::from_fn(|i| step.position[i] - self.origin[i]);
        let relative = std::array::from_fn(|i| step.velocity[i] - self.velocity[i]);
        let vn = dot(relative, normal);
        let an = dot(step.acceleration, normal);
        let centered_normal = vn + step.velocity_dt * an;
        let old_gap = dot(offset, normal);
        let predicted_gap = old_gap + step.dt * centered_normal;
        let velocity_change = dot(self.velocity, normal) - self.previous_normal_velocity;
        let tolerance = 2. * self.previous_dt * centered_normal.abs().max(velocity_change.abs());
        if [vn, an, old_gap, predicted_gap, tolerance]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite translating-wall prediction");
        }
        let mut result = WallProjection {
            contact: false,
            velocity: step.velocity,
            acceleration: step.acceleration,
            wall_impulse: [0.; 3],
        };
        if predicted_gap > 0. || old_gap <= -tolerance || (centered_normal > 0. && old_gap > 0.) {
            return Ok(result);
        }
        let projected = std::array::from_fn(|i| {
            offset[i] + step.dt * (relative[i] + step.velocity_dt * step.acceleration[i])
                - predicted_gap * normal[i]
        });
        // Oriented cross products retain RGWALP's inclusive skew-face bounds.
        for candidate in [
            cross(self.edges[0], projected),
            cross(projected, self.edges[1]),
        ] {
            let orientation = dot(area_vector, candidate);
            let squared = dot(candidate, candidate);
            if !orientation.is_finite() || !squared.is_finite() {
                return Err("nonfinite translating-wall face search");
            }
            if orientation < 0. || squared > area_squared {
                return Ok(result);
            }
        }
        result.contact = true;
        let repair_velocity = -old_gap.min(0.) / step.dt;
        let impulse = step.mass * (centered_normal - repair_velocity);
        for (i, n) in normal.into_iter().enumerate() {
            result.velocity[i] += (repair_velocity - vn) * n;
            result.acceleration[i] -= an * n;
            result.wall_impulse[i] = impulse * n;
        }
        if result
            .velocity
            .iter()
            .chain(&result.acceleration)
            .chain(&result.wall_impulse)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite translating-wall projection");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_previous_interval_has_zero_startup_admission_band() {
        let mut wall = wall();
        wall.previous_dt = 0.;
        let mut input = step();
        input.position[0] = 0.;
        let projected = wall.project(input).unwrap();
        assert!(!projected.contact);
        assert_eq!(projected.velocity, input.velocity);
        wall.previous_dt = input.dt;
        assert!(wall.project(input).unwrap().contact);
    }

    fn wall() -> TranslatingParallelogram {
        TranslatingParallelogram {
            origin: [0.; 3],
            edges: [[0., 2., 0.], [0., 1., 2.]],
            velocity: [1., 0., 0.],
            previous_normal_velocity: 1.,
            previous_dt: 0.1,
        }
    }

    fn step() -> WallStep {
        WallStep {
            position: [0.05, 1.5, 1.],
            velocity: [0.; 3],
            acceleration: [0.; 3],
            mass: 2.,
            dt: 0.1,
            velocity_dt: 0.1,
        }
    }

    #[test]
    fn moving_skew_face_projects_inside_and_rejects_outside() {
        let p = wall().project(step()).unwrap();
        assert!(p.contact);
        assert_eq!(p.velocity, [1., 0., 0.]);
        assert_eq!(p.wall_impulse, [-2., 0., 0.]);
        for y in [-0.1, 3.1] {
            let mut s = step();
            s.position[1] = y;
            let p = wall().project(s).unwrap();
            assert!(!p.contact);
            assert_eq!(p.velocity, s.velocity);
        }
    }

    #[test]
    fn shallow_penetration_reaches_next_wall_position_and_balances_impulse() {
        let mut s = step();
        s.position[0] = -0.01;
        let p = wall().project(s).unwrap();
        assert!(p.contact);
        assert!((s.position[0] + s.dt * p.velocity[0] - 0.1).abs() < 1e-15);
        assert!((s.mass * (s.velocity[0] - p.velocity[0]) - p.wall_impulse[0]).abs() < 1e-15);
        s.position[0] = -0.3;
        assert!(!wall().project(s).unwrap().contact);
    }

    #[test]
    fn boundary_is_included_and_degenerate_edges_are_rejected() {
        let mut s = step();
        s.position[1] = 0.;
        s.position[2] = 0.;
        assert!(wall().project(s).unwrap().contact);
        let mut w = wall();
        w.edges[1] = w.edges[0];
        assert!(w.project(s).is_err());
    }
}
