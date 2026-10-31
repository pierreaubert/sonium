//! Explicit kinematic projection against stationary rigid walls.
//!
//! Contact is detected at the predicted position, while the projection uses
//! the current surface normal. This follows the stationary, unscaled explicit
//! RGWALS/RGWALC operations needed by the original onefile crash model.
//! The plane operation additionally supports unfiltered Coulomb friction from
//! RGWALL. The caller owns integration and accumulation of wall impulses.
//! Moving-wall reactions retain the source's one-cycle delay. Geometric search
//! for finite moving walls, mass scaling and position repair remain separate.

// Rust guideline compliant 2026-02-21

/// Stationary solid obstacle with a spherical or infinite cylindrical boundary.
#[derive(Debug, Clone, Copy)]
pub enum CurvedWall {
    /// Sphere defined by its center and positive radius.
    Sphere { center: [f64; 3], radius: f64 },
    /// Cylinder defined by an axis point, nonzero axis direction and radius.
    Cylinder {
        point: [f64; 3],
        axis: [f64; 3],
        radius: f64,
    },
}

/// Nodal state before the explicit velocity and position updates.
#[derive(Debug, Clone, Copy)]
pub struct WallStep {
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub acceleration: [f64; 3],
    pub mass: f64,
    /// Position update interval (DT2 in the source algorithm).
    pub dt: f64,
    /// Velocity prediction interval (DT12); need not equal half of `dt`.
    pub velocity_dt: f64,
}

/// Projected nodal state and equal-and-opposite impulse delivered to the wall.
#[derive(Debug, Clone, Copy)]
pub struct WallProjection {
    pub contact: bool,
    pub velocity: [f64; 3],
    pub acceleration: [f64; 3],
    pub wall_impulse: [f64; 3],
}

/// Previous-cycle reaction and contacted mass for a translating wall master.
///
/// RGWALT stores impulse divided by the velocity interval after contact;
/// RGWALF applies it to the force array in the next cycle, before ACCELE.
/// This state contains no geometry and does not select contacting nodes.
#[derive(Debug, Clone, Copy, Default)]
pub struct MovingWallReaction {
    force: [f64; 3],
    contacted_mass: f64,
    cumulative_impulse: [f64; 3],
}

impl MovingWallReaction {
    /// Stores this cycle's total wall impulse and contacted nodal mass.
    ///
    /// Call once after accumulating all contacts. A contact-free cycle must
    /// record zero impulse and zero mass, replacing the previous reaction.
    /// Normal and tangential impulses are both included in `impulse`.
    ///
    /// # Errors
    /// Rejects nonfinite data, negative contacted mass, nonpositive velocity
    /// interval, or overflow, leaving the previous state unchanged.
    pub fn record(
        &mut self,
        impulse: [f64; 3],
        contacted_mass: f64,
        velocity_dt: f64,
    ) -> Result<(), &'static str> {
        if impulse.iter().any(|v| !v.is_finite())
            || !contacted_mass.is_finite()
            || contacted_mass < 0.
            || !velocity_dt.is_finite()
            || velocity_dt <= 0.
        {
            return Err("invalid moving-wall reaction");
        }
        let force = impulse.map(|v| v / velocity_dt);
        let cumulative_impulse: [f64; 3] =
            std::array::from_fn(|i| self.cumulative_impulse[i] + impulse[i]);
        if force
            .iter()
            .chain(&cumulative_impulse)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite moving-wall reaction");
        }
        self.force = force;
        self.contacted_mass = contacted_mass;
        self.cumulative_impulse = cumulative_impulse;
        Ok(())
    }

    /// Adjusts the master force before division by its own nodal mass.
    ///
    /// The resulting acceleration is `(force + reaction) / (mass + contacted_mass)`.
    /// Here `force` is the newly assembled master force, and the stored reaction
    /// and contacted mass belong to the preceding contact cycle.
    ///
    /// # Errors
    /// Rejects nonfinite force, nonpositive master mass, or arithmetic overflow.
    pub fn master_force(self, force: [f64; 3], mass: f64) -> Result<[f64; 3], &'static str> {
        if force.iter().any(|v| !v.is_finite()) || !mass.is_finite() || mass <= 0. {
            return Err("invalid moving-wall master force");
        }
        let total_mass = mass + self.contacted_mass;
        if !total_mass.is_finite() {
            return Err("nonfinite moving-wall effective mass");
        }
        let result = std::array::from_fn(|i| (force[i] + self.force[i]) * (mass / total_mass));
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite moving-wall master force");
        }
        Ok(result)
    }

    /// Returns the accumulated impulse delivered to the wall.
    pub fn cumulative_impulse(self) -> [f64; 3] {
        self.cumulative_impulse
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Stationary infinite plane with unfiltered Coulomb friction.
#[derive(Debug, Clone, Copy)]
pub struct PlaneWall {
    pub point: [f64; 3],
    /// Outward normal toward the permitted half-space; normalization is automatic.
    pub normal: [f64; 3],
    pub friction: f64,
}

impl PlaneWall {
    /// Projects predicted plane penetration with sticking or Coulomb sliding.
    ///
    /// An already penetrated node moving outward is released, matching the
    /// explicit RGWALL search. No position correction or friction filtering is
    /// performed. In sliding, friction changes acceleration; normal projection
    /// changes both velocity and acceleration before the caller integrates.
    ///
    /// # Errors
    /// Rejects nonfinite data, invalid mass or time intervals, negative friction,
    /// a zero normal, and arithmetic overflow.
    /// Zero-mass candidates follow the source's zero-impulse sticking branch.
    pub fn project(self, step: WallStep) -> Result<WallProjection, &'static str> {
        let length = dot(self.normal, self.normal).sqrt();
        if step
            .position
            .iter()
            .chain(&step.velocity)
            .chain(&step.acceleration)
            .chain(&self.point)
            .chain(&self.normal)
            .any(|v| !v.is_finite())
            || !step.mass.is_finite()
            || step.mass < 0.
            || [step.dt, step.velocity_dt, length]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || !self.friction.is_finite()
            || self.friction < 0.
        {
            return Err("invalid plane-wall input");
        }
        let normal = self.normal.map(|v| v / length);
        let centered =
            std::array::from_fn(|i| step.velocity[i] + step.velocity_dt * step.acceleration[i]);
        let predicted =
            std::array::from_fn(|i| step.position[i] + step.dt * centered[i] - self.point[i]);
        let gap = dot(predicted, normal);
        let vn = dot(step.velocity, normal);
        let an = dot(step.acceleration, normal);
        let centered_normal = vn + step.velocity_dt * an;
        if !gap.is_finite() || !centered_normal.is_finite() {
            return Err("nonfinite plane-wall prediction");
        }
        let mut result = WallProjection {
            contact: gap <= 0. && centered_normal <= 0.,
            velocity: step.velocity,
            acceleration: step.acceleration,
            wall_impulse: [0.; 3],
        };
        if !result.contact {
            return Ok(result);
        }
        let normal_impulse = step.mass * centered_normal;
        let tangent: [f64; 3] =
            std::array::from_fn(|i| step.mass * centered[i] - normal_impulse * normal[i]);
        let tangent_length = dot(tangent, tangent).sqrt();
        let limit = self.friction * normal_impulse.abs();
        if !tangent_length.is_finite() || !limit.is_finite() {
            return Err("nonfinite plane-wall impulse");
        }
        if tangent_length <= limit {
            result.velocity = [0.; 3];
            result.acceleration = [0.; 3];
            result.wall_impulse = centered.map(|v| step.mass * v);
        } else {
            let tangent = tangent.map(|v| v * (limit / tangent_length));
            for i in 0..3 {
                result.velocity[i] -= vn * normal[i];
                result.acceleration[i] -=
                    an * normal[i] + tangent[i] / (step.velocity_dt * step.mass);
                result.wall_impulse[i] = normal_impulse * normal[i] + tangent[i];
            }
        }
        if result
            .velocity
            .iter()
            .chain(&result.acceleration)
            .chain(&result.wall_impulse)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite plane-wall projection");
        }
        Ok(result)
    }
}

impl CurvedWall {
    /// Projects a node when its predicted position enters the obstacle.
    ///
    /// The two time intervals are explicit because variable-step leapfrog
    /// integration may use different position and velocity intervals.
    /// Tangential velocity and acceleration remain unchanged. The impulse is
    /// measured against `velocity + velocity_dt * acceleration`.
    ///
    /// Zero-mass candidates receive the same projection with zero wall impulse.
    ///
    /// # Errors
    /// Rejects nonfinite data, negative mass, nonpositive intervals, invalid wall
    /// geometry, and contact at a current position without a defined normal.
    pub fn project(self, step: WallStep) -> Result<WallProjection, &'static str> {
        let (point, radius, axis) = match self {
            Self::Sphere { center, radius } => (center, radius, None),
            Self::Cylinder {
                point,
                axis,
                radius,
            } => (point, radius, Some(axis)),
        };
        if step
            .position
            .iter()
            .chain(&step.velocity)
            .chain(&step.acceleration)
            .chain(&point)
            .any(|v| !v.is_finite())
            || !step.mass.is_finite()
            || step.mass < 0.
            || [step.dt, step.velocity_dt, radius]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid curved-wall input");
        }
        let axis = if let Some(axis) = axis {
            let length = dot(axis, axis).sqrt();
            if axis.iter().any(|v| !v.is_finite()) || !length.is_finite() || length <= 0. {
                return Err("invalid cylinder axis");
            }
            Some(axis.map(|v| v / length))
        } else {
            None
        };
        let radial = |position: [f64; 3]| {
            let offset = std::array::from_fn(|i| position[i] - point[i]);
            match axis {
                Some(axis) => {
                    let axial = dot(offset, axis);
                    std::array::from_fn(|i| offset[i] - axial * axis[i])
                }
                None => offset,
            }
        };
        let predicted = std::array::from_fn(|i| {
            step.position[i]
                + step.dt * (step.velocity[i] + step.velocity_dt * step.acceleration[i])
        });
        let distance = dot(radial(predicted), radial(predicted)).sqrt();
        if !distance.is_finite() {
            return Err("nonfinite curved-wall prediction");
        }
        let mut result = WallProjection {
            contact: distance <= radius,
            velocity: step.velocity,
            acceleration: step.acceleration,
            wall_impulse: [0.; 3],
        };
        if !result.contact {
            return Ok(result);
        }
        let radial = radial(step.position);
        let length = dot(radial, radial).sqrt();
        if !length.is_finite() || length <= 0. {
            return Err("undefined curved-wall normal");
        }
        let normal = radial.map(|v| v / length);
        let vn = dot(step.velocity, normal);
        let an = dot(step.acceleration, normal);
        for (i, n) in normal.into_iter().enumerate() {
            result.velocity[i] -= vn * n;
            result.acceleration[i] -= an * n;
            result.wall_impulse[i] = step.mass * (vn + step.velocity_dt * an) * n;
        }
        if result
            .velocity
            .iter()
            .chain(&result.acceleration)
            .chain(&result.wall_impulse)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite curved-wall projection");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_wall_reaction_replaces_previous_contact_force_and_mass() {
        let mut reaction = MovingWallReaction::default();
        assert_eq!(
            reaction.master_force([6., 0., 0.], 10.).unwrap(),
            [6., 0., 0.]
        );
        reaction.record([-2., 1., 0.], 2., 0.5).unwrap();
        let force = reaction.master_force([6., 0., 0.], 10.).unwrap();
        // After ACCELE divides by master mass: acceleration = [2,2,0]/12.
        assert!((force[0] / 10. - 1. / 6.).abs() < 1e-15);
        assert!((force[1] / 10. - 1. / 6.).abs() < 1e-15);
        reaction.record([0.; 3], 0., 0.5).unwrap();
        assert_eq!(
            reaction.master_force([6., 0., 0.], 10.).unwrap(),
            [6., 0., 0.]
        );
        assert_eq!(reaction.cumulative_impulse(), [-2., 1., 0.]);
        let before = reaction.master_force([6., 0., 0.], 10.).unwrap();
        assert!(reaction.record([1., 0., 0.], 1., 0.).is_err());
        assert_eq!(reaction.master_force([6., 0., 0.], 10.).unwrap(), before);
        assert_eq!(reaction.cumulative_impulse(), [-2., 1., 0.]);
    }

    #[test]
    fn plane_coulomb_sliding_and_sticking_balance_nodal_impulse() {
        let mut s = step();
        s.position = [0.1, 0., 0.];
        for friction in [0., 0.2, 1.] {
            let p = PlaneWall {
                point: [0.; 3],
                normal: [2., 0., 0.],
                friction,
            }
            .project(s)
            .unwrap();
            assert!(p.contact);
            for i in 0..3 {
                let delta = s.velocity[i] + s.velocity_dt * s.acceleration[i]
                    - p.velocity[i]
                    - s.velocity_dt * p.acceleration[i];
                assert!((s.mass * delta - p.wall_impulse[i]).abs() < 1e-14);
            }
            if friction == 1. {
                assert_eq!(p.velocity, [0.; 3]);
                assert_eq!(p.acceleration, [0.; 3]);
            } else {
                let jt = p.wall_impulse[1].hypot(p.wall_impulse[2]);
                assert!((jt - friction * p.wall_impulse[0].abs()).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn plane_releases_outward_motion_even_when_already_penetrated() {
        let mut s = step();
        s.position[0] = -1.;
        s.velocity[0] = 2.;
        let p = PlaneWall {
            point: [0.; 3],
            normal: [1., 0., 0.],
            friction: 0.2,
        }
        .project(s)
        .unwrap();
        assert!(!p.contact);
        assert_eq!(p.velocity, s.velocity);
        assert_eq!(p.acceleration, s.acceleration);
        assert_eq!(p.wall_impulse, [0.; 3]);
    }

    fn step() -> WallStep {
        WallStep {
            position: [1.1, 0., 0.],
            velocity: [-2., 0.3, 0.4],
            acceleration: [-1., 0.2, -0.1],
            mass: 3.,
            dt: 0.1,
            velocity_dt: 0.04,
        }
    }

    #[test]
    fn predicted_sphere_contact_preserves_tangential_motion_and_impulse_balance() {
        let s = step();
        let p = CurvedWall::Sphere {
            center: [0.; 3],
            radius: 1.,
        }
        .project(s)
        .unwrap();
        assert!(p.contact);
        assert_eq!(p.velocity, [0., 0.3, 0.4]);
        assert_eq!(p.acceleration, [0., 0.2, -0.1]);
        for i in 0..3 {
            let before = s.velocity[i] + s.velocity_dt * s.acceleration[i];
            let after = p.velocity[i] + s.velocity_dt * p.acceleration[i];
            assert!((s.mass * (before - after) - p.wall_impulse[i]).abs() < 1e-14);
        }
        let loss = 0.5 * s.mass * (2.04_f64).powi(2);
        let before = std::array::from_fn(|i| s.velocity[i] + s.velocity_dt * s.acceleration[i]);
        let after = std::array::from_fn(|i| p.velocity[i] + s.velocity_dt * p.acceleration[i]);
        assert!((0.5 * s.mass * (dot(before, before) - dot(after, after)) - loss).abs() < 1e-14);
    }

    #[test]
    fn cylinder_preserves_axial_motion_and_accepts_nonunit_axis() {
        let mut s = step();
        s.position[2] = 100.;
        s.velocity[2] = 50.;
        let p = CurvedWall::Cylinder {
            point: [0.; 3],
            axis: [0., 0., 3.],
            radius: 1.,
        }
        .project(s)
        .unwrap();
        assert!(p.contact);
        assert_eq!(p.velocity, [0., 0.3, 50.]);
        assert_eq!(p.wall_impulse[2], 0.);
        assert!(
            !CurvedWall::Sphere {
                center: [0.; 3],
                radius: 1.
            }
            .project(s)
            .unwrap()
            .contact
        );
    }

    #[test]
    fn separated_node_is_unchanged_and_invalid_geometry_is_rejected() {
        let mut s = step();
        s.velocity[0] = 2.;
        let wall = CurvedWall::Sphere {
            center: [0.; 3],
            radius: 1.,
        };
        let p = wall.project(s).unwrap();
        assert!(!p.contact);
        assert_eq!(p.velocity, s.velocity);
        assert_eq!(p.acceleration, s.acceleration);
        assert_eq!(p.wall_impulse, [0.; 3]);
        s.position = [0.; 3];
        assert!(wall.project(s).is_err());
        assert!(
            CurvedWall::Cylinder {
                point: [0.; 3],
                axis: [0.; 3],
                radius: 1.
            }
            .project(step())
            .is_err()
        );
    }

    #[test]
    fn zero_mass_candidates_project_without_wall_impulse() {
        let mut s = step();
        s.mass = 0.;
        let curved = CurvedWall::Sphere {
            center: [0.; 3],
            radius: 1.,
        };
        let p = curved.project(s).unwrap();
        assert!(p.contact);
        assert_eq!(p.velocity[0], 0.);
        assert_eq!(p.velocity[1], s.velocity[1]);
        assert_eq!(p.wall_impulse, [0.; 3]);
        let plane = PlaneWall {
            point: [1., 0., 0.],
            normal: [1., 0., 0.],
            friction: 0.2,
        };
        let p = plane.project(s).unwrap();
        assert!(p.contact);
        // RGWALL compares zero tangential and normal impulse magnitudes, so
        // this branch sticks even though the incoming tangent velocity is nonzero.
        assert_eq!(p.velocity, [0.; 3]);
        assert_eq!(p.acceleration, [0.; 3]);
        assert_eq!(p.wall_impulse, [0.; 3]);
        s.mass = -1.;
        assert!(curved.project(s).is_err());
        assert!(plane.project(s).is_err());
    }
}
