//! Inelastic nodal contact with translating rigid cylinders.
//!
//! This is a discrete projection for lumped-mass explicit dynamics. The caller
//! advances unconstrained positions and velocities first, then applies contact.
//! Cylinders are infinite along their axis; positions must not cross the axis
//! in a single step. Kinetic loss and wall work are returned separately.

// Rust guideline compliant 2026-02-21

/// An infinite rigid cylinder with prescribed translational motion.
#[derive(Debug, Clone, Copy)]
pub struct RigidCylinder {
    center: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    velocity: [f64; 3],
    friction: f64,
}

/// Momentum and energy exchanged by one nodal contact projection.
#[derive(Debug, Clone, Copy, Default)]
pub struct CylinderImpulse {
    /// Impulse applied to the node; the cylinder receives its negative.
    pub impulse: [f64; 3],
    /// Position correction applied to the unconstrained node.
    pub correction: [f64; 3],
    /// Work supplied by the prescribed cylinder velocity.
    pub wall_work: f64,
    /// Nonnegative kinetic energy lost in the cylinder frame.
    pub dissipated: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

impl RigidCylinder {
    /// Construct a translating cylinder with Coulomb friction.
    ///
    /// The axis is normalized. Positive gaps describe the exterior, which is
    /// the admissible side. All lengths, masses and times must use consistent units.
    ///
    /// # Panics
    /// Panics for nonfinite input, zero axis, nonpositive radius, or negative friction.
    pub fn new(
        center: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        velocity: [f64; 3],
        friction: f64,
    ) -> Self {
        assert!(
            center
                .into_iter()
                .chain(axis)
                .chain(velocity)
                .all(f64::is_finite)
        );
        let norm = dot(axis, axis).sqrt();
        assert!(norm.is_finite() && norm > 0.0);
        assert!(radius.is_finite() && radius > 0.0);
        assert!(friction.is_finite() && friction >= 0.0);
        Self {
            center,
            axis: axis.map(|v| v / norm),
            radius,
            velocity,
            friction,
        }
    }

    /// Return signed distance from the cylindrical surface.
    #[must_use]
    pub fn gap(&self, position: [f64; 3]) -> f64 {
        let relative = std::array::from_fn(|i| position[i] - self.center[i]);
        let axial = dot(relative, self.axis);
        let radial = std::array::from_fn(|i| relative[i] - axial * self.axis[i]);
        dot(radial, radial).sqrt() - self.radius
    }

    /// Project a penetrating node and remove approaching normal velocity.
    ///
    /// Tangential impulse opposes slip and is bounded by `mu` times normal
    /// impulse; it sticks when that bound can cancel all slip. A separating
    /// node receives no impulse. Position correction is reported separately:
    /// callers must account for its change to elastic energy, since that change
    /// is not included in this purely kinetic impulse balance.
    ///
    /// # Panics
    /// Panics for invalid mass/state or when a penetrating point lies on the axis.
    pub fn project(
        &self,
        mass: f64,
        position: &mut [f64; 3],
        velocity: &mut [f64; 3],
    ) -> CylinderImpulse {
        assert!(mass.is_finite() && mass > 0.0);
        assert!(
            position
                .iter()
                .chain(velocity.iter())
                .all(|v| v.is_finite())
        );
        let relative = std::array::from_fn(|i| position[i] - self.center[i]);
        let axial = dot(relative, self.axis);
        let radial = std::array::from_fn(|i| relative[i] - axial * self.axis[i]);
        let distance = dot(radial, radial).sqrt();
        if distance > self.radius {
            return CylinderImpulse::default();
        }
        assert!(
            distance > 0.0,
            "cylinder projection is undefined on its axis"
        );
        let normal = radial.map(|v| v / distance);
        let correction = normal.map(|v| (self.radius - distance) * v);
        let relative_v = std::array::from_fn(|i| velocity[i] - self.velocity[i]);
        let normal_v = dot(relative_v, normal);
        let normal_impulse = mass * (-normal_v).max(0.0);
        let tangent = std::array::from_fn(|i| relative_v[i] - normal_v * normal[i]);
        let slip = dot(tangent, tangent).sqrt();
        let tangential_scale = if slip > 0.0 {
            mass.min(self.friction * normal_impulse / slip)
        } else {
            0.0
        };
        let impulse =
            std::array::from_fn(|i| normal_impulse * normal[i] - tangential_scale * tangent[i]);
        for i in 0..3 {
            position[i] += correction[i];
            velocity[i] += impulse[i] / mass;
        }
        // Exact discrete kinetic identity, including the quadratic impulse term.
        let dissipated = -dot(impulse, relative_v) - 0.5 * dot(impulse, impulse) / mass;
        CylinderImpulse {
            impulse,
            correction,
            wall_work: dot(impulse, self.velocity),
            dissipated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_cylinder_impulse_balances_energy_and_sticks() {
        let wall = RigidCylinder::new([0.0; 3], [0.0, 2.0, 0.0], 2.0, [0.0, 0.0, 0.3], 0.5);
        let mut p = [0.0, 4.0, 1.9];
        let mut v = [0.1, 0.0, -1.0];
        let old = v;
        let result = wall.project(2.0, &mut p, &mut v);
        assert!(wall.gap(p).abs() < 1e-14);
        assert!(v[0].abs() < 1e-14 && v[1].abs() < 1e-14 && (v[2] - 0.3).abs() < 1e-14);
        let kinetic_change = dot(v, v) - dot(old, old);
        assert!((kinetic_change - result.wall_work + result.dissipated).abs() < 1e-14);
        assert!(result.dissipated > 0.0);
    }

    #[test]
    fn friction_obeys_coulomb_bound_and_cylinder_geometry() {
        let wall = RigidCylinder::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, [0.0; 3], 0.1);
        let mut p = [1.6, 3.0, 0.6];
        let mut v = [-1.0, 5.0, -1.0];
        let result = wall.project(1.0, &mut p, &mut v);
        let normal = [
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
        ];
        let jn = dot(result.impulse, normal);
        assert!((result.impulse[1].abs() - 0.1 * jn).abs() < 1e-14);
        assert!(dot(v, normal).abs() < 1e-14);
        assert!(wall.gap(p).abs() < 1e-14);
    }

    #[test]
    fn separated_and_releasing_nodes_have_no_adhesion() {
        let wall = RigidCylinder::new([0.0; 3], [0.0, 1.0, 0.0], 1.0, [0.0; 3], 0.2);
        for radius in [1.0, 1.1] {
            let mut p = [radius, 0.0, 0.0];
            let mut v = [1.0, 2.0, 0.0];
            let impulse = wall.project(1.0, &mut p, &mut v);
            assert_eq!(impulse.impulse, [0.0; 3]);
            assert_eq!(v, [1.0, 2.0, 0.0]);
        }
    }
}
