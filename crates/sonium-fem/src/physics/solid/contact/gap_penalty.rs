//! Conservative nonlinear normal penalty for contact with a finite gap.

// Rust guideline compliant 2026-02-21

/// A normal penalty whose resistance diverges at complete gap closure.
///
/// For overlap `d` and gap `g`, the compressive force magnitude is
/// `k*d/(1-d/g)`. The supplied stiffness is the effective initial stiffness;
/// TYPE7 callers use half their assembled pair stiffness. Geometry, pair
/// stiffness assembly, damping, friction and initial-overlap exclusions are
/// separate responsibilities. This law never silently caps penetration.
#[derive(Clone, Copy, Debug)]
pub struct GapPenalty {
    stiffness: f64,
    gap: f64,
}

/// Normal force, tangent and potential of a finite-gap penalty.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GapPenaltyResponse {
    /// Compressive force magnitude, conjugate to increasing overlap.
    pub force: f64,
    /// Derivative of force with respect to overlap, on the active side.
    pub tangent: f64,
    /// Recoverable contact energy, zero at first contact.
    pub energy: f64,
}

/// Viscous and Coulomb parameters for unfiltered finite-gap contact.
#[derive(Clone, Copy, Debug)]
pub struct GapContactDamping {
    /// Linear normal damping ratio.
    pub normal_ratio: f64,
    /// Quadratic compression damping ratio; its square enters the coefficient.
    pub quadratic_ratio: f64,
    /// Tangential viscous ratio before Coulomb limiting.
    pub tangential_ratio: f64,
    /// Nonnegative Coulomb coefficient.
    pub friction: f64,
}

/// Elastic and dissipative contact response in a local orthonormal frame.
#[derive(Clone, Copy, Debug)]
pub struct GapContactResponse {
    /// Conservative normal response.
    pub elastic: GapPenaltyResponse,
    /// Total outward normal force, including damping against normal velocity.
    pub normal_force: f64,
    /// Normal damping coefficient before multiplication by relative velocity.
    ///
    /// Explicit TYPE7 timestep selection adds this coefficient divided by the
    /// force-update interval to the elastic tangent stiffness.
    pub normal_damping_coefficient: f64,
    /// Two tangential force components opposing relative sliding.
    pub tangential_force: [f64; 2],
    /// Nonnegative normal damping power.
    pub normal_dissipation: f64,
    /// Nonnegative friction power.
    pub friction_dissipation: f64,
}

impl GapPenalty {
    /// Construct a finite-gap penalty with positive initial stiffness.
    ///
    /// # Errors
    /// Rejects nonfinite or nonpositive stiffness and gap.
    pub fn new(stiffness: f64, gap: f64) -> Result<Self, String> {
        if !stiffness.is_finite() || !gap.is_finite() || stiffness <= 0. || gap <= 0. {
            return Err("invalid finite-gap contact penalty".into());
        }
        Ok(Self { stiffness, gap })
    }

    /// Evaluate the conservative normal response at the supplied overlap.
    ///
    /// Negative overlap is separated contact and returns zero. At zero overlap
    /// the active-side tangent is returned; force and energy remain zero.
    ///
    /// # Errors
    /// Rejects nonfinite overlap, complete gap closure, and response overflow.
    pub fn response(&self, overlap: f64) -> Result<GapPenaltyResponse, String> {
        if !overlap.is_finite() || overlap >= self.gap {
            return Err("contact overlap reaches or exceeds finite-gap domain".into());
        }
        if overlap < 0. {
            return Ok(GapPenaltyResponse::default());
        }
        let ratio = overlap / self.gap;
        let remaining = 1. - ratio;
        // [-r-ln(1-r)]/r^2 has a regular limit of 1/2 at r=0.
        // Its series avoids cancellation for very small contact overlaps.
        let potential = if ratio < 1e-4 {
            0.5 + ratio * (1. / 3. + ratio * (0.25 + ratio * (0.2 + ratio / 6.)))
        } else {
            (-ratio - (-ratio).ln_1p()) / (ratio * ratio)
        };
        let response = GapPenaltyResponse {
            force: self.stiffness * overlap / remaining,
            tangent: self.stiffness / (remaining * remaining),
            energy: self.stiffness * overlap * overlap * potential,
        };
        if ![response.force, response.tangent, response.energy]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err("finite-gap contact response overflow".into());
        }
        Ok(response)
    }

    /// Evaluate quadratic normal damping and unfiltered viscous Coulomb friction.
    ///
    /// Positive normal velocity opens the gap. Relative velocity is expressed
    /// in an orthonormal normal/tangent frame. The caller supplies the effective
    /// contact mass. This is the TYPE7 quadratic-viscosity, unfiltered total
    /// friction branch; it does not implement history filtering or tied contact.
    /// Opening damping is retained without a tensile-force clamp, as required
    /// by that branch. Friction is capped using the total normal-force magnitude.
    ///
    /// Zero effective mass retains the elastic force and has zero viscous and
    /// frictional forces. This supports massless secondary nodes whose motion
    /// is imposed by a separate kinematic or acceleration condition.
    ///
    /// # Errors
    /// Rejects invalid damping, velocities or mass, closure of the finite gap,
    /// and arithmetic overflow.
    pub fn damped_response(
        &self,
        overlap: f64,
        normal_velocity: f64,
        tangential_velocity: [f64; 2],
        effective_mass: f64,
        damping: GapContactDamping,
    ) -> Result<GapContactResponse, String> {
        if ![
            normal_velocity,
            tangential_velocity[0],
            tangential_velocity[1],
            effective_mass,
        ]
        .iter()
        .all(|v| v.is_finite())
            || effective_mass < 0.
            || ![
                damping.normal_ratio,
                damping.quadratic_ratio,
                damping.tangential_ratio,
                damping.friction,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("invalid dissipative contact parameters".into());
        }
        let elastic = self.response(overlap)?;
        if overlap <= 0. {
            return Ok(GapContactResponse {
                elastic,
                normal_force: 0.,
                normal_damping_coefficient: 0.,
                tangential_force: [0.; 2],
                normal_dissipation: 0.,
                friction_dissipation: 0.,
            });
        }
        let factor = 1. / (1. - overlap / self.gap);
        let secant = self.stiffness * factor;
        let viscous_scale =
            (2. * secant * effective_mass * if normal_velocity < 0. { factor } else { 1. }).sqrt();
        let coefficient = damping.normal_ratio * viscous_scale
            + damping.quadratic_ratio.powi(2) * 2. * effective_mass * (-normal_velocity).max(0.)
                / (self.gap - overlap);
        let normal_force = elastic.force - coefficient * normal_velocity;
        let speed = tangential_velocity[0].hypot(tangential_velocity[1]);
        let tangent_coefficient = if speed == 0. {
            0.
        } else {
            (damping.tangential_ratio * viscous_scale)
                .min(damping.friction * normal_force.abs() / speed)
        };
        let tangential_force = tangential_velocity.map(|v| -tangent_coefficient * v);
        let normal_dissipation = coefficient * normal_velocity * normal_velocity;
        let friction_dissipation = tangent_coefficient * speed * speed;
        if ![
            normal_force,
            tangential_force[0],
            tangential_force[1],
            normal_dissipation,
            friction_dissipation,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err("dissipative contact response overflow".into());
        }
        Ok(GapContactResponse {
            elastic,
            normal_force,
            normal_damping_coefficient: coefficient,
            tangential_force,
            normal_dissipation,
            friction_dissipation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn potential_force_and_tangent_are_work_conjugate() {
        let law = GapPenalty::new(730., 0.0045).unwrap();
        for ratio in [0.001, 0.05, 0.3, 0.8, 0.95] {
            let d = ratio * 0.0045;
            let h = 1e-8 * 0.0045;
            let center = law.response(d).unwrap();
            let plus = law.response(d + h).unwrap();
            let minus = law.response(d - h).unwrap();
            let energy_gradient = (plus.energy - minus.energy) / (2. * h);
            let force_gradient = (plus.force - minus.force) / (2. * h);
            assert!((energy_gradient / center.force - 1.).abs() < 1e-6);
            assert!((force_gradient / center.tangent - 1.).abs() < 1e-6);
            assert!(center.force > 0. && center.energy > 0. && center.tangent > 0.);
        }
    }

    #[test]
    fn separation_small_overlap_and_gap_barrier() {
        let law = GapPenalty::new(2., 1.).unwrap();
        assert_eq!(law.response(-0.1).unwrap(), GapPenaltyResponse::default());
        assert_eq!(law.response(0.).unwrap().tangent, 2.);
        let tiny = law.response(1e-12).unwrap();
        assert!((tiny.energy / 1e-24 - 1.).abs() < 1e-11);
        let half = law.response(0.5).unwrap();
        assert!((half.force - 2.).abs() < 1e-14);
        assert!((half.tangent - 8.).abs() < 1e-14);
        assert!(law.response(0.99).unwrap().force > half.force);
        assert!(law.response(1.).is_err());
        assert!(law.response(f64::NAN).is_err());
        assert!(GapPenalty::new(0., 1.).is_err());
        assert!(GapPenalty::new(1., f64::INFINITY).is_err());
    }

    #[test]
    fn contact_power_balances_storage_and_dissipation() {
        let law = GapPenalty::new(1000., 0.01).unwrap();
        let damping = GapContactDamping {
            normal_ratio: 0.05,
            quadratic_ratio: 0.4,
            tangential_ratio: 1.,
            friction: 0.2,
        };
        for vn in [-0.3, 0.2] {
            for vt in [[0., 0.], [0.001, -0.002], [3., -4.]] {
                let r = law.damped_response(0.002, vn, vt, 0.1, damping).unwrap();
                let power = r.normal_force * vn
                    + r.tangential_force[0] * vt[0]
                    + r.tangential_force[1] * vt[1];
                // d(overlap)/dt = -vn, so stored-energy rate is -elastic.force*vn.
                let balance =
                    power - r.elastic.force * vn + r.normal_dissipation + r.friction_dissipation;
                assert!(balance.abs() < 1e-12);
                assert!(r.normal_dissipation >= 0. && r.friction_dissipation >= 0.);
                assert!(
                    r.tangential_force[0].hypot(r.tangential_force[1])
                        <= 0.2 * r.normal_force.abs() + 1e-12
                );
            }
        }
        assert!(
            law.damped_response(0.002, 0., [0., 0.], f64::NAN, damping)
                .is_err()
        );
    }

    #[test]
    fn massless_secondary_retains_elastic_contact_without_artificial_damping() {
        let law = GapPenalty::new(1000., 0.01).unwrap();
        let damping = GapContactDamping {
            normal_ratio: 0.05,
            quadratic_ratio: 0.4,
            tangential_ratio: 1.,
            friction: 0.2,
        };
        let response = law
            .damped_response(0.002, -0.3, [2., -1.], 0., damping)
            .unwrap();
        assert_eq!(response.normal_force, law.response(0.002).unwrap().force);
        assert_eq!(response.normal_dissipation, 0.);
        assert_eq!(response.friction_dissipation, 0.);
        assert_eq!(response.tangential_force, [0.; 2]);
        assert!(
            law.damped_response(0.002, -0.3, [2., -1.], -1., damping)
                .is_err()
        );
    }
}
