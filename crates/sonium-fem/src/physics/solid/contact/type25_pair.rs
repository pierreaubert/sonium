//! Force assembly for a selected TYPE25 secondary-node/main-face candidate.
//!
//! Combines nonadhesive INACTI=5, IVIS2=1 normal contact and default IFQ=10
//! isotropic friction. Search supplies geometry, stiffness and impact status.
//! `SecondaryHistory` enforces the deletion exclusion after the caller reports
//! the preceding impact's disposition. This is not a contact-search implementation.

// Rust guideline compliant 2026-02-21
use super::type25_friction::{FrictionInput, evaluate_friction};
use super::type25_normal::{CandidateHistory, ImpactKind, NormalInput};

/// Geometry and dynamic data for one selected contact candidate.
#[derive(Debug, Clone, Copy)]
pub struct PairInput {
    pub geometric_penetration: f64,
    pub normal: [f64; 3],
    /// Four-node interpolation; triangles use a zero fourth weight.
    pub weights: [f64; 4],
    pub main_velocity: [[f64; 3]; 4],
    pub main_mass: [f64; 4],
    pub secondary_velocity: [f64; 3],
    pub secondary_mass: f64,
    pub candidate_stiffness: f64,
    pub normal_damping: f64,
    pub friction_coefficient: f64,
    pub dt: f64,
    pub velocity_dt: f64,
    pub penetration_tolerance: f64,
    pub startup: bool,
    pub impact: ImpactKind,
}

/// Forces ready to scatter to the secondary and four main nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairResponse {
    pub secondary_force: [f64; 3],
    pub main_force: [[f64; 3]; 4],
    pub elastic_energy: f64,
    pub normal_dissipation_rate: f64,
    /// Signed source work using previous/current half viscous-force history.
    pub normal_source_work: f64,
    /// Signed friction work in the source convention, not pure dissipation.
    pub friction_source_work: f64,
}

/// Normal and friction histories associated with a selected secondary owner.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairHistory {
    pub normal: CandidateHistory,
    pub previous_friction: [f64; 3],
    pub current_friction: [f64; 3],
    /// PENE_OLD(3): half the most recently evaluated signed viscous force.
    pub half_damping_force: f64,
}

/// Disposition of the preceding local impact at the start of a cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviousImpact {
    /// The previously impacted main face still has nonzero stiffness.
    Retained,
    /// The previously impacted main face now has zero stiffness.
    Deleted,
    /// No positive preceding impact, including the cycle after deletion exclusion.
    None,
}

/// Secondary-node history with the I25IRTLM deletion exclusion.
///
/// This models local, nonadhesive impacts with an active secondary node. The
/// caller supplies search ownership and calls `prepare_cycle` once per cycle,
/// before evaluating any candidates. Distributed ownership and shooting-node
/// handling are not represented.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondaryHistory {
    history: PairHistory,
    eligible: bool,
}

impl Default for SecondaryHistory {
    fn default() -> Self {
        Self::new(PairHistory::default())
    }
}

impl SecondaryHistory {
    /// Initializes eligible secondary history, including restored force history.
    pub fn new(history: PairHistory) -> Self {
        Self {
            history,
            eligible: true,
        }
    }

    /// Returns the normal and friction history without bypassing cycle eligibility.
    pub fn history(&self) -> &PairHistory {
        &self.history
    }

    /// Reports whether contact search may admit this secondary during this cycle.
    pub fn eligible(&self) -> bool {
        self.eligible
    }

    /// Prepares retained history or excludes a node whose impacted face was deleted.
    ///
    /// I25IRTLM clears all force history and the penetration offset on deletion.
    /// The following cycle has no preceding positive impact and becomes eligible
    /// again. With no positive impact, the source clears viscous-work history,
    /// preserving friction, stiffness and offset; a new impact resets its offset.
    pub fn prepare_cycle(&mut self, previous: PreviousImpact) {
        self.eligible = previous != PreviousImpact::Deleted;
        match previous {
            PreviousImpact::Retained => self.history.advance_retained(),
            PreviousImpact::Deleted => self.history = PairHistory::default(),
            PreviousImpact::None => self.history.half_damping_force = 0.,
        }
    }

    /// Evaluates a candidate only when this secondary is eligible for contact.
    ///
    /// # Errors
    /// Rejects candidates during the deletion exclusion cycle, or invalid force
    /// inputs as described by `PairHistory::evaluate`. Errors preserve history.
    pub fn evaluate(&mut self, input: PairInput) -> Result<PairResponse, &'static str> {
        if !self.eligible {
            return Err("TYPE25 secondary excluded during impacted-face deletion cycle");
        }
        self.history.evaluate(input)
    }
}

impl PairHistory {
    /// Freezes the preceding cycle and clears current retained-contact history.
    pub fn advance_retained(&mut self) {
        self.normal.advance_retained();
        self.previous_friction = self.current_friction;
        self.current_friction = [0.; 3];
    }

    /// Computes balanced nodal forces and atomically updates candidate history.
    ///
    /// The same weights interpolate main velocity/mass and distribute force.
    /// Nodal masses are linearly weighted, not weighted by squared shape values.
    /// This preserves discrete force/velocity power duality. Angular momentum
    /// additionally depends on the supplied geometric projection and gap.
    ///
    /// # Errors
    /// Rejects invalid interpolation, masses, velocities, normal/friction inputs,
    /// and overflow. Failure leaves both normal and friction history unchanged.
    pub fn evaluate(&mut self, input: PairInput) -> Result<PairResponse, &'static str> {
        if input.weights.iter().any(|v| !v.is_finite())
            || !self.half_damping_force.is_finite()
            || (input.weights.iter().sum::<f64>() - 1.).abs() > 1e-10
            || input.main_mass.iter().any(|v| !v.is_finite() || *v < 0.)
            || input
                .main_velocity
                .iter()
                .flatten()
                .chain(&input.secondary_velocity)
                .any(|v| !v.is_finite())
        {
            return Err("invalid TYPE25 face interpolation");
        }
        let mut next = *self;
        let mut relative_velocity = input.secondary_velocity;
        let mut main_mass = 0.;
        for (node, weight) in input.weights.iter().enumerate() {
            main_mass += weight * input.main_mass[node];
            for (component, value) in relative_velocity.iter_mut().enumerate() {
                *value -= weight * input.main_velocity[node][component];
            }
        }
        let normal_velocity = (0..3).map(|i| input.normal[i] * relative_velocity[i]).sum();
        let normal = next.normal.evaluate(
            NormalInput {
                penetration: input.geometric_penetration,
                normal_velocity,
                candidate_stiffness: input.candidate_stiffness,
                secondary_mass: input.secondary_mass,
                interpolated_main_mass: main_mass,
                damping_ratio: input.normal_damping,
                dt: input.dt,
                penetration_tolerance: input.penetration_tolerance,
                startup: input.startup,
            },
            input.impact,
        )?;
        let shifted = (input.geometric_penetration - next.normal.penetration_offset).max(0.);
        // I25FOR3 retains PENE_OLD(3) across positive retained impacts, skips
        // zero penetration, and weights both half forces with current VN*DT1.
        let normal_source_work = if shifted > 0. {
            let half_force = 0.5 * normal.damping_coefficient * normal_velocity;
            let work = (next.half_damping_force + half_force) * normal_velocity * input.dt;
            next.half_damping_force = half_force;
            work
        } else {
            0.
        };
        if !normal_source_work.is_finite() || !next.half_damping_force.is_finite() {
            return Err("TYPE25 normal work overflow");
        }
        let friction = evaluate_friction(
            FrictionInput {
                penetration: shifted,
                normal: input.normal,
                relative_velocity,
                normal_force: input.normal.map(|n| -normal.secondary_force * n),
                candidate_stiffness: input.candidate_stiffness,
                coefficient: input.friction_coefficient,
                velocity_dt: input.velocity_dt,
                dt: input.dt,
            },
            next.previous_friction,
            &mut next.current_friction,
        )?;
        let secondary_force = std::array::from_fn(|i| {
            normal.secondary_force * input.normal[i] - friction.main_force[i]
        });
        let main_force = input.weights.map(|w| secondary_force.map(|f| -w * f));
        if secondary_force
            .iter()
            .chain(main_force.iter().flatten())
            .any(|f| !f.is_finite())
        {
            return Err("TYPE25 nodal force overflow");
        }
        *self = next;
        Ok(PairResponse {
            secondary_force,
            main_force,
            elastic_energy: normal.elastic_energy,
            normal_dissipation_rate: normal.dissipation_rate,
            normal_source_work,
            friction_source_work: friction.source_work,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> PairInput {
        PairInput {
            geometric_penetration: 0.1,
            normal: [0., 0., 1.],
            weights: [0.1, 0.2, 0.3, 0.4],
            main_velocity: [[1., 0., 0.], [0., 2., 0.], [0., 0., 3.], [-1., -2., -3.]],
            main_mass: [2., 3., 5., 11.],
            secondary_velocity: [1., 2., -1.],
            secondary_mass: 2.,
            candidate_stiffness: 200.,
            normal_damping: 0.05,
            friction_coefficient: 0.2,
            dt: 0.01,
            velocity_dt: 0.0075,
            penetration_tolerance: 1e-10,
            startup: true,
            impact: ImpactKind::Unclassified,
        }
    }

    #[test]
    fn deleted_face_excludes_forces_then_new_impact_seeds_fresh_history() {
        let mut secondary = SecondaryHistory::default();
        secondary.evaluate(input()).unwrap();
        assert!(secondary.history().normal.current.penetration > 0.);
        secondary.prepare_cycle(PreviousImpact::Deleted);
        assert_eq!(*secondary.history(), PairHistory::default());
        let saved = secondary;
        assert!(secondary.evaluate(input()).is_err());
        assert_eq!(secondary, saved);
        secondary.prepare_cycle(PreviousImpact::None);
        let response = secondary
            .evaluate(PairInput {
                startup: false,
                impact: ImpactKind::New,
                ..input()
            })
            .unwrap();
        assert_eq!(response, PairResponse::default());
        assert_eq!(secondary.history().normal.penetration_offset, 0.1);
        assert_eq!(secondary.history().normal.current.stiffness, 200.);
        secondary.prepare_cycle(PreviousImpact::Retained);
        let response = secondary
            .evaluate(PairInput {
                startup: false,
                impact: ImpactKind::Existing,
                geometric_penetration: 0.105,
                ..input()
            })
            .unwrap();
        assert!(response.secondary_force[2] > 0.);
    }

    #[test]
    fn force_scatter_balances_momentum_and_preserves_power() {
        let i = input();
        let result = PairHistory::default().evaluate(i).unwrap();
        for component in 0..3 {
            let sum = result.secondary_force[component]
                + result.main_force.iter().map(|f| f[component]).sum::<f64>();
            assert!(sum.abs() < 1e-14);
        }
        let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
        let relative = std::array::from_fn(|k| {
            i.secondary_velocity[k]
                - (0..4)
                    .map(|n| i.weights[n] * i.main_velocity[n][k])
                    .sum::<f64>()
        });
        let nodal_power = dot(result.secondary_force, i.secondary_velocity)
            + (0..4)
                .map(|n| dot(result.main_force[n], i.main_velocity[n]))
                .sum::<f64>();
        assert!((nodal_power - dot(result.secondary_force, relative)).abs() < 1e-14);
        assert!(result.secondary_force[0] < 0. && result.secondary_force[1] < 0.);
        assert!(result.secondary_force[2] > 10.);
        let expected_damping = 0.05 * (200. * 2. * 6.7 / 8.7_f64).sqrt();
        assert!((result.secondary_force[2] - (10. + 0.7 * expected_damping)).abs() < 1e-14);
    }

    #[test]
    fn zero_source_normal_preserves_energy_but_produces_no_force() {
        let mut history = PairHistory::default();
        let response = history
            .evaluate(PairInput {
                normal: [0.; 3],
                ..input()
            })
            .unwrap();
        assert_eq!(response.secondary_force, [0.; 3]);
        assert_eq!(response.main_force, [[0.; 3]; 4]);
        assert_eq!(response.normal_dissipation_rate, 0.);
        assert_eq!(response.friction_source_work, 0.);
        assert!((response.elastic_energy - 0.5).abs() < 1e-14);
        assert_eq!(history.current_friction, [0.; 3]);
    }

    #[test]
    fn history_rollover_and_failed_friction_are_atomic() {
        let mut history = PairHistory::default();
        let i = input();
        history.evaluate(i).unwrap();
        let current = history.current_friction;
        history.advance_retained();
        assert_eq!(history.previous_friction, current);
        assert_eq!(history.current_friction, [0.; 3]);
        let saved = history;
        assert!(
            history
                .evaluate(PairInput {
                    friction_coefficient: -1.,
                    ..i
                })
                .is_err()
        );
        assert_eq!(history, saved);
        let zero = history
            .evaluate(PairInput {
                geometric_penetration: 0.,
                ..i
            })
            .unwrap();
        assert_eq!(zero, PairResponse::default());
        assert_eq!(history.current_friction, [0.; 3]);
    }

    #[test]
    fn damping_work_can_be_signed_during_unloading_and_resets_without_owner() {
        let mut secondary = SecondaryHistory::default();
        let mut i = input();
        i.main_velocity = [[0.; 3]; 4];
        i.secondary_velocity = [0., 0., -1.];
        let loading = secondary.evaluate(i).unwrap();
        assert!(loading.normal_source_work > 0.);
        secondary.prepare_cycle(PreviousImpact::Retained);
        i.secondary_velocity[2] = 0.5;
        let unloading = secondary.evaluate(i).unwrap();
        assert!(unloading.normal_source_work < 0.);
        assert!(unloading.normal_dissipation_rate > 0.);
        secondary.prepare_cycle(PreviousImpact::None);
        assert_eq!(secondary.history().half_damping_force, 0.);
        let fresh = secondary.evaluate(i).unwrap();
        assert!(fresh.normal_source_work > 0.);
    }
}
