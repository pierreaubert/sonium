//! Normal force kernel for TYPE25 without adhesion or global stiffness override.
//!
//! Implements the I25FOR3 history reduction and IVIS2=1 damping branch.
//! The caller owns search, normal orientation, interpolation, history indexing
//! and cycle rollover. This kernel does not implement tangential friction.

// Rust guideline compliant 2026-02-21
/// Penetration and unreduced stiffness stored for one contact history owner.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NormalHistory {
    pub penetration: f64,
    /// Stiffness before the force law's factor of one half.
    pub stiffness: f64,
}

/// Inputs for the nonadhesive, linear-viscosity normal contact branch.
#[derive(Debug, Clone, Copy)]
pub struct NormalInput {
    pub penetration: f64,
    /// Relative secondary-minus-main velocity along the main face normal.
    pub normal_velocity: f64,
    pub candidate_stiffness: f64,
    pub secondary_mass: f64,
    /// Sum of main nodal masses times interpolation weights (not squared weights).
    pub interpolated_main_mass: f64,
    pub damping_ratio: f64,
    pub dt: f64,
    /// Source EPP tolerance for geometric penetration jumps.
    pub penetration_tolerance: f64,
    pub startup: bool,
}

/// Normal force and elastic storage, excluding tangential contributions.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NormalResponse {
    /// Force on the secondary node in the main face normal direction.
    pub secondary_force: f64,
    pub elastic_energy: f64,
    pub damping_coefficient: f64,
    /// Positive normal viscous dissipation rate.
    pub dissipation_rate: f64,
    pub spring_stiffness: f64,
}

/// Contact classification supplied by TYPE25 search, not inferred from penetration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactKind {
    /// Positive IRTLM status, including initial overlaps at startup.
    Existing,
    /// Negative IRTLM status: establish a fresh penetration offset.
    New,
    /// Zero IRTLM status: neither initialization condition applies.
    Unclassified,
}

/// Nonadhesive INACTI=5 normal history for one secondary-node owner.
///
/// Search must select the owner and handle deletion/re-impact eligibility.
/// This state does not track a face, friction, or search timing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CandidateHistory {
    pub previous: NormalHistory,
    pub current: NormalHistory,
    pub penetration_offset: f64,
}

impl CandidateHistory {
    /// Rolls retained-contact history forward exactly once before a new cycle.
    ///
    /// This is the normal-history portion of I25IRTLM. Do not call it between
    /// candidates in the same cycle. Deletion instead requires clearing the
    /// state and excluding the secondary node for the source's delay cycle.
    pub fn advance_retained(&mut self) {
        self.previous = self.current;
        self.current = NormalHistory::default();
    }

    /// Applies INACTI=5 offset, zero-penetration seeding, then the normal force.
    ///
    /// Input penetration is the geometric overlap before offset removal.
    /// I25DST3_3 sets the offset at initial contact and every new impact;
    /// I25MAINF seeds current stiffness when adjusted penetration is zero.
    /// A later retained cycle uses that stiffness even if the previous
    /// force-producing penetration was zero.
    ///
    /// # Errors
    /// Rejects invalid normal inputs or offset. Failure leaves history intact.
    pub fn evaluate(
        &mut self,
        mut input: NormalInput,
        impact: ImpactKind,
    ) -> Result<NormalResponse, &'static str> {
        if !input.penetration.is_finite()
            || input.penetration < 0.0
            || !self.penetration_offset.is_finite()
            || self.penetration_offset < 0.0
        {
            return Err("invalid TYPE25 penetration offset input");
        }
        let mut next = *self;
        if input.penetration > 0.0 {
            if input.startup && impact == ImpactKind::Existing {
                next.penetration_offset = next.penetration_offset.max(input.penetration);
            }
            if impact == ImpactKind::New {
                next.penetration_offset = input.penetration;
            }
            input.penetration = (input.penetration - next.penetration_offset).max(0.0);
        }
        // Validate all inputs before applying the caller's zero-gap seeding.
        let response = evaluate_normal(input, next.previous, &mut next.current)?;
        if input.penetration == 0.0 && input.candidate_stiffness > 0.0 {
            next.current.stiffness = next.current.stiffness.max(input.candidate_stiffness);
        }
        *self = next;
        Ok(response)
    }
}

/// Evaluates one candidate while retaining caller-managed history ownership.
///
/// `previous` is the frozen preceding-cycle slot. `current` is the current-cycle
/// slot: startup takes maxima, subsequent calls overwrite it as I25FOR3 does.
/// Zero penetration leaves history untouched and produces zero force. Damping
/// is not clamped to keep the total force repulsive; the source has no such
/// clamp in IVIS2=1. No stability stiffness or friction bound is returned.
///
/// # Errors
/// Rejects nonfinite inputs, negative masses/stiffness/penetration/damping,
/// nonpositive timestep and overflow. Errors leave current history unchanged.
pub fn evaluate_normal(
    input: NormalInput,
    previous: NormalHistory,
    current: &mut NormalHistory,
) -> Result<NormalResponse, &'static str> {
    let nonnegative = [
        input.penetration,
        input.candidate_stiffness,
        input.secondary_mass,
        input.interpolated_main_mass,
        input.damping_ratio,
        input.penetration_tolerance,
        previous.penetration,
        previous.stiffness,
        current.penetration,
        current.stiffness,
    ];
    if nonnegative.iter().any(|v| !v.is_finite() || *v < 0.0)
        || !input.normal_velocity.is_finite()
        || !input.dt.is_finite()
        || input.dt <= 0.0
    {
        return Err("invalid TYPE25 normal contact input");
    }
    if input.penetration == 0.0 {
        return Ok(NormalResponse::default());
    }
    let dp = (-input.normal_velocity * input.dt).max(0.0);
    let stiffness = if input.startup {
        input.candidate_stiffness
    } else if input.penetration > previous.penetration + dp + input.penetration_tolerance {
        previous.stiffness * (previous.penetration / input.penetration)
            + input.candidate_stiffness * (dp / input.penetration)
    } else {
        previous.stiffness
    };
    let next = if input.startup {
        NormalHistory {
            penetration: current.penetration.max(input.penetration),
            stiffness: current.stiffness.max(stiffness),
        }
    } else {
        NormalHistory {
            penetration: input.penetration,
            stiffness,
        }
    };
    let k = 0.5 * stiffness;
    let mass_sum = (input.secondary_mass + input.interpolated_main_mass).max(1e-30);
    let vis2 = 2.0 * k * input.secondary_mass * input.interpolated_main_mass / mass_sum;
    let damping = k / k.max(1e-30) * input.damping_ratio * vis2.sqrt();
    let response = NormalResponse {
        secondary_force: k * input.penetration - damping * input.normal_velocity,
        elastic_energy: 0.5 * k * input.penetration.powi(2),
        damping_coefficient: damping,
        dissipation_rate: damping * input.normal_velocity.powi(2),
        spring_stiffness: k,
    };
    if !dp.is_finite()
        || !vis2.is_finite()
        || !mass_sum.is_finite()
        || [
            response.secondary_force,
            response.elastic_energy,
            response.damping_coefficient,
            response.dissipation_rate,
            response.spring_stiffness,
        ]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("TYPE25 normal contact overflow");
    }
    *current = next;
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> NormalInput {
        NormalInput {
            penetration: 0.2,
            normal_velocity: -1.0,
            candidate_stiffness: 200.0,
            secondary_mass: 2.0,
            interpolated_main_mass: 6.0,
            damping_ratio: 0.05,
            dt: 0.01,
            penetration_tolerance: 1e-12,
            startup: true,
        }
    }

    #[test]
    fn initial_overlap_seeds_force_for_subsequent_loading() {
        let mut history = CandidateHistory::default();
        let mut i = input();
        assert_eq!(
            history.evaluate(i, ImpactKind::Existing).unwrap(),
            NormalResponse::default()
        );
        assert_eq!(history.penetration_offset, 0.2);
        assert_eq!(
            history.current,
            NormalHistory {
                penetration: 0.0,
                stiffness: 200.0
            }
        );
        history.advance_retained();
        i.startup = false;
        i.penetration = 0.205;
        let response = history.evaluate(i, ImpactKind::Existing).unwrap();
        assert_eq!(response.spring_stiffness, 100.0);
        assert!((response.elastic_energy - 0.00125).abs() < 1e-14);
        history.advance_retained();
        i.penetration = 0.3;
        assert_eq!(
            history.evaluate(i, ImpactKind::New).unwrap(),
            NormalResponse::default()
        );
        assert_eq!(history.penetration_offset, 0.3);
        let saved = history;
        i.candidate_stiffness = f64::NAN;
        assert!(history.evaluate(i, ImpactKind::New).is_err());
        assert_eq!(history, saved);
    }

    #[test]
    fn startup_history_and_mass_weighted_damping() {
        let mut current = NormalHistory::default();
        let r = evaluate_normal(input(), NormalHistory::default(), &mut current).unwrap();
        assert_eq!(
            current,
            NormalHistory {
                penetration: 0.2,
                stiffness: 200.0
            }
        );
        assert_eq!(r.spring_stiffness, 100.0);
        assert!((r.elastic_energy - 2.0).abs() < 1e-14);
        assert!((r.damping_coefficient - 0.05 * 300.0_f64.sqrt()).abs() < 1e-14);
        assert!((r.secondary_force - 20.0 - r.damping_coefficient).abs() < 1e-14);
        let mut next = input();
        next.penetration = 0.1;
        next.candidate_stiffness = 50.0;
        evaluate_normal(next, NormalHistory::default(), &mut current).unwrap();
        assert_eq!(current.stiffness, 200.0);
        assert_eq!(current.penetration, 0.2);
    }

    #[test]
    fn geometric_jump_reduces_stiffness_but_physical_loading_preserves_it() {
        let previous = NormalHistory {
            penetration: 0.1,
            stiffness: 100.0,
        };
        let mut current = previous;
        let mut i = input();
        i.startup = false;
        let r = evaluate_normal(i, previous, &mut current).unwrap();
        assert!((current.stiffness - 60.0).abs() < 1e-14);
        assert!((r.spring_stiffness - 30.0).abs() < 1e-14);
        i.penetration = 0.105;
        evaluate_normal(i, previous, &mut current).unwrap();
        assert_eq!(current.stiffness, 100.0);
    }

    #[test]
    fn separating_damping_is_not_clamped_and_zero_gap_does_not_reset_history() {
        let mut current = NormalHistory::default();
        let mut i = input();
        i.normal_velocity = 100.0;
        assert!(
            evaluate_normal(i, NormalHistory::default(), &mut current)
                .unwrap()
                .secondary_force
                < 0.0
        );
        let saved = current;
        i.penetration = 0.0;
        assert_eq!(
            evaluate_normal(i, saved, &mut current).unwrap(),
            NormalResponse::default()
        );
        assert_eq!(current, saved);
        i.dt = f64::NAN;
        assert!(evaluate_normal(i, saved, &mut current).is_err());
        assert_eq!(current, saved);
    }
}
