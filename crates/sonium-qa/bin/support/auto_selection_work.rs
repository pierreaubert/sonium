//! Independent constrained nodal work and complete constitutive-field balance.
//!
//! Forces, reactions and actual velocity kicks determine work independently of
//! source-format reporting. Physical material/spring/contact storage and QEPH
//! damping close that nodal work at each force epoch. Added inertia has a
//! separate kinetic-energy injection ledger and is never counted as work.

// Rust guideline compliant 2026-10-09
use super::{State, Step};
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Ledger {
    cycle: usize,
    initial_kinetic: Option<f64>,
    completed_external: f64,
    completed_internal: f64,
    completed_injection: f64,
    contact_damping: f64,
    contact_friction: f64,
    peak_external: f64,
    maximum_local: f64,
    maximum_cumulative: f64,
    maximum_field: f64,
}
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Sample {
    pub(crate) external: f64,
    pub(crate) internal_nodal: f64,
    pub(crate) material_and_numerical: f64,
    pub(crate) kinetic: f64,
    pub(crate) injection: f64,
    pub(crate) local_kinetic_residual: f64,
    pub(crate) cumulative_kinetic_residual: f64,
    pub(crate) field_residual: f64,
}
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Audit {
    pub(crate) epochs: usize,
    pub(crate) peak_external: f64,
    pub(crate) local_kinetic: f64,
    pub(crate) cumulative_kinetic: f64,
    pub(crate) field_work: f64,
}
impl Ledger {
    /// Observes the actual physical kick and work at its current force epoch.
    ///
    /// # Errors
    /// Rejects skipped epochs, invalid physical data, nonpositive intervals or
    /// nonfinite work. The prior ledger remains unchanged after failure.
    pub(crate) fn observe(&mut self, state: &State, step: &Step) -> Result<Sample, String> {
        if self.cycle != state.cycle || step.velocity.len() != 786 || step.reaction.len() != 786 {
            return Err("incomplete physical-work force epoch".into());
        }
        let kick = 0.5 * (state.previous_dt + step.dt);
        let partial = 0.5 * state.previous_dt;
        if !kick.is_finite() || kick <= 0. {
            return Err("invalid physical-work kick".into());
        }
        let mut old_kinetic = 0.;
        let mut new_minus = 0.;
        let mut new_plus = 0.;
        let mut centered = 0.;
        let mut external = 0.;
        let mut internal = 0.;
        let mut partial_external = 0.;
        let mut partial_internal = 0.;
        let mut scale = 1.;
        for i in 0..786 {
            for d in 0..6 {
                let old_mass = if d < 3 {
                    state.mass[i]
                } else {
                    state.inertia[i]
                };
                let mass = if d < 3 { step.mass[i] } else { step.inertia[i] };
                let before = state.velocity[i][d];
                let after = step.velocity[i][d];
                old_kinetic += 0.5 * old_mass * before * before;
                new_minus += 0.5 * mass * before * before;
                new_plus += 0.5 * mass * after * after;
                let current = before + partial * step.acceleration[i][d];
                centered += 0.5 * mass * current * current;
                // Condensation already transferred loads to active masters.
                // Eliminate zero-inertia secondaries to avoid double counting.
                if mass == 0. {
                    continue;
                }
                let movement = kick * 0.5 * (before + after);
                external += step.reaction[i][d] * movement;
                internal -= step.force[i][d] * movement;
                let movement = partial * (before + 0.5 * partial * step.acceleration[i][d]);
                partial_external += step.reaction[i][d] * movement;
                partial_internal -= step.force[i][d] * movement;
                scale += (step.reaction[i][d] * kick * 0.5 * (before + after)).abs()
                    + (step.force[i][d] * kick * 0.5 * (before + after)).abs()
                    + 0.5 * mass * (after * after + before * before);
            }
        }
        let mut next = *self;
        let initial = *next.initial_kinetic.get_or_insert(old_kinetic);
        let injection = new_minus - old_kinetic;
        let local = new_plus - new_minus - external + internal;
        let external_at_epoch = next.completed_external + partial_external;
        let internal_at_epoch = next.completed_internal + partial_internal;
        let injection_at_epoch = next.completed_injection + injection;
        let cumulative =
            centered - initial - external_at_epoch + internal_at_epoch - injection_at_epoch;
        next.contact_damping += state.previous_dt * step.contact_dissipation;
        next.contact_friction += step.contact_friction_work;
        let material_and_numerical = step.shell_energy.iter().sum::<f64>()
            + step.spring_energy
            + step.shell_damping
            + step.contact_energy
            + next.contact_damping
            + next.contact_friction;
        let field = material_and_numerical - internal_at_epoch;
        let sample = Sample {
            external: external_at_epoch,
            internal_nodal: internal_at_epoch,
            material_and_numerical,
            kinetic: centered,
            injection: injection_at_epoch,
            local_kinetic_residual: local,
            cumulative_kinetic_residual: cumulative,
            field_residual: field,
        };
        if [
            external_at_epoch,
            internal_at_epoch,
            injection_at_epoch,
            local,
            cumulative,
            field,
            scale,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("nonfinite independent physical work".into());
        }
        next.peak_external = next.peak_external.max(external_at_epoch.abs());
        next.maximum_local = next.maximum_local.max(local.abs() / scale);
        next.maximum_cumulative = next.maximum_cumulative.max(cumulative.abs());
        next.maximum_field = next.maximum_field.max(field.abs());
        next.completed_external += external;
        next.completed_internal += internal;
        next.completed_injection += injection;
        next.cycle += 1;
        *self = next;
        Ok(sample)
    }
    /// Returns finite mechanical identity and field-work audit metrics.
    pub(crate) fn audit(&self) -> Audit {
        Audit {
            epochs: self.cycle,
            peak_external: self.peak_external,
            local_kinetic: self.maximum_local,
            cumulative_kinetic: self.maximum_cumulative / (1. + self.peak_external),
            field_work: self.maximum_field / (1. + self.peak_external),
        }
    }
}
