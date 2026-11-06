//! Independently checks every original BOXBEAM drift work observation.
//!
//! Signed operator defects remain explicit. Accounted closure does not assert
//! physical conservation of the uncorrected energy balance.

// Rust guideline compliant 2026-10-09
use super::work::Sample;

// Match the established full-model work audit, including its absolute floor.
const WORK_LIMIT: f64 = 1e-6;
const ABSOLUTE: f64 = 1e-8;

#[derive(Debug, Clone, Copy)]
struct Origin {
    internal: f64,
    contact: f64,
    cross: f64,
    staggering: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{native, work};

    fn actual_samples() -> Vec<Sample> {
        let mut state = native::State::original().unwrap();
        let mut ledger = work::Ledger::default();
        let mut samples = Vec::new();
        for _ in 0..3 {
            let step = state
                .evaluate(native::Controls {
                    maximum_dt: 0.0015,
                    target: 0.0015,
                    factor: 0.67,
                    tolerance: 1e-11,
                })
                .unwrap();
            let (next, sample) = ledger.observe(&state, &step).unwrap();
            ledger = next;
            samples.push(sample);
            state.commit(step);
        }
        samples
    }

    #[test]
    fn actual_operator_work_closes_and_requires_every_epoch_and_endpoint() {
        let samples = actual_samples();
        let mut audit = Audit::default();
        for sample in &samples {
            audit.observe(sample).unwrap();
        }
        audit.finish(samples[2].cycle, samples[2].time).unwrap();
        assert!(
            audit
                .finish(samples[2].cycle + 1, samples[2].time + 0.0015)
                .is_err()
        );
        let mut missing = Audit::default();
        missing.observe(&samples[0]).unwrap();
        assert!(missing.observe(&samples[2]).is_err());
    }

    #[test]
    fn changed_operator_term_and_nonfinite_work_cannot_pass() {
        for nonfinite in [false, true] {
            let mut samples = actual_samples();
            if nonfinite {
                samples[1].work.constraint = f64::NAN;
            } else {
                samples[1].shell_work.material_frame += 1.;
            }
            let mut audit = Audit::default();
            audit.observe(&samples[0]).unwrap();
            assert!(audit.observe(&samples[1]).is_err());
        }
    }
}

/// Every-epoch work identity and complete drift coverage.
#[derive(Debug, Default)]
pub(crate) struct Audit {
    origin: Option<Origin>,
    pub(crate) observations: usize,
    pub(crate) last_cycle: usize,
    pub(crate) last_time: f64,
    pub(crate) worst_relative_accounted: f64,
    pub(crate) raw_cross_peak: f64,
    pub(crate) raw_centered_peak: f64,
    pub(crate) maximum_executed_dt: f64,
    pub(crate) active_cap_steps: usize,
}

fn close(actual: f64, expected: f64, scale: f64, label: &str) -> Result<(), String> {
    if (actual - expected).abs() > ABSOLUTE + 128. * f64::EPSILON * scale.max(1.) {
        return Err(format!(
            "inconsistent independent BOXBEAM work identity: {label}"
        ));
    }
    Ok(())
}

impl Audit {
    /// Checks signed operator work without defining a term from the global residual.
    ///
    /// # Errors
    /// Rejects nonfinite observations, missing epochs, or failed work identities.
    pub(crate) fn observe(&mut self, s: &Sample) -> Result<(), String> {
        let h = &s.shell_work;
        let c = &s.contact_work;
        let w = &s.work;
        let shell = [
            h.material_frame,
            h.material_finite,
            h.material_drift,
            h.hourglass_frame,
            h.hourglass_time,
            h.hourglass_drift,
        ];
        let contact = [
            c.potential_quadrature,
            c.force_time,
            c.geometric,
            c.interpolation,
            c.arithmetic,
        ];
        let cumulative = [
            h.physical_hourglass,
            h.viscous_hourglass,
            h.hourglass_endpoint,
            c.damping,
            w.shell,
            w.contact,
            w.constraint,
            w.added_inertia,
            w.free_residual,
            w.timestep,
        ];
        let state = [
            s.time,
            s.cross_kinetic,
            s.centered_kinetic,
            s.staggering_energy,
            s.raw_kinetic_balance,
            s.accounted_kinetic_balance,
            s.staggering_identity_error,
            s.contact_potential,
            s.raw_contact_balance,
            s.accounted_contact_balance,
            s.contact_force_error,
            s.internal_energy,
            s.reported_hourglass,
            s.raw_total_balance,
            s.centered_total_balance,
            s.accounted_total_balance,
            s.reported_hourglass_identity_error,
        ];
        if shell
            .iter()
            .chain(&contact)
            .chain(&cumulative)
            .chain(&state)
            .any(|value| !value.is_finite())
            || s.staggering_energy < 0.
        {
            return Err("finite original BOXBEAM work observations required".into());
        }
        if self.observations == 0 {
            if s.time != 0.
                || s.cycle != 0
                || shell
                    .iter()
                    .chain(&contact)
                    .chain(&cumulative)
                    .any(|v| *v != 0.)
            {
                return Err(
                    "original BOXBEAM work must start at epoch zero with zero ledgers".into(),
                );
            }
            self.origin = Some(Origin {
                internal: s.internal_energy,
                contact: s.contact_potential,
                cross: s.cross_kinetic,
                staggering: s.staggering_energy,
            });
        } else if s.cycle != self.last_cycle + 1 || s.time <= self.last_time {
            return Err("every completed BOXBEAM drift must have a work observation".into());
        }
        let origin = self.origin.ok_or("missing original BOXBEAM work state")?;
        let raw = s.internal_energy - origin.internal + h.physical_hourglass + s.contact_potential
            - origin.contact
            + c.damping
            + s.cross_kinetic
            - origin.cross
            - w.constraint;
        let defects = shell.iter().sum::<f64>() + contact.iter().sum::<f64>();
        let accounted = raw + w.added_inertia - w.free_residual - w.timestep - defects;
        let scale = [
            s.internal_energy,
            h.physical_hourglass,
            s.contact_potential,
            c.damping,
            s.cross_kinetic,
            w.constraint,
            w.added_inertia,
            w.timestep,
        ]
        .iter()
        .map(|v| v.abs())
        .sum::<f64>();
        let identity_scale = scale + shell.iter().chain(&contact).map(|v| v.abs()).sum::<f64>();
        if [raw, defects, accounted, scale, identity_scale]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("finite independently recomputed BOXBEAM work required".into());
        }
        close(
            s.raw_total_balance,
            raw,
            identity_scale,
            "raw cross balance",
        )?;
        close(
            s.accounted_total_balance,
            accounted,
            identity_scale,
            "accounted balance",
        )?;
        close(
            s.centered_total_balance,
            raw + s.staggering_energy - origin.staggering,
            identity_scale,
            "centered balance",
        )?;
        close(
            s.centered_kinetic - s.cross_kinetic,
            s.staggering_energy,
            identity_scale,
            "kinetic staggering",
        )?;
        let hourglass = s.reported_hourglass - h.physical_hourglass - h.hourglass_endpoint;
        close(
            s.reported_hourglass_identity_error,
            hourglass,
            identity_scale,
            "reported hourglass endpoint",
        )?;
        let hourglass_scale =
            s.reported_hourglass.abs() + h.physical_hourglass.abs() + h.hourglass_endpoint.abs();
        if hourglass.abs() > ABSOLUTE + WORK_LIMIT * hourglass_scale.max(1.)
            || accounted.abs() > ABSOLUTE + WORK_LIMIT * scale.max(1.)
        {
            return Err("independent complete BOXBEAM accounted-work balance failed".into());
        }
        self.observations += 1;
        self.last_cycle = s.cycle;
        self.last_time = s.time;
        self.worst_relative_accounted = self
            .worst_relative_accounted
            .max(accounted.abs() / scale.max(1.));
        self.raw_cross_peak = self.raw_cross_peak.max(raw.abs());
        self.raw_centered_peak = self.raw_centered_peak.max(s.centered_total_balance.abs());
        Ok(())
    }

    /// Requires the original endpoint and all completed drift work observations.
    ///
    /// # Errors
    /// Rejects incomplete work coverage or a failed every-epoch work maximum.
    pub(crate) fn finish(&self, cycles: usize, end: f64) -> Result<(), String> {
        if self.origin.is_none()
            || cycles.checked_add(1) != Some(self.observations)
            || self.last_cycle != cycles
            || !end.is_finite()
            || end <= 0.
            || [
                self.last_time,
                self.worst_relative_accounted,
                self.raw_cross_peak,
                self.raw_centered_peak,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
            || (self.last_time - end).abs() > 1e-9
            || self.observations < 2
            || self.worst_relative_accounted > WORK_LIMIT
        {
            return Err("complete original BOXBEAM endpoint work certificate required".into());
        }
        Ok(())
    }
}
