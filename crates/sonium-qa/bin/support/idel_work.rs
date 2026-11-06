//! Independent nodal-force work and raw physical-energy diagnostics for IDEL.
//!
//! Uses physical nodal forces, staggered motion and rigid principal inertia.
//! Residuals are retained rather than absorbed into reporting corrections.

// Rust guideline compliant 2026-10-09
use super::native::{State, Step};
#[path = "idel_contact_work.rs"]
mod contact;
#[path = "idel_kinetic_work.rs"]
mod kinetic;
#[path = "idel_shell_work.rs"]
mod shell;
use serde::Serialize;
use std::collections::BTreeMap;
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    cycle: usize,
    initial_energy: Option<f64>,
    shell_force: BTreeMap<usize, [f64; 6]>,
    contact_force: BTreeMap<usize, [f64; 6]>,
    shell_work: f64,
    contact_work: f64,
    normal_damping: f64,
    previous_contact: contact::Rates,
    initial_contact_potential: Option<f64>,
    contact_integrals: ContactIntegrals,
    previous_position: BTreeMap<usize, [f64; 3]>,
    shell_terms: shell::Report,
    kinetic: kinetic::Ledger,
}
#[derive(Debug, Default, Clone, Copy)]
struct ContactIntegrals {
    potential_rate: f64,
    normal: f64,
    friction: f64,
    geometric: f64,
    interpolation: f64,
    nodal_power: f64,
    arithmetic: f64,
}
impl ContactIntegrals {
    fn advance(self, old: contact::Rates, new: contact::Rates, dt: f64) -> Self {
        let trap = |a, b| 0.5 * dt * (a + b);
        Self {
            potential_rate: self.potential_rate + trap(old.potential_rate, new.potential_rate),
            normal: self.normal + trap(old.normal_damping, new.normal_damping),
            friction: self.friction + trap(old.friction, new.friction),
            geometric: self.geometric + trap(old.geometric, new.geometric),
            interpolation: self.interpolation + trap(old.interpolation, new.interpolation),
            nodal_power: self.nodal_power + trap(old.nodal_power, new.nodal_power),
            arithmetic: self.arithmetic + trap(old.arithmetic_power, new.arithmetic_power),
        }
    }
}
#[derive(Debug, Serialize)]
pub(crate) struct ContactTerms {
    pub(crate) geometric_work: f64,
    pub(crate) interpolation_work: f64,
    pub(crate) arithmetic_work: f64,
    pub(crate) potential_quadrature: f64,
    pub(crate) force_time: f64,
    pub(crate) normal_time: f64,
    pub(crate) friction_time: f64,
    pub(crate) source_potential_difference: f64,
    /// Closure of independently derived pair powers and time quadratures.
    pub(crate) component_identity_error: f64,
}
#[derive(Debug, Serialize)]
pub(crate) struct Sample {
    pub(crate) initial_energy: f64,
    pub(crate) kinetic_energy: f64,
    pub(crate) internal_energy: f64,
    pub(crate) reported_hourglass_energy: f64,
    pub(crate) contact_potential: f64,
    pub(crate) normal_damping: f64,
    pub(crate) friction_work: f64,
    pub(crate) shell_nodal_work: f64,
    pub(crate) contact_nodal_work_removed: f64,
    pub(crate) shell_balance: f64,
    pub(crate) contact_balance: f64,
    pub(crate) nodal_balance: f64,
    pub(crate) raw_total_balance: f64,
    pub(crate) relative_raw_total_balance: f64,
    pub(crate) independent_contact: contact::Rates,
    pub(crate) contact_terms: ContactTerms,
    pub(crate) shell_terms: shell::Report,
    pub(crate) accounted_total_balance: f64,
    pub(crate) relative_accounted_total_balance: f64,
    pub(crate) shell_force_work_identity: f64,
    pub(crate) component_accounting_identity: f64,
    pub(crate) kinetic_terms: kinetic::Sample,
    pub(crate) fully_accounted_total_balance: f64,
    pub(crate) relative_fully_accounted_total_balance: f64,
}
impl Ledger {
    /// Observes completed physical drift work without inventing residual corrections.
    ///
    /// The material and hourglass report is compared independently with global
    /// nodal-force work. Normal damping uses actual pair coefficients; friction
    /// work comes from its independently evolved source-reporting ledger.
    ///
    /// # Errors
    /// Rejects inconsistent epochs, nonfinite work or incomplete force coverage.
    pub(crate) fn observe(
        &mut self,
        state: &State,
        step: &Step,
        friction: f64,
    ) -> Result<Sample, String> {
        if state.cycle != self.cycle || !friction.is_finite() || friction < 0. {
            return Err("invalid IDEL independent work epoch".into());
        }
        let initial = self.initial_energy.unwrap_or(
            step.kinetic_energy
                + step.shells.internal_energy
                + step.shells.hourglass_energy
                + step.contact.elastic_energy,
        );
        let mut shell_increment = 0.;
        let mut contact_increment = 0.;
        if state.cycle > 0 {
            if self.shell_force.keys().ne(state.position.keys())
                || self.contact_force.keys().ne(state.position.keys())
            {
                return Err("incomplete IDEL prior work forces".into());
            }
            for &id in state.position.keys() {
                for i in 0..6 {
                    let delta = state.previous_dt * state.velocity[&id][i];
                    shell_increment +=
                        0.5 * (self.shell_force[&id][i] + step.shells.force[&id][i]) * delta;
                    contact_increment -=
                        0.5 * (self.contact_force[&id][i] + step.contact.force[&id][i]) * delta;
                }
            }
        }
        let shell_work = self.shell_work + shell_increment;
        let contact_work = self.contact_work + contact_increment;
        let normal_damping =
            self.normal_damping + state.previous_dt * step.contact.normal_dissipation;
        let internal = step.shells.internal_energy;
        let hourglass = step.shells.hourglass_energy;
        let potential = step.contact.elastic_energy;
        let shell_balance = internal + hourglass - shell_work;
        let contact_balance = potential + normal_damping + friction - contact_work;
        let nodal_balance = step.kinetic_energy + shell_work + contact_work - initial;
        let raw =
            step.kinetic_energy + internal + hourglass + potential + normal_damping + friction
                - initial;
        let rates = contact::at_epoch(state, &step.contact)?;
        let integral =
            self.contact_integrals
                .advance(self.previous_contact, rates, state.previous_dt);
        let initial_potential = self.initial_contact_potential.unwrap_or(rates.potential);
        let potential_quadrature = rates.potential - initial_potential - integral.potential_rate;
        let force_time = contact_work + integral.nodal_power;
        let normal_time = normal_damping - integral.normal;
        let friction_time = friction - integral.friction;
        let component_identity_error =
            contact_balance - rates.source_potential_difference - initial_potential + force_time
                - normal_time
                - friction_time
                - integral.geometric
                - integral.interpolation
                - integral.arithmetic
                - potential_quadrature;
        let contact_terms = ContactTerms {
            geometric_work: integral.geometric,
            interpolation_work: integral.interpolation,
            arithmetic_work: integral.arithmetic,
            potential_quadrature,
            force_time,
            normal_time,
            friction_time,
            source_potential_difference: rates.source_potential_difference,
            component_identity_error,
        };
        let mut shell_terms = self.shell_terms;
        if state.cycle > 0 {
            shell_terms.add(shell::at_epoch(state, step, &self.previous_position)?);
        }
        let shell_defects = shell_terms.material_frame
            + shell_terms.material_finite
            + shell_terms.hourglass_kinematic
            + shell_terms.hourglass_time;
        let contact_defects = initial_potential + rates.source_potential_difference - force_time
            + normal_time
            + friction_time
            + integral.geometric
            + integral.interpolation
            + integral.arithmetic
            + potential_quadrature;
        let accounted = raw - shell_defects - contact_defects;
        let shell_force_work_identity =
            shell_work - shell_terms.material_restoring - shell_terms.hourglass_restoring;
        let component_accounting_identity = accounted - nodal_balance;
        let (next_kinetic, kinetic_terms) = self.kinetic.observe(state, step)?;
        let fully_accounted = accounted - kinetic_terms.total.defects();
        if [
            shell_work,
            contact_work,
            normal_damping,
            shell_balance,
            contact_balance,
            nodal_balance,
            raw,
            component_identity_error,
            potential_quadrature,
            force_time,
            normal_time,
            friction_time,
            accounted,
            shell_force_work_identity,
            component_accounting_identity,
            fully_accounted,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("overflowing IDEL physical work".into());
        }
        self.initial_energy = Some(initial);
        self.shell_work = shell_work;
        self.contact_work = contact_work;
        self.normal_damping = normal_damping;
        self.previous_contact = rates;
        self.initial_contact_potential = Some(initial_potential);
        self.contact_integrals = integral;
        self.previous_position = state.position.clone();
        self.shell_terms = shell_terms;
        self.kinetic = next_kinetic;
        self.shell_force = step.shells.force.clone();
        self.contact_force = step.contact.force.clone();
        self.cycle += 1;
        Ok(Sample {
            initial_energy: initial,
            kinetic_energy: step.kinetic_energy,
            internal_energy: internal,
            reported_hourglass_energy: hourglass,
            contact_potential: potential,
            normal_damping,
            friction_work: friction,
            shell_nodal_work: shell_work,
            contact_nodal_work_removed: contact_work,
            shell_balance,
            contact_balance,
            nodal_balance,
            raw_total_balance: raw,
            relative_raw_total_balance: raw.abs() / initial.abs().max(1.),
            independent_contact: rates,
            contact_terms,
            shell_terms,
            accounted_total_balance: accounted,
            relative_accounted_total_balance: accounted.abs() / initial.abs().max(1.),
            shell_force_work_identity,
            component_accounting_identity,
            kinetic_terms,
            fully_accounted_total_balance: fully_accounted,
            relative_fully_accounted_total_balance: fully_accounted.abs() / initial.abs().max(1.),
        })
    }
}
