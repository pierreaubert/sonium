//! Independent work ledgers for accepted gas-subcycled structural intervals.

// Rust guideline compliant 2026-10-09
use super::super as native;
use super::profile::{self, stage};
#[path = "leak_contact_work.rs"]
mod contact;
#[path = "leak58_nodal_work.rs"]
mod nodal;
#[path = "leak_pressure_work.rs"]
pub(crate) mod pressure;
#[path = "leak_shell_work.rs"]
mod shell;

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) gas: native::thermo::work::Ledger,
    pub(crate) nodal: nodal::Ledger,
    pub(crate) pressure: pressure::Ledger,
    pub(crate) shell: shell::Ledger,
    pub(crate) contact: contact::Ledger,
}

#[derive(Debug)]
pub(crate) struct Pending {
    ledger: Ledger,
    pressure: pressure::Snapshot,
    shell: shell::Snapshot,
    contact: contact::Snapshot,
}

impl Ledger {
    /// Captures actual operators before their matching structural drift.
    ///
    /// # Errors
    /// Rejects invalid physical contacts, pressure loads, or nodal projections.
    pub(crate) fn prepare(
        mut self,
        old: &native::Coupled,
        loads: native::surface::Response,
        gauge: f64,
        dt: f64,
    ) -> Result<Pending, String> {
        self.nodal = {
            let _span = profile::span(stage::WORK_NODAL);
            self.nodal.advance_pressure(old, &loads, dt)?
        };
        let pressure = {
            let _span = profile::span(stage::WORK_PRESSURE_SNAP);
            pressure::Snapshot::capture_applied(old, loads, gauge)?
        };
        let shell = {
            let _span = profile::span(stage::WORK_SHELL_SNAP);
            shell::Snapshot::capture(old)
        };
        let contact = {
            let _span = profile::span(stage::WORK_CONTACT_SNAP);
            contact::Snapshot::capture(old)?
        };
        Ok(Pending {
            ledger: self,
            pressure,
            shell,
            contact,
        })
    }
}

impl Pending {
    /// Commits only independently closing work measurements from the completed drift.
    ///
    /// # Errors
    /// Rejects missing shell audit data, invalid contact work, or nonclosing pressure coupling.
    pub(crate) fn finish(
        self,
        next: &native::Coupled,
        gas: native::thermo::work::Ledger,
        terms: pressure::Subcycle,
    ) -> Result<Ledger, String> {
        let mut ledger = self.ledger;
        ledger.pressure = {
            let _span = profile::span(stage::WORK_PRESSURE_ADV);
            ledger
                .pressure
                .advance_subcycled(self.pressure, next, terms)?
        };
        ledger.shell = {
            let _span = profile::span(stage::WORK_SHELL_ADV);
            ledger.shell.advance(self.shell, next)?
        };
        ledger.contact = {
            let _span = profile::span(stage::WORK_CONTACT_ADV);
            ledger.contact.advance(self.contact, next)?
        };
        ledger.gas = gas;
        Ok(ledger)
    }
}
