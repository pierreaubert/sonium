//! Independent work ledgers for accepted gas-subcycled structural intervals.

// Rust guideline compliant 2026-10-09
use super::super as native;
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
        self.nodal = self.nodal.advance_pressure(old, &loads, dt)?;
        Ok(Pending {
            ledger: self,
            pressure: pressure::Snapshot::capture_applied(old, loads, gauge)?,
            shell: shell::Snapshot::capture(old),
            contact: contact::Snapshot::capture(old)?,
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
        ledger.pressure = ledger
            .pressure
            .advance_subcycled(self.pressure, next, terms)?;
        ledger.shell = ledger.shell.advance(self.shell, next)?;
        ledger.contact = ledger.contact.advance(self.contact, next)?;
        ledger.gas = gas;
        Ok(ledger)
    }
}
