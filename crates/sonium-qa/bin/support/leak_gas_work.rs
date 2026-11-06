//! Compatibility adapters for independent coupled gas caloric accounting.

// Rust guideline compliant 2026-10-09
use super::native::{Coupled, thermo};
pub(crate) use thermo::work::{Ledger, Snapshot};

impl Snapshot {
    pub(crate) fn capture(state: &Coupled) -> Self {
        Self::capture_gas(&state.gas)
    }
}
impl Ledger {
    /// Measures gas work without changing coupled evolution.
    ///
    /// # Errors
    /// Rejects invalid species, caloric closure, or nonfinite accounting.
    pub(crate) fn advance(
        self,
        old: Snapshot,
        next: &Coupled,
        losses: [f64; 6],
        dt: f64,
    ) -> Result<Self, String> {
        self.advance_gas(old, &next.gas, losses, dt)
    }
}
