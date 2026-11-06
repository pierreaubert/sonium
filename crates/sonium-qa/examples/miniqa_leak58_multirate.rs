//! Experimental original-physics gas subcycling diagnostic.

#![expect(
    clippy::duplicate_mod,
    reason = "Original shell kernels share stateless helpers."
)]

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_multirate_driver.rs"]
mod driver;
#[path = "../bin/support/leak_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "Shared original kernels expose additional diagnostics."
)]
#[path = "../bin/support/leak58_gas_mechanics.rs"]
mod native;

fn main() -> Result<(), String> {
    driver::run("run2_LAW58_quads")
}

#[test]
fn subcycling_preserves_state_on_failure_and_evolves_all_nodes() {
    driver::check("run2_LAW58_quads");
}
