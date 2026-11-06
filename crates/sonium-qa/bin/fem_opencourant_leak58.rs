//! Runs complete LAW58 native history, refinement, and independent coupled-work checks.
#![expect(
    clippy::duplicate_mod,
    reason = "Original shell kernels share stateless helpers."
)]

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The diagnostic CLI and its startup check are separate entry points."
)]
#[path = "support/leak_multirate_driver.rs"]
mod driver;
#[path = "support/leak_case_gate.rs"]
mod gate;
#[path = "support/leak_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "The complete coupled model also exposes local diagnostics."
)]
#[path = "support/leak58_gas_mechanics.rs"]
mod native;
#[path = "support/leak_work_gate.rs"]
mod work_audit;

fn main() -> std::process::ExitCode {
    let status = gate::main("law58");
    if status == std::process::ExitCode::SUCCESS {
        println!("SUCCESS: original LAW58 LEAK histories, temporal parity and independent work");
    }
    status
}
