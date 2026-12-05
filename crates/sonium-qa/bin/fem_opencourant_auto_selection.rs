//! Runs complete original auto-selection histories, refinement, and independent work gates.

// Rust guideline compliant 2026-10-09
#[path = "support/auto_selection_gate.rs"]
mod gate;
#[path = "support/auto_selection_dynamics.rs"]
mod native;

fn main() -> std::process::ExitCode {
    let status = gate::main();
    if status == std::process::ExitCode::SUCCESS {
        println!(
            "SUCCESS: original auto-selection histories, temporal parity and independent work"
        );
    }
    status
}
