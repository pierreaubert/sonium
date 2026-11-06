//! Runs fresh complete auto-selection history, refinement, and independent work gates.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/auto_selection_gate.rs"]
mod gate;
use dynamics as native;

fn main() -> std::process::ExitCode {
    gate::main()
}
