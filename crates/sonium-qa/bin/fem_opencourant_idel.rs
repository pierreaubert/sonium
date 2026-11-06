//! Runs the complete original IDEL refinement, parity and discrete-work gate.

// Rust guideline compliant 2026-10-09
#[path = "support/idel_gate.rs"]
mod gate;
#[path = "support/idel_history.rs"]
mod history;
#[path = "support/idel_dynamics.rs"]
mod native;
#[path = "support/idel_work.rs"]
mod work;

fn main() -> std::process::ExitCode {
    gate::main()
}
