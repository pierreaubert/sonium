//! Fresh full-original onefile crash qualification at two independent timesteps.

// Rust guideline compliant 2026-02-21
#[path = "support/onefile_gate.rs"]
mod gate;
#[path = "support/onefile_model.rs"]
mod model;
#[path = "support/onefile_run.rs"]
mod simulation;

fn main() -> std::process::ExitCode {
    gate::main()
}
