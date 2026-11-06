//! Full original DTMIN event-refined native qualification gate.

// Rust guideline compliant 2026-10-09
#[path = "support/dtmin_gate.rs"]
mod gate;
#[path = "support/small_boule.rs"]
mod native;

fn main() -> std::process::ExitCode {
    gate::main()
}
