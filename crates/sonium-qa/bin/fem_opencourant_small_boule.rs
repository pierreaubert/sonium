//! Full original constant-gap ball-impact native qualification gate.

// Rust guideline compliant 2026-02-21
#[path = "support/small_boule_gate.rs"]
mod gate;
#[path = "support/small_boule.rs"]
mod native;

fn main() -> std::process::ExitCode {
    gate::main(native::Case::Original)
}
