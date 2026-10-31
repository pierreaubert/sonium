//! Original LAW14 three-brick orthotropic orientation parity.
// Rust guideline compliant 2026-02-21
#[path = "support/orthotropic_axes_gate.rs"]
mod gate;
fn main() -> std::process::ExitCode {
    gate::main(14)
}
