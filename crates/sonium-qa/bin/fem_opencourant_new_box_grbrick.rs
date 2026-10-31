//! Full original NEW_BOX grbrick native parity gate.

// Rust guideline compliant 2026-02-21
#[path = "support/new_box_gate.rs"]
mod gate;
#[path = "support/new_box.rs"]
mod native;
fn main() -> std::process::ExitCode {
    gate::main(native::Case::Brick)
}
