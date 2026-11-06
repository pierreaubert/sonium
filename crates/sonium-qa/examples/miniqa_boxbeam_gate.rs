//! Runs fresh complete BOXBEAM temporal, parity, and independent work checks.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/boxbeam_contact_work.rs"]
mod contact_work;
#[path = "../bin/support/boxbeam_gate.rs"]
mod gate;
#[path = "../bin/support/boxbeam_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "The gate consumes the complete trajectory and work operators."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
#[path = "../bin/support/boxbeam_shell_work.rs"]
mod shell_work;
#[path = "../bin/support/boxbeam_trajectory.rs"]
#[expect(
    dead_code,
    reason = "The diagnostic runner uses the unchecked entry point."
)]
mod trajectory;
#[path = "../bin/support/boxbeam_work.rs"]
mod work;
#[path = "../bin/support/boxbeam_work_audit.rs"]
mod work_audit;

fn main() -> std::process::ExitCode {
    gate::main()
}
