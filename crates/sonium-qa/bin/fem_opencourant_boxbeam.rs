//! Runs fresh complete BOXBEAM temporal, parity, and independent work checks.

// Rust guideline compliant 2026-10-09
#[path = "support/boxbeam_contact_work.rs"]
mod contact_work;
#[path = "support/boxbeam_gate.rs"]
mod gate;
#[path = "support/boxbeam_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "The gate consumes the complete trajectory and work operators."
)]
#[path = "support/boxbeam_dynamics.rs"]
mod native;
#[path = "support/boxbeam_shell_work.rs"]
mod shell_work;
#[path = "support/boxbeam_trajectory.rs"]
#[expect(
    dead_code,
    reason = "The diagnostic runner uses the unchecked entry point."
)]
mod trajectory;
#[path = "support/boxbeam_work.rs"]
mod work;
#[path = "support/boxbeam_work_audit.rs"]
mod work_audit;

fn main() -> std::process::ExitCode {
    let status = gate::main();
    if status == std::process::ExitCode::SUCCESS {
        println!("SUCCESS: original boxbeam histories, temporal parity and independent work");
    }
    status
}
