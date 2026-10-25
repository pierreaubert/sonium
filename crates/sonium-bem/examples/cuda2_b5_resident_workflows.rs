//! Alias used to freeze resident-source evidence independently of an active CPU study binary.

// Rust guideline compliant 2026-02-21
#[path = "cuda2_b5_workflows.rs"]
mod workflows;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    workflows::main()
}
