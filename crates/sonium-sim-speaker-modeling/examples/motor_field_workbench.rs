//! Export one canonical product with two field studies sharing one physical motor.

// Rust guideline compliant 2026-10-09
#[path = "support/motor_field.rs"]
mod source;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    serde_json::to_writer_pretty(std::io::stdout().lock(), &source::document()?)?;
    println!();
    Ok(())
}
