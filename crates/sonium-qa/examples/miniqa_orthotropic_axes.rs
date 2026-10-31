//! Diagnostic native orientation solve; full external parity is not yet established.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/orthotropic_axes.rs"]
mod native;
fn main() -> Result<(), String> {
    let dt = std::env::args()
        .nth(1)
        .map(|s| s.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.001);
    let samples = native::solve(dt)?;
    for sample in samples {
        println!(
            "{}",
            serde_json::to_string(&sample).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}
