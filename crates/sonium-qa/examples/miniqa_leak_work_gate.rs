//! Audits completed LEAK work components without claiming native case qualification.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_work_gate.rs"]
mod audit;
use serde::Deserialize;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("expected LAW STRUCTURAL_DT GAS_DT COMPLETED_SUMMARY_PATH".into());
    }
    let cap = args[1].parse::<f64>().map_err(|e| e.to_string())?;
    let gas = args[2].parse::<f64>().map_err(|e| e.to_string())?;
    let bytes = std::fs::read(&args[3]).map_err(|e| e.to_string())?;
    let summary = serde_json::Value::deserialize(&mut serde_json::Deserializer::from_slice(&bytes))
        .map_err(|e| e.to_string())?;
    let result = audit::validate(&summary, &args[0], 40., cap, gas)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    Ok(())
}
