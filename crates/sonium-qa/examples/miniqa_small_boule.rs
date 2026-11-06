//! Small-boule TYPE7 ball-impact diagnostic.
//!
//! Usage: `miniqa_small_boule [dt] [output_interval] [--histories]`
//! prints one JSON object with mapped native histories for comparison
//! against the retained refined references, or sample JSONL by default.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/small_boule.rs"]
mod native;

use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dt: f64 = args
        .first()
        .map(|a| {
            a.parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())
        })
        .transpose()?
        .unwrap_or(5e-6);
    let interval: f64 = args
        .get(1)
        .map(|a| {
            a.parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())
        })
        .transpose()?
        .unwrap_or(0.001);
    let model = native::Model::original()?;
    let samples = native::solve(dt, interval)?;
    if args.iter().any(|a| a == "--histories") {
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../goldens/miniqa/INTERF/INT_7/small_boule.json"
        ))
        .map_err(|e| e.to_string())?;
        let names: Vec<String> = golden["channels"]
            .as_object()
            .ok_or("golden channels missing")?
            .keys()
            .filter(|n| n.as_str() != "TIME STEP")
            .cloned()
            .collect();
        let mut channels = BTreeMap::new();
        for name in &names {
            let values: Vec<f64> = samples
                .iter()
                .map(|s| {
                    s.channel(name, &model)
                        .ok_or_else(|| format!("unmapped channel {name}"))
                })
                .collect::<Result<_, _>>()?;
            channels.insert(name.clone(), values);
        }
        println!(
            "{}",
            serde_json::json!({
                "verified": false,
                "dt": dt,
                "time": samples.iter().map(|s| s.time).collect::<Vec<_>>(),
                "channels": channels,
            })
        );
        return Ok(());
    }
    for sample in &samples {
        println!(
            "{}",
            serde_json::to_string(sample).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}
