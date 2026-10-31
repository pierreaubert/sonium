//! Inspect the complete original TYPE22 model; this does not establish parity.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type22_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/type22_fluid.rs"]
mod native;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let samples = dynamics::solve(&model, dt.parse()?, 0.25)?;
        let original: sonium_qa::rad::oc_golden::Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM.json"
        ))?;
        let last = samples.last().ok_or("empty native history")?;
        for name in original
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
        {
            if last.channel(name).is_none_or(|v| !v.is_finite()) {
                return Err(format!("unmapped or nonfinite native channel {name}").into());
            }
        }
        println!("{}", serde_json::to_string(&samples)?);
        return Ok(());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model": model,
            "initial_cut_cells": model.cut_cells(0.)?,
            "final_cut_cells": model.cut_cells(model.end)?,
            "native_parity_verified": false,
        }))?
    );
    Ok(())
}
