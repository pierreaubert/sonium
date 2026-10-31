//! Exploratory CT3A trajectory comparison; the registered binary owns verification.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/c0_strip.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .unwrap_or_else(|| "0.1".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let output = args.next();
    let path = args
        .next()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("goldens/miniqa/COQUES3N/ct3a.json")
        });
    let run = native::solve(dt)?;
    let g: Golden =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if g.case != "COQUES3N/ct3a" || g.time.is_empty() {
        return Err("expected nonempty CT3A reference".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    for (name, channel) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        if channel.values.len() != g.time.len() {
            return Err(format!("history length mismatch: {name}"));
        }
        let mut err = 0.0;
        let mut norm = 0.0;
        for (i, &t) in g.time.iter().enumerate() {
            let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
            let k = j.saturating_sub(1);
            let w = if j == k {
                0.0
            } else {
                (t - run[k].time) / (run[j].time - run[k].time)
            };
            let pred =
                (1.0 - w) * native::value(&run[k], name)? + w * native::value(&run[j], name)?;
            let reference = channel.values[i];
            let weight = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            err += weight * (pred - reference).powi(2);
            norm += weight * reference.powi(2);
        }
        budgets.insert(
            name,
            err.sqrt() / (0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt()),
        );
    }
    let initial = run[0].kinetic + run[0].rotation;
    let balance = run
        .iter()
        .map(|s| (s.internal + s.kinetic + s.rotation - initial).abs() / initial)
        .fold(0.0, f64::max);
    if let Some(path) = output {
        std::fs::write(path, serde_json::to_vec(&run).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"native_step":dt,"end_time":run.last().unwrap().time,
        "compared_histories":budgets.len(),"unmapped_physical_histories":g.channels.len()-1-budgets.len(),
        "history_budgets":budgets,"relative_work_balance":balance,
        "initial_kinetic_energy":initial,"final_max_plastic_strain":run.last().unwrap().max_plastic_strain,
        "pending":"timestep convergence and full numerical parity"})
    );
    Ok(())
}
