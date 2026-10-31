//! Diagnostic LAW66 comparison; use the registered gate for parity verification.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/law66_shells.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .map(|s| s.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(1e-5);
    let path = args
        .next()
        .unwrap_or_else(|| "crates/sonium-qa/goldens/miniqa/LOIS/LOI66/test_shell.json".into());
    let g: Golden =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let r = native::solve(dt)?;
    let mut budgets = std::collections::BTreeMap::new();
    let mut finals = std::collections::BTreeMap::new();
    for (name, c) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        let mut error = 0.0;
        let mut norm = 0.0;
        for (i, &t) in g.time.iter().enumerate() {
            let h = g.channels["TIME STEP"].values[i];
            let v = native::at(&r, t, name, h)?;
            let w = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            error += w * (v - c.values[i]).powi(2);
            norm += w * c.values[i].powi(2);
            if i + 1 == g.time.len() {
                finals.insert(name, [v, c.values[i]]);
            }
        }
        budgets.insert(
            name,
            error.sqrt() / (1e-8 * g.time.last().unwrap().sqrt() + 0.01 * norm.sqrt()),
        );
    }
    let last = r.last().unwrap();
    let balance = r
        .iter()
        .map(|s| s.balance().abs() / last.bodies.iter().map(|b| b.work).sum::<f64>())
        .fold(0.0_f64, f64::max);
    println!(
        "{}",
        serde_json::json!({"verified":false,"balance":balance,"last":last,"history_budget_fractions":budgets,"final_values":finals})
    );
    Ok(())
}
