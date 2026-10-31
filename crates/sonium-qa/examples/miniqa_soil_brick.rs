//! Diagnostic trajectory for the original LAW21 brick; not a passing parity gate.

// Rust guideline compliant 2026-02-21

#[path = "../bin/support/soil_brick.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .map(|x| x.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(1e-5);
    let file = args
        .next()
        .unwrap_or_else(|| "crates/sonium-qa/goldens/miniqa/LOIS/LOI21.json".into());
    let g: Golden =
        serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let run = native::solve(dt)?;
    let mut budgets = std::collections::BTreeMap::new();
    let mut final_values = std::collections::BTreeMap::new();
    for (name, reference) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        let mut error = 0.0;
        let mut scale = 0.0;
        for (i, &t) in g.time.iter().enumerate() {
            let h = g.channels["TIME STEP"].values[i];
            let actual = native::at(&run, t, name, h)?;
            let weight = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            error += weight * (actual - reference.values[i]).powi(2);
            scale += weight * reference.values[i].powi(2);
            if i + 1 == g.time.len() {
                final_values.insert(name, [actual, reference.values[i]]);
            }
        }
        budgets.insert(
            name,
            error.sqrt() / (1e-8 * g.time.last().unwrap().sqrt() + 0.01 * scale.sqrt()),
        );
    }
    let last = run.last().unwrap();
    let balance = run
        .iter()
        .map(|s| s.balance().abs() / last.work)
        .fold(0.0_f64, f64::max);
    println!(
        "{}",
        serde_json::json!({"verified":false,"native_dt":dt,"balance":balance,
        "last":last,"history_budget_fractions":budgets,"final_values":final_values})
    );
    Ok(())
}
