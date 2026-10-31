//! Full original SMOKE_TEST spatial diagnostic; QBAT parity remains unverified.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/twisted_beams.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let dt = args.get(1).map(|x| x.parse()).transpose()?.unwrap_or(1e-7);
    let output = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("/tmp/miniqa-twisted-beams.json");
    let model = native::Model::original()?;
    let samples = model.solve(dt, 1e-5)?;
    // All native dynamics finish before external response data are read.
    let path = args.get(3).map(String::as_str).unwrap_or(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa/SMOKE_TEST.json"
    ));
    let reference: Golden = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    if reference.case != "SMOKE_TEST"
        || reference.time.len() < 2
        || reference.time[0] != 0.
        || !reference.time.windows(2).all(|s| s[1] > s[0])
        || !reference
            .time
            .iter()
            .all(|t| t.is_finite() && (0. ..=native::END).contains(t))
    {
        return Err("invalid original reference grid".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    let mut histories = std::collections::BTreeMap::new();
    for (name, channel) in &reference.channels {
        if name == "TIME STEP" {
            continue;
        }
        if channel.values.len() != reference.time.len()
            || !channel.values.iter().all(|x| x.is_finite())
        {
            return Err("invalid external history".into());
        }
        let values = samples
            .iter()
            .map(|s| {
                s.channel(name)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("unmapped/nonfinite history {name}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut error = 0.;
        let mut norm = 0.;
        let mut previous = None;
        for (i, &t) in reference.time.iter().enumerate() {
            let hi = samples
                .partition_point(|s| s.time < t)
                .min(samples.len() - 1);
            let lo = hi.saturating_sub(1);
            let fraction = if lo == hi {
                0.
            } else {
                (t - samples[lo].time) / (samples[hi].time - samples[lo].time)
            };
            let value = values[lo] * (1. - fraction) + values[hi] * fraction;
            let e = (value - channel.values[i]).powi(2);
            let r = channel.values[i].powi(2);
            if let Some((old_t, old_e, old_r)) = previous {
                error += 0.5 * (t - old_t) * (e + old_e);
                norm += 0.5 * (t - old_t) * (r + old_r);
            }
            previous = Some((t, e, r));
        }
        let duration = reference.time.last().ok_or("empty history")? - reference.time[0];
        budgets.insert(
            name,
            (error / duration).sqrt() / (0.01 * (norm / duration).sqrt() + 1e-8),
        );
        histories.insert(name, values);
    }
    let work = samples
        .iter()
        .map(|s| s.external_work.abs())
        .fold(0., f64::max)
        .max(1e-30);
    let balance = samples
        .iter()
        .map(|s| s.work_residual.abs() / work)
        .fold(0., f64::max);
    let result = serde_json::json!({"case":"SMOKE_TEST","verified":false,
        "native_formulation":"full curved corotational MITC4 with constant midsurface shear; vendor QBAT12 equivalence is not established",
        "nodes":model.ids.len(),"dofs":model.mass.len(),"elements_per_part":model.element_counts,
        "dt":dt,"end_time":native::END,"history_budgets":budgets,"native_histories":histories,
        "relative_work_balance":balance,"samples":samples});
    std::fs::write(output, serde_json::to_vec(&result)?)?;
    Ok(())
}
