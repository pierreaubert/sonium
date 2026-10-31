//! Full-spatial DMAFNLIN diagnostic; no parity claim is made by this example.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/dmafnlin.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .unwrap_or_else(|| "0.0000001".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let output = args.next();
    let reference = args.next();
    let period = args
        .next()
        .unwrap_or_else(|| "0.000001".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let refine = match args.next().as_deref() {
        None => false,
        Some("--refine") => true,
        Some(_) => return Err("expected optional --refine".into()),
    };
    let run = if period == 0.0001 {
        native::solve(dt)?
    } else {
        native::solve_observed(dt, period)?
    };
    let refined = if refine {
        Some(native::solve_observed(dt / 2., period)?)
    } else {
        None
    };
    let reference_text = if let Some(path) = reference {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        include_str!("../goldens/miniqa/LOIS/LOI38/DMAFNLIN/input_44/isolid_1.json").to_string()
    };
    let g: Golden = serde_json::from_str(&reference_text).map_err(|e| e.to_string())?;
    let mut budgets = std::collections::BTreeMap::new();
    let mut unmapped = Vec::new();
    let mut temporal_budgets = std::collections::BTreeMap::new();
    for (name, c) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        if run[0].channel(name).is_none() {
            unmapped.push(name);
            continue;
        }
        let (mut err, mut norm, mut temporal_error) = (0., 0., 0.);
        for (i, &t) in g.time.iter().enumerate() {
            let value = observe(&run, name, t)?;
            if !value.is_finite() {
                return Err("nonfinite DMAFNLIN observation".into());
            }
            let weight = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            err += weight * (value - c.values[i]).powi(2);
            norm += weight * c.values[i].powi(2);
            if let Some(fine) = &refined {
                temporal_error += weight * (value - observe(fine, name, t)?).powi(2);
            }
        }
        if refined.is_some() {
            temporal_budgets.insert(
                name,
                temporal_error.sqrt()
                    / (0.001 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt()),
            );
        }
        budgets.insert(
            name,
            err.sqrt() / (0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt()),
        );
    }
    let peak = run.iter().map(|s| s.external.abs()).fold(0., f64::max);
    let balance = run
        .iter()
        .map(|s| s.balance().abs() / peak)
        .fold(0., f64::max);
    if let Some(path) = output.filter(|p| p != "-") {
        std::fs::write(path, serde_json::to_vec(&run).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"native_step":dt,"observation_period":period,"end_time":native::END,
        "compared_histories":budgets.len(),"unmapped":unmapped,"history_budgets":budgets,"temporal_budgets":temporal_budgets,"relative_work_balance":balance})
    );
    Ok(())
}

fn observe(run: &[native::Sample], name: &str, t: f64) -> Result<f64, String> {
    if !t.is_finite() || t < run[0].time || t > run.last().unwrap().time {
        return Err("reference time outside native trajectory".into());
    }
    let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
    let k = j.saturating_sub(1);
    let w = if j == k {
        0.
    } else {
        (t - run[k].time) / (run[j].time - run[k].time)
    };
    let a = run[k]
        .channel(name)
        .ok_or_else(|| format!("unmapped history {name}"))?;
    let b = run[j]
        .channel(name)
        .ok_or_else(|| format!("unmapped history {name}"))?;
    Ok((1. - w) * a + w * b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_geometry_all_histories_and_work_balance() {
        let run = native::solve(1e-6).unwrap();
        assert_eq!(run.last().unwrap().time, native::END);
        let g: Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/LOIS/LOI38/DMAFNLIN/input_44/isolid_1.json"
        ))
        .unwrap();
        let peak = run.iter().map(|s| s.external.abs()).fold(0., f64::max);
        assert_eq!(g.channels.len() - 1, 1042);
        for s in &run {
            for name in g.channels.keys().filter(|s| s.as_str() != "TIME STEP") {
                assert!(
                    s.channel(name)
                        .unwrap_or_else(|| panic!("unmapped {name}"))
                        .is_finite()
                );
            }
            assert!(
                s.balance().abs() / peak < 1e-4,
                "work residual {}",
                s.balance() / peak
            );
        }
        assert!(run[0].channel("unknown").is_none());
        assert!(native::solve(f64::NAN).is_err());
    }
}
