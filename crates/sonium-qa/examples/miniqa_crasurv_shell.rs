//! Full-duration LAW25 diagnostic companion to the permanent gate
//! `qa-fem-opencourant-crasurv-shell`.
//! A fourth CLI argument exports all mapped native histories for convergence checks.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/crasurv_shell.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
fn value(s: &native::Sample, name: &str) -> Option<f64> {
    let mass = 51.2325;
    let momentum = |a: usize| {
        (0..4)
            .map(|n| mass / 4.0 * s.velocity[6 * n + a])
            .sum::<f64>()
    };
    let energy = s.internal.iter().sum::<f64>();
    let hg = s.hourglass.iter().sum::<f64>();
    if let Some(rest) = name.strip_prefix("th_nodes ") {
        let (n, a) = rest.split_once(" ~")?;
        let n = n.parse::<usize>().ok()?.checked_div(10)?.checked_sub(1)?;
        let a = a.parse::<usize>().ok()?.checked_sub(1)?;
        if n >= 4 || a >= 6 {
            return None;
        }
        return Some(if a < 3 {
            s.displacement[6 * n + a]
        } else {
            s.velocity[6 * n + a - 3]
        });
    }
    if let Some(rest) = name.strip_prefix("th_Shell ") {
        let (n, a) = rest.split_once(" ~")?;
        let n = n.parse::<usize>().ok()?.checked_sub(100)?;
        let a = a.parse::<usize>().ok()?.checked_sub(1)?;
        if n >= 3 || a >= 11 {
            return None;
        }
        let angles = [[45.0, -45.0], [0.0, 0.0], [90.0, 90.0]][n];
        let stresses =
            std::array::from_fn::<_, 2, _>(|p| native::from_ply(s.layer_stress[n][p], angles[p]));
        return Some(match a {
            0..=2 => 0.5 * (stresses[0][a] + stresses[1][a]) + s.viscous_stress[a],
            3..=5 => (stresses[1][a - 3] - stresses[0][a - 3]) / 8.0,
            6 => s.membrane_work[n],
            7 => s.bending_work[n],
            8 => {
                if s.layer_work[n].iter().any(|w| *w >= 13.0) {
                    0.0
                } else {
                    1.0
                }
            }
            9 => s.layer_work[n].into_iter().fold(f64::INFINITY, f64::min),
            _ => s.layer_work[n].into_iter().fold(0.0, f64::max),
        });
    }
    if let Some(rest) = name.strip_prefix("Part number 60 ") {
        let (field, n) = rest.split_once(" ~")?;
        let n = n.parse::<usize>().ok()?.checked_sub(1)?;
        if n >= 3 {
            return None;
        }
        return match field {
            "IE" => Some(s.internal[n]),
            "KE" => Some(s.kinetic / 3.0),
            "MASS" => Some(mass / 3.0),
            "HE" => Some(s.hourglass[n]),
            "HEAT" => Some(0.0),
            "ERODED" => Some(if s.layer_work[n].iter().any(|w| *w >= 13.0) {
                mass / 3.0
            } else {
                0.0
            }),
            "XMOM" => Some(momentum(0) / 3.0),
            "YMOM" => Some(momentum(1) / 3.0),
            "ZMOM" => Some(momentum(2) / 3.0),
            _ => None,
        };
    }
    Some(match name {
        "MASS" => mass,
        "INTERNAL ENERGY" => energy,
        "KINETIC ENERGY" => s.kinetic,
        "ROTATION ENERGY" => s.rotation,
        "EXTERNAL WORK" => s.external_work,
        "PLASTIC WORK" => s.observed_plastic,
        "HOURGLASS ENERGY" => hg,
        "NO NAME" => energy + hg + s.kinetic + s.rotation - s.external_work,
        "X-MOMENTUM" => momentum(0),
        "Y-MOMENTUM" => momentum(1),
        "Z-MOMENTUM" => momentum(2),
        "ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PERCENTAGE ADDED MASS"
        | "SPRING ENERGY" => 0.0,
        _ => return None,
    })
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .unwrap_or_else(|| "0.00001".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let output = args.next();
    let reference = args.next().unwrap_or_else(|| {
        format!(
            "{}/goldens/miniqa/LOIS/LOI25/test_crasurv_bloc/input_44.json",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let mapped_output = args.next();
    let run = native::solve(dt)?;
    let g: Golden =
        serde_json::from_str(&std::fs::read_to_string(reference).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if g.case != "LOIS/LOI25/test_crasurv_bloc/input_44"
        || g.time.len() < 2
        || !g
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !g.time.windows(2).all(|w| w[0] < w[1])
    {
        return Err("invalid LAW25 reference".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    let mut unmapped = Vec::new();
    for (name, c) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        if value(&run[0], name).is_none() {
            unmapped.push(name);
            continue;
        }
        if c.values.len() != g.time.len() || !c.values.iter().all(|v| v.is_finite()) {
            return Err("invalid reference history".into());
        }
        let (mut err, mut norm) = (0.0, 0.0);
        for (i, &t) in g.time.iter().enumerate() {
            let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
            let k = j.saturating_sub(1);
            let w = if j == k {
                0.0
            } else {
                (t - run[k].time) / (run[j].time - run[k].time)
            };
            let predicted =
                (1.0 - w) * value(&run[k], name).unwrap() + w * value(&run[j], name).unwrap();
            if !predicted.is_finite() {
                return Err("nonfinite native observation".into());
            }
            let weight = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            err += weight * (predicted - c.values[i]).powi(2);
            norm += weight * c.values[i].powi(2);
        }
        budgets.insert(
            name,
            err.sqrt() / (0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt()),
        );
    }
    let work = run.last().unwrap().external_work.abs();
    let balance = run
        .iter()
        .map(|s| {
            (s.internal.iter().sum::<f64>()
                + s.hourglass.iter().sum::<f64>()
                + s.kinetic
                + s.rotation
                - s.external_work)
                .abs()
                / work
        })
        .fold(0.0, f64::max);
    if let Some(path) = output {
        std::fs::write(path, serde_json::to_vec(&run).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    if let Some(path) = mapped_output {
        let channels = g
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
            .map(|name| {
                let values = run
                    .iter()
                    .map(|sample| {
                        value(sample, name)
                            .filter(|v| v.is_finite())
                            .ok_or_else(|| format!("invalid or unmapped native history {name}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((name.clone(), serde_json::json!({"values": values})))
            })
            .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
        let histories = serde_json::json!({
            "case": g.case, "verified": false, "native_step": dt,
            "time": run.iter().map(|s| s.time).collect::<Vec<_>>(), "channels": channels,
        });
        std::fs::write(
            path,
            serde_json::to_vec(&histories).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"end_time":native::END,"native_step":dt,
        "compared_histories":budgets.len(),"history_budgets":budgets,"unmapped":unmapped,
        "relative_work_balance":balance,"pending":"element failure, observation validation and timestep convergence"})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_trajectory_retains_constraints_work_balance_and_all_observations() {
        let run = native::solve(0.0001).unwrap();
        assert_eq!(run.last().unwrap().time, 2.0);
        let g: Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/LOIS/LOI25/test_crasurv_bloc/input_44.json"
        ))
        .unwrap();
        let work = run.last().unwrap().external_work.abs();
        let mut compared = 0;
        for name in g
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
        {
            for sample in &run {
                assert!(value(sample, name).unwrap().is_finite(), "{name}");
            }
            compared += 1;
        }
        assert_eq!(compared, 106);
        assert!(value(&run[0], "unknown").is_none());
        for s in &run {
            assert!((s.displacement[6] - s.time).abs() < 1e-10);
            assert!((s.displacement[12] - s.time).abs() < 1e-10);
            for n in 0..4 {
                assert_eq!(s.displacement[6 * n + 1], 0.0);
            }
            let residual = s.internal.iter().sum::<f64>()
                + s.hourglass.iter().sum::<f64>()
                + s.kinetic
                + s.rotation
                - s.external_work;
            assert!(
                residual.abs() / work < 1e-4,
                "work residual at {}: {}",
                s.time,
                residual / work
            );
        }
    }
}
