//! Diagnostic native leg; parity remains unverified until every history is compared.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/damped_composite.rs"]
mod native;

use sonium_qa::rad::oc_golden::Golden;

fn validate_grid(time: &[f64]) -> Result<(), String> {
    if time.len() < 2
        || time[0] != 0.
        || (time[time.len() - 1] - native::END).abs() > 1e-12
        || !time
            .iter()
            .all(|t| t.is_finite() && *t >= 0. && *t <= native::END + 1e-12)
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err(
            "samples must span the complete original duration with increasing finite times".into(),
        );
    }
    Ok(())
}

fn export_histories(samples: &[native::Sample], source: Option<&str>) -> Result<(), String> {
    let time: Vec<_> = samples.iter().map(|s| s.time).collect();
    validate_grid(&time)?;
    // Only channel names are used here, after native integration or loading.
    let reference: Golden = serde_json::from_str(include_str!(
        "../goldens/miniqa/OPTIONS/damp/new_test_v11.json"
    ))
    .map_err(|e| e.to_string())?;
    let mut channels = std::collections::BTreeMap::new();
    for name in reference
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let values = samples
            .iter()
            .map(|s| {
                s.channel(name)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("unmapped/nonfinite channel {name}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        channels.insert(name, values);
    }
    let source_sha256 = source
        .map(|path| {
            use sha2::{Digest, Sha256};
            std::fs::read(path)
                .map(|bytes| format!("{:x}", Sha256::digest(bytes)))
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    let work_scale = samples
        .iter()
        .map(|s| s.wall_work.abs())
        .fold(0., f64::max)
        .max(1e-30);
    let residual = |s: &native::Sample| {
        s.internal
            .iter()
            .chain(&s.kinetic)
            .chain(&s.rotation)
            .chain(&s.hourglass)
            .sum::<f64>()
            + s.damping_work
            + s.contact_loss
            - s.wall_work
    };
    let raw_balance = samples
        .iter()
        .map(|s| residual(s).abs() / work_scale)
        .fold(0., f64::max);
    // Report projection work separately as well as the existing gate's identity.
    let balance = samples
        .iter()
        .map(|s| (residual(s) - s.projection_energy).abs() / work_scale)
        .fold(0., f64::max);
    let projection = samples
        .iter()
        .map(|s| s.projection_energy.abs() / work_scale)
        .fold(0., f64::max);
    println!(
        "{}",
        serde_json::json!({"case":"OPTIONS/damp/new_test_v11",
        "verified":false,"time":time,"channels":channels,
        "reobserved_from":source,"source_sha256":source_sha256,
        "relative_work_balance":balance,"raw_relative_work_balance":raw_balance,
        "relative_projection_work":projection})
    );
    Ok(())
}

fn compare(samples: &[native::Sample]) -> Result<(), String> {
    let golden: Golden = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/reference.json"
    ))
    .map_err(|e| e.to_string())?;
    let mut unsupported = Vec::new();
    let mut budgets = std::collections::BTreeMap::new();
    for (name, reference) in &golden.channels {
        if name == "TIME STEP" {
            continue;
        }
        if samples[0].channel(name).is_none() {
            unsupported.push(name.clone());
            continue;
        }
        let mut squared = 0.0;
        let mut scale = 0.0;
        for (i, &time) in golden.time.iter().enumerate() {
            let right = samples
                .partition_point(|s| s.time < time)
                .min(samples.len() - 1);
            let left = right.saturating_sub(1);
            let span = samples[right].time - samples[left].time;
            let fraction = if span > 0.0 {
                (time - samples[left].time) / span
            } else {
                0.0
            };
            let a = samples[left]
                .channel(name)
                .ok_or("unsupported native channel")?;
            let b = samples[right]
                .channel(name)
                .ok_or("unsupported native channel")?;
            let actual = a + fraction * (b - a);
            let before = if i == 0 { time } else { golden.time[i - 1] };
            let after = golden.time.get(i + 1).copied().unwrap_or(time);
            let weight = 0.5 * (after - before);
            squared += weight * (actual - reference.values[i]).powi(2);
            scale += weight * reference.values[i].powi(2);
        }
        let floor = 1e-8 * golden.time.last().ok_or("empty reference")?.sqrt();
        budgets.insert(name.clone(), squared.sqrt() / (floor + 0.01 * scale.sqrt()));
    }
    println!(
        "{}",
        serde_json::json!({
            "verified":false,
            "reason":"Diagnostic only: independent work balance, staggering and convergence gates remain pending",
            "compared_channels":budgets.len(),"unsupported_channels":unsupported,
            "history_budget_fractions":budgets,
        })
    );
    Err("native parity remains unverified".into())
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dt = std::env::args()
        .nth(1)
        .map(|s| s.parse::<f64>().expect("numeric timestep"))
        .unwrap_or(1e-5);
    let one_point = std::env::args().any(|arg| arg == "--one-point");
    let rayleigh = std::env::args().any(|arg| arg == "--rayleigh");
    let comparison = std::env::args().any(|arg| arg == "--compare");
    let source = args
        .iter()
        .position(|a| a == "--reobserve")
        .map(|i| args.get(i + 1).ok_or("--reobserve requires a JSONL path"))
        .transpose();
    let result = source.map_err(str::to_owned).and_then(|source| {
        let samples = if let Some(path) = source {
            std::fs::read_to_string(path)
                .map_err(|e| e.to_string())?
                .lines()
                .map(|line| serde_json::from_str::<native::Sample>(line).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            native::solve(
                dt,
                if comparison || std::env::args().any(|arg| arg == "--dense") {
                    0.001
                } else {
                    0.1
                },
                one_point,
                rayleigh,
            )?
        };
        validate_grid(&samples.iter().map(|s| s.time).collect::<Vec<_>>())?;
        if args.iter().any(|a| a == "--histories") {
            return export_histories(&samples, source.map(String::as_str));
        }
        if comparison {
            return compare(&samples);
        }
        for sample in samples {
            println!(
                "{}",
                serde_json::to_string(&sample).expect("finite native snapshot")
            );
        }
        Ok(())
    });
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reobservation_rejects_truncated_or_invalid_time_grids() {
        assert!(validate_grid(&[0., 0.5, native::END]).is_ok());
        for invalid in [
            &[][..],
            &[0.],
            &[0., 0.5],
            &[0., 0.5, 0.5, native::END],
            &[0., f64::NAN, native::END],
            &[0.1, native::END],
            &[0., 2., native::END],
        ] {
            assert!(validate_grid(invalid).is_err());
        }
    }
}
