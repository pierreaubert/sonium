//! Full constrained-geometry FPENMAX diagnostic; parity remains unverified.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/fpenmax.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    // Complete original geometry and initial-overlap exclusion are established
    // before external histories are loaded. Times select observations only.
    let final_state = model.sample(native::END)?;
    if final_state.coordinates.len() != 40 || final_state.time != native::END {
        return Err("incomplete native geometry or duration".into());
    }
    let text = if let Some(path) = std::env::args().nth(1) {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        include_str!("../goldens/miniqa/INTERF/INT_7/fpenmax.json").into()
    };
    let reference: Golden = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let samples: Vec<_> = reference
        .time
        .iter()
        .map(|&t| model.sample(t))
        .collect::<Result<_, _>>()?;
    let mut budgets = std::collections::BTreeMap::new();
    for (name, channel) in &reference.channels {
        if name == "TIME STEP" {
            continue;
        }
        let (mut error, mut norm) = (0., 0.);
        for (i, &t) in reference.time.iter().enumerate() {
            let value = samples[i]
                .channel(name)
                .ok_or_else(|| format!("unmapped {name}"))?;
            let weight = 0.5
                * (reference.time.get(i + 1).copied().unwrap_or(t)
                    - if i == 0 { t } else { reference.time[i - 1] });
            error += weight * (value - channel.values[i]).powi(2);
            norm += weight * channel.values[i].powi(2);
        }
        budgets.insert(
            name,
            error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * reference.time.last().unwrap().sqrt()),
        );
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"nodes":40,"shells":26,"constrained_dofs":240,
        "native_end_time":native::END,"history_budgets":budgets})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_geometry_mass_and_prescribed_momentum() {
        let model = native::Model::original().unwrap();
        for t in [0., 25., 49., 51., 100., native::END] {
            let sample = model.sample(t).unwrap();
            assert_eq!(sample.coordinates.len(), 40);
            assert!(
                (sample.channel("MASS").unwrap() - 1.265e-6 * 0.3 * (625. + 16.)).abs() < 1e-16
            );
            let moving_mass = sample.channel("stempel MASS").unwrap();
            let velocity = sample.channel("NULL.1 57 ~5").unwrap();
            assert!((sample.channel("Y-MOMENTUM").unwrap() - moving_mass * velocity).abs() < 1e-18);
            assert_eq!(
                sample.channel("KINETIC ENERGY"),
                sample.channel("EXTERNAL WORK")
            );
            assert_eq!(sample.channel("CONTACT ENERGY"), Some(0.));
        }
        assert!(model.sample(f64::NAN).is_err());
        assert!(model.sample(native::END + 1.).is_err());
        assert!(model.sample(0.).unwrap().channel("unknown").is_none());
    }
}
