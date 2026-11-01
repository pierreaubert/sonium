//! Development probe for the original int357 TYPE3/5/7 shell fixture.
//!
//! Arguments: native step, output JSON, reference JSON, optional history interval.
//! A fifth argument reobserves a saved native run with matching case and intervals.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/int357.rs"]
mod int357;

fn comparisons(samples: &[int357::Sample], reference: &serde_json::Value) -> serde_json::Value {
    let native = int357::mapped_histories(samples);
    let times: Vec<_> = reference["time"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut budgets = std::collections::BTreeMap::new();
    for (key, values) in &native {
        let reference_values: Vec<_> = reference["channels"][key]["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let at: Vec<f64> = times
            .iter()
            .map(|time| {
                let hi = samples
                    .partition_point(|s| s.time < *time)
                    .min(samples.len() - 1);
                let lo = hi.saturating_sub(1);
                if lo == hi {
                    values[hi]
                } else {
                    let alpha = (time - samples[lo].time) / (samples[hi].time - samples[lo].time);
                    values[lo] * (1. - alpha) + values[hi] * alpha
                }
            })
            .collect();
        let mut error = 0.;
        let mut norm = 0.;
        for i in 1..times.len() {
            let weight = (times[i] - times[i - 1]) * 0.5;
            error += weight
                * ((at[i] - reference_values[i]).powi(2)
                    + (at[i - 1] - reference_values[i - 1]).powi(2));
            norm += weight * (reference_values[i].powi(2) + reference_values[i - 1].powi(2));
        }
        let duration = times.last().unwrap() - times[0];
        budgets.insert(
            key.clone(),
            (error / duration).sqrt() / (0.01 * (norm / duration).sqrt() + 1e-8),
        );
    }
    let unmapped: Vec<_> = reference["channels"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|key| !native.contains_key(*key))
        .collect();
    serde_json::json!({"mapped_histories":native.len(),"budgets":budgets,"unmapped_histories":unmapped,"native_histories":native})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let dt = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(1e-8);
    let output_interval = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(1e-6);
    let samples: Vec<int357::Sample> = if let Some(path) = args.get(5) {
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if saved["case"] != "INTERF/int357"
            || saved["dt"].as_f64() != Some(dt)
            || saved["output_interval"].as_f64() != Some(output_interval)
        {
            return Err(
                "saved native case or intervals do not match the requested observation".into(),
            );
        }
        serde_json::from_value(saved["samples"].clone())?
    } else {
        int357::solve(dt, output_interval)?
    };
    if samples.len() < 2
        || samples[0].time != 0.
        || (samples.last().ok_or("empty native history")?.time - int357::END).abs() > 1e-12
        || !samples.iter().all(|s| s.time.is_finite())
        || !samples.windows(2).all(|s| s[1].time > s[0].time)
    {
        return Err(
            "native history must span the full original duration in increasing time".into(),
        );
    }
    // Reference responses are read only after the full native solve.
    let reference_path = args.get(3).map(String::as_str).unwrap_or(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa/INTERF/int357.json"
    ));
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference_path)?)?;
    let comparison = comparisons(&samples, &reference);
    let result = serde_json::json!({"case":"INTERF/int357","verified":false,"native_dofs":216,"dt":dt,"output_interval":output_interval,"reobserved_from":args.get(5),"comparison":comparison,"samples":samples});
    let output = serde_json::to_string_pretty(&result)?;
    if let Some(path) = args.get(2) {
        std::fs::write(path, output)?;
    } else {
        println!("{output}");
    }
    Ok(())
}
