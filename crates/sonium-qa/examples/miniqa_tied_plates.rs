//! Development probe for the original deformable TYPE2 spot-tied plates.
//! Optional fifth argument reobserves saved native samples without another solve.
// Rust guideline compliant 2026-02-21

#[path = "../bin/support/tied_plates.rs"]
mod tied_plates;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let dt = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(1e-5);
    let output_interval = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0.001);
    let samples: Vec<tied_plates::Sample> = if let Some(path) = args.get(5) {
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if saved["dt"].as_f64() != Some(dt)
            || saved["output_interval"].as_f64() != Some(output_interval)
            || saved["case"] != "INTERF/INT_2/pl_dam_ilev"
        {
            return Err(
                "saved native run metadata does not match requested case and intervals".into(),
            );
        }
        serde_json::from_value(saved["samples"].clone())?
    } else {
        tied_plates::solve(dt, output_interval)?
    };
    if samples.len() < 2
        || samples[0].time != 0.
        || (samples.last().ok_or("empty native history")?.time - tied_plates::END).abs() > 1e-12
        || samples.windows(2).any(|s| s[1].time <= s[0].time)
    {
        return Err(
            "native samples must span the original full duration in increasing time".into(),
        );
    }
    // Solve or load native-only samples before reading any reference responses.
    let reference_path = args.get(3).map(String::as_str).unwrap_or(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa/INTERF/INT_2/pl_dam_ilev.json"
    ));
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference_path)?)?;
    let times: Vec<f64> = reference["time"]
        .as_array()
        .ok_or("missing reference times")?
        .iter()
        .map(|x| x.as_f64().ok_or("invalid reference time"))
        .collect::<Result<_, _>>()?;
    let mut budgets = std::collections::BTreeMap::new();
    let mut unmapped = Vec::new();
    for (name, channel) in reference["channels"]
        .as_object()
        .ok_or("missing reference channels")?
    {
        if samples[0].channel(name).is_none() {
            unmapped.push(name);
            continue;
        }
        let mut previous = None;
        let mut error = 0.;
        let mut norm = 0.;
        for (i, &time) in times.iter().enumerate() {
            let hi = samples
                .partition_point(|s| s.time < time)
                .min(samples.len() - 1);
            let lo = hi.saturating_sub(1);
            let alpha = if hi == lo {
                0.
            } else {
                (time - samples[lo].time) / (samples[hi].time - samples[lo].time)
            };
            let native = samples[lo].channel(name).unwrap() * (1. - alpha)
                + samples[hi].channel(name).unwrap() * alpha;
            let value = channel["values"][i]
                .as_f64()
                .ok_or("invalid reference sample")?;
            let diff = (native - value).powi(2);
            let square = value * value;
            if let Some((t, e, n)) = previous {
                let weight = 0.5 * (time - t);
                error += weight * (e + diff);
                norm += weight * (n + square);
            }
            previous = Some((time, diff, square));
        }
        let duration = times.last().ok_or("empty history")? - times[0];
        budgets.insert(
            name,
            (error / duration).sqrt() / (0.01 * (norm / duration).sqrt() + 1e-8),
        );
    }
    let result = serde_json::json!({"case":"INTERF/INT_2/pl_dam_ilev","verified":false,"native_dofs":108,"shells":10,"springs":1,"spot_ties":2,"dt":dt,"output_interval":output_interval,"reobserved_from":args.get(5),"comparison":{"budgets":budgets,"unmapped_histories":unmapped},"native_histories":reference["channels"].as_object().ok_or("missing channels")?.keys().filter_map(|name| samples[0].channel(name).map(|_| (name.clone(), samples.iter().map(|s| s.channel(name).unwrap()).collect::<Vec<_>>()))).collect::<std::collections::BTreeMap<_, _>>(),"samples":samples});
    let output = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("/tmp/miniqa-tied-plates.json");
    std::fs::write(output, serde_json::to_string_pretty(&result)?)?;
    Ok(())
}
