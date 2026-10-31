//! Development probe for the full original TYPE7 friction shell fixture.
//!
//! Arguments: native step, output JSON, reference JSON, optional history interval.
//! A fifth argument reobserves a saved native run with matching case and intervals.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/friction.rs"]
mod friction;

fn comparisons(samples: &[friction::Sample], reference: &serde_json::Value) -> serde_json::Value {
    let mut native = std::collections::BTreeMap::new();
    for (id, node) in [(31, 0), (32, 1), (51, 4), (52, 5), (71, 8), (72, 9)] {
        for d in 0..6 {
            native.insert(
                format!("FRICTD00_th_nodes {id} ~{}", d + 1),
                samples
                    .iter()
                    .map(|s| {
                        if d < 3 {
                            s.displacement[node][d]
                        } else {
                            s.velocity[node][d - 3]
                        }
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    for (part, id) in [31, 51, 71].into_iter().enumerate() {
        for d in 0..11 {
            native.insert(
                format!("TH Shell selection {id} ~{}", d + 1),
                samples.iter().map(|s| s.shell_history[part][d]).collect(),
            );
        }
    }
    for part in 0..3 {
        for field in [
            "IE", "KE", "XMOM", "YMOM", "ZMOM", "HE", "MASS", "HEAT", "ERODED",
        ] {
            native.insert(
                format!("Part number {} {field}", part + 1),
                samples
                    .iter()
                    .map(|s| match field {
                        "IE" => s.internal[part],
                        "KE" => s.kinetic[part],
                        "XMOM" => s.momentum[part][0],
                        "YMOM" => s.momentum[part][1],
                        "ZMOM" => s.momentum[part][2],
                        "HE" => s.hourglass[part],
                        "MASS" => {
                            if part == 1 {
                                14400.
                            } else {
                                0.09
                            }
                        }
                        // No thermal coupling or erosion in this fixture.
                        "HEAT" | "ERODED" => 0.,
                        _ => unreachable!(),
                    })
                    .collect(),
            );
        }
    }
    for d in 0..6 {
        // THKIN writes cumulative normal/tangential impulses. Its convention
        // is the force on the master, opposite to the secondary force here.
        native.insert(
            format!("Interfaces 2 interface ~{}", d + 1),
            samples
                .iter()
                .map(|s| {
                    if d < 3 {
                        -s.interface_normal_impulse[d]
                    } else {
                        -s.interface_tangential_impulse[d - 3]
                    }
                })
                .collect(),
        );
        native.insert(
            format!("Rigid walls 1 rwall ~{}", d + 1),
            samples
                .iter()
                .map(|s| match d {
                    2 => -s.wall_impulse[2],
                    3 => -s.wall_impulse[0],
                    4 => -s.wall_impulse[1],
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "EXTERNAL WORK",
        "CONTACT ENERGY",
        "ELASTIC CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
        "DAMPING CONTACT ENERGY",
        "HOURGLASS ENERGY",
        "PLASTIC WORK",
        "NO NAME",
        "MASS",
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "INLET MASS",
        "OUTLET MASS",
        "INLET ENERGY",
        "OUTLET ENERGY",
        "SPRING ENERGY",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    // hist2.F includes rigid-wall work in WFEXT. The untied quadratic
                    // TYPE7 branch omits normal loss from ECONTDT; preserve that output
                    // convention while retaining true damping in the native snapshot.
                    "EXTERNAL WORK" => s.external_work - s.wall_loss,
                    "CONTACT ENERGY" => s.contact_elastic + s.contact_friction,
                    "ELASTIC CONTACT ENERGY" => s.contact_elastic,
                    "FRICTIONAL CONTACT ENERGY" => s.contact_friction,
                    "DAMPING CONTACT ENERGY" => 0.,
                    "HOURGLASS ENERGY" => s.hourglass.iter().sum(),
                    "PLASTIC WORK" => s.plastic_work,
                    "NO NAME" => s.work_residual - s.contact_damping,
                    "MASS" => 14400.18,
                    // No mass scaling, flux boundaries or spring elements are active.
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "INTERNAL ENERGY",
        "KINETIC ENERGY",
        "ROTATION ENERGY",
        "X-MOMENTUM",
        "Y-MOMENTUM",
        "Z-MOMENTUM",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    "INTERNAL ENERGY" => s.internal.iter().sum(),
                    "KINETIC ENERGY" => s.kinetic.iter().sum(),
                    "ROTATION ENERGY" => s.rotation.iter().sum(),
                    "X-MOMENTUM" => s.momentum.iter().map(|m| m[0]).sum(),
                    "Y-MOMENTUM" => s.momentum.iter().map(|m| m[1]).sum(),
                    _ => s.momentum.iter().map(|m| m[2]).sum(),
                })
                .collect(),
        );
    }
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
    let samples: Vec<friction::Sample> = if let Some(path) = args.get(5) {
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if saved["case"] != "INTERF/INT_7/friction"
            || saved["dt"].as_f64() != Some(dt)
            || saved["output_interval"].as_f64() != Some(output_interval)
        {
            return Err(
                "saved native case or intervals do not match the requested observation".into(),
            );
        }
        serde_json::from_value(saved["samples"].clone())?
    } else {
        friction::solve(dt, output_interval)?
    };
    if samples.len() < 2
        || samples[0].time != 0.
        || (samples.last().ok_or("empty native history")?.time - friction::END).abs() > 1e-12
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
        "/goldens/miniqa/INTERF/INT_7/friction.json"
    ));
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference_path)?)?;
    let comparison = comparisons(&samples, &reference);
    let result = serde_json::json!({"case":"INTERF/INT_7/friction","verified":false,"native_dofs":72,"dt":dt,"output_interval":output_interval,"reobserved_from":args.get(5),"comparison":comparison,"samples":samples});
    let output = serde_json::to_string_pretty(&result)?;
    if let Some(path) = args.get(2) {
        std::fs::write(path, output)?;
    } else {
        println!("{output}");
    }
    Ok(())
}
