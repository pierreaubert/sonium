//! Evolve the original DTMIN model with geometry-only numerical event refinement.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/small_boule.rs"]
mod native;

use flate2::{Compression, write::GzEncoder};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
};

#[derive(Serialize)]
struct Record<'a> {
    epoch: usize,
    time: f64,
    incoming_dt: f64,
    outgoing_dt: f64,
    kick_dt: f64,
    sample: &'a native::Sample,
    channels: BTreeMap<&'a str, f64>,
}

fn main() -> Result<(), String> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if arguments.len() != 2 {
        return Err(
            "usage: miniqa_dtmin_event_dynamics REFINEMENT_0_OR_1 NEW_ARCHIVE.jsonl.gz".into(),
        );
    }
    let refinement: u8 = arguments[0]
        .parse()
        .map_err(|e: std::num::ParseIntError| e.to_string())?;
    let model = native::Model::for_case(native::Case::Dtmin)?;
    let events = native::events::ballistic(&model)?;
    let epochs = native::events::graded_epochs(&events, refinement)?;
    let file = File::create_new(&arguments[1]).map_err(|e| e.to_string())?;
    let samples = native::solve_dtmin_epochs(&epochs)?;
    // Read only the original observation names. No reference response enters
    // the grid, force assembly, material update, or integration.
    let golden: serde_json::Value = serde_json::from_str(include_str!(
        "../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02.json"
    ))
    .map_err(|e| e.to_string())?;
    let names: Vec<_> = golden["channels"]
        .as_object()
        .ok_or("missing original history names")?
        .keys()
        .map(String::as_str)
        .filter(|n| *n != "TIME STEP")
        .collect();
    if names.len() != 70 || samples.len() != epochs.len() {
        return Err("complete original70-history epoch coverage required".into());
    }
    let mut writer = GzEncoder::new(BufWriter::new(file), Compression::fast());
    let mut minimum_dt = f64::INFINITY;
    let mut maximum_dt: f64 = 0.;
    for (index, sample) in samples.iter().enumerate() {
        let incoming_dt = if index == 0 {
            epochs[1]
        } else {
            epochs[index] - epochs[index - 1]
        };
        let outgoing_dt = if index + 1 == epochs.len() {
            incoming_dt
        } else {
            epochs[index + 1] - epochs[index]
        };
        let kick_dt = if index == 0 {
            0.5 * outgoing_dt
        } else {
            0.5 * (incoming_dt + outgoing_dt)
        };
        minimum_dt = minimum_dt.min(incoming_dt);
        maximum_dt = maximum_dt.max(incoming_dt);
        let channels = names
            .iter()
            .map(|&name| {
                sample
                    .channel(name, &model)
                    .map(|value| (name, value))
                    .ok_or_else(|| format!("unmapped original channel {name}"))
            })
            .collect::<Result<_, _>>()?;
        serde_json::to_writer(
            &mut writer,
            &Record {
                epoch: index,
                time: epochs[index],
                incoming_dt,
                outgoing_dt,
                kick_dt,
                sample,
                channels,
            },
        )
        .map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    writer
        .finish()
        .map_err(|e| e.to_string())?
        .flush()
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::json!({
            "case": model.case.key(), "end": model.case.end(), "nodes": model.node_ids.len(),
            "shells": model.shells.len(), "physical_histories": names.len(),
            "epochs": epochs.len(), "steps": epochs.len()-1, "refinement": refinement,
            "minimum_dt": minimum_dt, "maximum_dt": maximum_dt, "events": events,
            "physical_input_only": true, "source_response_drives_motion": false,
            "full_case_qualified": false, "physical_work_certified": false,
        })
    );
    Ok(())
}
