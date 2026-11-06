//! Read-only grid admission counts for a selected canonical motor study.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    report_bundle::MAX_REPORT_INPUT_BYTES,
};
use std::io::Read;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: motor_admission PROJECT.json STUDY_ID".into());
    }
    let path = std::path::Path::new(&args[0]);
    if !std::fs::symlink_metadata(path)?.file_type().is_file() {
        return Err("Project must be a regular file".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_REPORT_INPUT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_REPORT_INPUT_BYTES {
        return Err("Project exceeds the input budget".into());
    }
    let document = ProjectDocument::decode(std::str::from_utf8(&bytes)?)?;
    let id = args[1].to_str().ok_or("Study ID must be UTF-8")?;
    let selected = document
        .studies
        .iter()
        .find(|s| s.study.id == id && s.study.enabled)
        .ok_or("Enabled study missing")?;
    let Some(StudyInputs::MotorField { study }) = &selected.inputs else {
        return Err("Selected study is not a motor field".into());
    };
    let motor = document
        .product
        .motors
        .iter()
        .find(|m| m.id == study.motor_id)
        .ok_or("Motor source missing")?;
    let estimate = study.estimate(motor)?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"study_id":id,"study":study,"estimate":estimate,
        "scope":"Exact fine/coarse work counts only; no solve, memory/latency prediction or numerical/material/hardware qualification."})
        )?
    );
    Ok(())
}
