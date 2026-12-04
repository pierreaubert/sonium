//! Combine independently refined Phase B6 frequency diagnostics.
//!
//! Usage: `cargo run --release -p sonium-sim-speaker --example
//! phase_b_combine_broadband_gate -- MODEL.json OUTPUT_DIR INPUT_DIR...`.
//! Each input directory must contain a clean single-frequency
//! `phase_b_product_broadband_gate` report and its retained reference sweep.
//! This command records a gate verdict; it never promotes a candidate.

// Rust guideline compliant 2026-10-09

use std::error::Error;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_sim_speaker::model::LoudspeakerModel;
use sonium_sim_speaker_modeling::{
    BROADBAND_GATE_FREQUENCIES_HZ, BROADBAND_GATE_MAX_ADJACENT_ERROR, MonolithicEvidenceGate,
    ProductReferenceSweep,
};

fn git_output(arguments: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn verify_input(
    report: &Value,
    sweep: &ProductReferenceSweep,
    model_sha256: &str,
) -> Result<(), Box<dyn Error>> {
    if report["kind"] != "phase_b_product_broadband_gate_probe"
        || report["schema_version"] != 2
        || report["diagnostic_only"] != true
        || report["worktree_clean"] != true
        || report["source_model_sha256"].as_str() != Some(model_sha256)
        || sweep.points.len() != 1
        || sweep.mesh_convergence.len() != 1
        || report["frequencies_hz"]
            .as_array()
            .is_none_or(|frequencies| {
                frequencies.len() != 1
                    || frequencies[0].as_f64() != Some(sweep.points[0].frequency_hz)
            })
        || !BROADBAND_GATE_FREQUENCIES_HZ.contains(&sweep.points[0].frequency_hz)
    {
        return Err("input is not a clean canonical single-frequency model diagnostic".into());
    }
    let ladder = &sweep.mesh_convergence[0];
    let resolved = report["resolved_mesh_levels"]
        .as_array()
        .ok_or("input report has no resolved mesh levels")?;
    if resolved.len() != ladder.levels.len() {
        return Err("input report and sweep have different mesh level counts".into());
    }
    for (reported, level) in resolved.iter().zip(&ladder.levels) {
        let mesh = level
            .point
            .monolithic_evidence
            .as_ref()
            .ok_or("input ladder has no monolithic mesh evidence")?;
        if mesh.exterior_surface_sha256.is_none()
            || reported["exterior_surface_sha256"].as_str()
                != mesh.exterior_surface_sha256.as_deref()
            || reported["label"].as_str() != Some(level.label.as_str())
            || reported["requested_max_element_size_m"].as_f64()
                != Some(level.characteristic_size_m)
            || reported["geometry_fingerprint"].as_str()
                != Some(mesh.mesh_geometry_fingerprint.as_str())
            || reported["diagnostics"]["node_count"].as_u64() != Some(mesh.mesh_node_count as u64)
            || reported["diagnostics"]["tetrahedron_count"].as_u64()
                != Some(mesh.mesh_tetrahedron_count as u64)
            || reported["maximum_tetrahedron_edge_m"].as_f64() != mesh.maximum_tetrahedron_edge_m
        {
            return Err("input report and retained mesh evidence differ".into());
        }
    }
    Ok(())
}

fn read_input(
    directory: &Path,
    model_sha256: &str,
) -> Result<(ProductReferenceSweep, Value), Box<dyn Error>> {
    let report_bytes = std::fs::read(directory.join("gate_report.json"))?;
    let sweep_bytes = std::fs::read(directory.join("broadband_mesh_reference.json"))?;
    let report: Value = serde_json::from_slice(&report_bytes)?;
    let sweep: ProductReferenceSweep = serde_json::from_slice(&sweep_bytes)?;
    verify_input(&report, &sweep, model_sha256)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    let input = json!({
        "directory": directory,
        "frequency_hz": sweep.points[0].frequency_hz,
        "report_sha256": format!("{:x}", Sha256::digest(&report_bytes)),
        "reference_sha256": format!("{:x}", Sha256::digest(&sweep_bytes)),
        "source_revision": report["worktree_revision"],
    });
    Ok((sweep, input))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let model_path = PathBuf::from(
        arguments
            .next()
            .ok_or("expected MODEL.json OUTPUT_DIR INPUT_DIR...")?,
    );
    let output_dir = PathBuf::from(
        arguments
            .next()
            .ok_or("expected MODEL.json OUTPUT_DIR INPUT_DIR...")?,
    );
    let input_dirs = arguments.map(PathBuf::from).collect::<Vec<_>>();
    if input_dirs.is_empty() {
        return Err("expected at least one single-frequency input directory".into());
    }
    if output_dir.exists() {
        return Err("output directory already exists".into());
    }
    let model_bytes = std::fs::read(&model_path)?;
    let model_sha256 = format!("{:x}", Sha256::digest(&model_bytes));
    let model: LoudspeakerModel = serde_json::from_slice(&model_bytes)?;
    if model.product_design.is_none() {
        return Err("model has no product design".into());
    }

    let mut sweeps = Vec::with_capacity(input_dirs.len());
    let mut inputs = Vec::with_capacity(input_dirs.len());
    for directory in &input_dirs {
        let (sweep, input) = read_input(directory, &model_sha256)?;
        sweeps.push(sweep);
        inputs.push(input);
    }
    let combined = ProductReferenceSweep::combine_frequency_ladders(sweeps)?;
    let verdict = combined
        .validate_monolithic_product_evidence(MonolithicEvidenceGate::strict_broadband_product());
    let passed = verdict.is_ok();
    let failure = verdict.err().map(|error| error.to_string());
    let errors = combined
        .mesh_convergence
        .iter()
        .map(|ladder| {
            json!({
                "frequency_hz": ladder.frequency_hz,
                "maximum_adjacent_observable_error": ladder.maximum_adjacent_observable_error,
                "last_step_far_field_error": ladder.last_step_far_field_error().ok(),
            })
        })
        .collect::<Vec<_>>();
    let report = json!({
        "kind": "phase_b_frequency_adaptive_broadband_gate",
        "schema_version": 2,
        "source_model": model_path,
        "source_model_sha256": model_sha256,
        "inputs": inputs,
        "frequencies_hz": combined.points.iter().map(|point| point.frequency_hz).collect::<Vec<_>>(),
        "required_frequencies_hz": BROADBAND_GATE_FREQUENCIES_HZ,
        "maximum_adjacent_error_limit": BROADBAND_GATE_MAX_ADJACENT_ERROR,
        "errors": errors,
        "passed": passed,
        "failure": failure,
        "diagnostic_only": !passed,
        "standalone_gate_only": true,
        "candidate_promoted": false,
        "worktree_revision": git_output(&["rev-parse", "HEAD"]),
        "worktree_clean": git_output(&["status", "--porcelain"]).as_deref() == Some(""),
    });
    std::fs::create_dir_all(&output_dir)?;
    std::fs::write(
        output_dir.join("adaptive_broadband_mesh_reference.json"),
        serde_json::to_vec_pretty(&combined)?,
    )?;
    std::fs::write(
        output_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !passed {
        return Err("frequency-adaptive broadband gate did not pass; see gate_report.json".into());
    }
    Ok(())
}
