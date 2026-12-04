//! Combine clean single-mesh Phase B6 diagnostics into one frequency ladder.
//!
//! Usage: `cargo run --release -p sonium-sim-speaker --example
//! phase_b_combine_mesh_levels -- MODEL.json OUTPUT_DIR MESH_1_DIR MESH_2_DIR MESH_3_DIR...`.
//! An existing single-frequency ladder can be the first input, followed by one
//! or more single-mesh diagnostics extending its numbered levels.
//! Each single-mesh input must come from `phase_b_product_broadband_gate` with one
//! diagnostic frequency and `--diagnostic-mesh` on the same clean revision.
//! The result is still diagnostic until the seven-frequency gate passes.

// Rust guideline compliant 2026-10-09

#[path = "support/phase_b_ladder.rs"]
mod phase_b_ladder;

use std::error::Error;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_sim_speaker::model::LoudspeakerModel;
use sonium_sim_speaker_modeling::{
    BROADBAND_GATE_FREQUENCIES_HZ, BROADBAND_GATE_MAX_ADJACENT_ERROR, MonolithicEvidenceGate,
    ProductMeshConvergenceEvidence, ProductMeshConvergenceLevel, ProductReferenceSweep,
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

fn single_mesh_fem_degree(
    reported: Option<&Value>,
    nodes: usize,
    pressure_dofs: Option<usize>,
    sweep_dofs: usize,
) -> Option<&'static str> {
    // Legacy reports predate the degree field and used linear tetrahedra.
    let degree = reported.map_or(Some("P1"), Value::as_str)?;
    match (degree, pressure_dofs) {
        ("P1", None) if sweep_dofs == nodes => Some("P1"),
        ("P2", Some(dofs)) if dofs > nodes && sweep_dofs == dofs => Some("P2"),
        ("P3", Some(dofs)) if dofs > nodes && sweep_dofs == dofs => Some("P3"),
        _ => None,
    }
}

struct MeshInput {
    sweep: ProductReferenceSweep,
    resolved: Vec<Value>,
    provenance: Value,
}

fn read_input(
    directory: &Path,
    model_sha256: &str,
    expected_index: usize,
) -> Result<MeshInput, Box<dyn Error>> {
    let report_bytes = std::fs::read(directory.join("gate_report.json"))?;
    let report: Value = serde_json::from_slice(&report_bytes)?;
    if expected_index == 1 && report["kind"] == "phase_b_product_broadband_gate_probe" {
        let reference_bytes = std::fs::read(directory.join("broadband_mesh_reference.json"))?;
        let sweep: ProductReferenceSweep = serde_json::from_slice(&reference_bytes)?;
        phase_b_ladder::verify_input(&report, &sweep, model_sha256)?;
        sweep.validate_monolithic_product_evidence(MonolithicEvidenceGate {
            require_mesh_convergence_ladder: true,
            max_mesh_convergence_error: f64::MAX,
            ..MonolithicEvidenceGate::default()
        })?;
        let resolved = report["resolved_mesh_levels"]
            .as_array()
            .ok_or("missing resolved levels")?
            .clone();
        let first_point = &sweep.points[0];
        let evidence = first_point
            .monolithic_evidence
            .as_ref()
            .ok_or("missing finest mesh identity")?;
        let degree = single_mesh_fem_degree(
            report.get("fem_degree"),
            evidence.mesh_node_count,
            evidence.interior_pressure_dofs,
            sweep.interior_dofs,
        )
        .ok_or("ladder FEM degree differs from its pressure space")?;
        for level in &sweep.mesh_convergence[0].levels {
            let evidence = level
                .point
                .monolithic_evidence
                .as_ref()
                .ok_or("missing mesh identity")?;
            if single_mesh_fem_degree(
                report.get("fem_degree"),
                evidence.mesh_node_count,
                evidence.interior_pressure_dofs,
                evidence
                    .interior_pressure_dofs
                    .unwrap_or(evidence.mesh_node_count),
            ) != Some(degree)
            {
                return Err("inconsistent FEM degree in input ladder".into());
            }
        }
        let revision = report
            .get("source_revision")
            .unwrap_or(&report["worktree_revision"])
            .as_str()
            .filter(|revision| !revision.is_empty())
            .ok_or("ladder has no solver revision")?;
        let provenance = json!({
            "directory": directory, "frequency_hz": first_point.frequency_hz,
            "fem_degree": degree, "source_revision": revision, "level_count": resolved.len(),
            "report_sha256": format!("{:x}", Sha256::digest(&report_bytes)),
            "reference_sha256": format!("{:x}", Sha256::digest(&reference_bytes)),
        });
        return Ok(MeshInput {
            sweep,
            resolved,
            provenance,
        });
    }
    let reference_bytes = std::fs::read(directory.join("single_mesh_reference.json"))?;
    let sweep: ProductReferenceSweep = serde_json::from_slice(&reference_bytes)?;
    let mesh = &report["mesh"];
    let point = sweep
        .points
        .first()
        .ok_or("single-mesh reference has no point")?;
    let evidence = point
        .monolithic_evidence
        .as_ref()
        .ok_or("single-mesh reference has no monolithic evidence")?;
    let fem_degree = single_mesh_fem_degree(
        report.get("fem_degree"),
        evidence.mesh_node_count,
        evidence.interior_pressure_dofs,
        sweep.interior_dofs,
    )
    .ok_or("FEM degree or pressure DOFs differ from retained mesh evidence")?;
    let label = format!("mesh-{expected_index}");
    let revision = report["worktree_revision"]
        .as_str()
        .filter(|revision| !revision.is_empty())
        .ok_or("single-mesh report has no source revision")?;
    if report["kind"] != "phase_b_product_single_mesh_diagnostic"
        || report["schema_version"] != 2
        || report["diagnostic_only"] != true
        || report["passed"] != false
        || report["worktree_clean"] != true
        || report["source_model_sha256"].as_str() != Some(model_sha256)
        || report["frequency_hz"].as_array().is_none_or(|frequencies| {
            frequencies.len() != 1 || frequencies[0].as_f64() != Some(point.frequency_hz)
        })
        || !BROADBAND_GATE_FREQUENCIES_HZ.contains(&point.frequency_hz)
        || sweep.points.len() != 1
        || !sweep.mesh_convergence.is_empty()
        || sweep.rom_promotion.is_some()
        || (fem_degree == "P3"
            && report["mesh"]["cubic_pressure_dofs"].as_u64() != Some(sweep.interior_dofs as u64))
        || evidence.exterior_surface_sha256.is_none()
        || mesh["exterior_surface_sha256"].as_str() != evidence.exterior_surface_sha256.as_deref()
        || mesh["label"].as_str() != Some(label.as_str())
        || mesh["requested_max_element_size_m"]
            .as_f64()
            .is_none_or(|size| !size.is_finite() || size <= 0.0)
        || mesh["geometry_fingerprint"].as_str()
            != Some(evidence.mesh_geometry_fingerprint.as_str())
        || mesh["diagnostics"]["node_count"].as_u64() != Some(evidence.mesh_node_count as u64)
        || mesh["diagnostics"]["tetrahedron_count"].as_u64()
            != Some(evidence.mesh_tetrahedron_count as u64)
        || mesh["maximum_tetrahedron_edge_m"].as_f64() != evidence.maximum_tetrahedron_edge_m
    {
        return Err(format!(
            "{}: input is not a clean matching single-mesh diagnostic",
            directory.display()
        )
        .into());
    }
    sweep.validate_monolithic_product_evidence(MonolithicEvidenceGate::default())?;
    let input = json!({
        "directory": directory,
        "mesh_label": label,
        "fem_degree": fem_degree,
        "frequency_hz": point.frequency_hz,
        "source_revision": revision,
        "report_sha256": format!("{:x}", Sha256::digest(&report_bytes)),
        "reference_sha256": format!("{:x}", Sha256::digest(&reference_bytes)),
    });
    Ok(MeshInput {
        sweep,
        resolved: vec![mesh.clone()],
        provenance: input,
    })
}

fn combine_inputs(inputs: &[MeshInput]) -> Result<ProductReferenceSweep, Box<dyn Error>> {
    if inputs
        .iter()
        .map(|input| input.resolved.len())
        .sum::<usize>()
        < 3
    {
        return Err("mesh convergence requires at least three solved levels".into());
    }
    let first = &inputs[0].sweep;
    let revision = inputs[0].provenance["source_revision"]
        .as_str()
        .ok_or("input has no source revision")?;
    let frequency_hz = first.points[0].frequency_hz;
    let mut previous_size = f64::INFINITY;
    let mut previous_nodes = 0;
    let mut previous_tetrahedra = 0;
    let mut previous_edge = f64::INFINITY;
    let mut fingerprints = std::collections::BTreeSet::new();
    let mut levels = Vec::new();
    let mut previous_panels = 0;
    for source in inputs {
        let sweep = &source.sweep;
        let input = &source.provenance;
        if sweep.points[0].frequency_hz != frequency_hz
            || sweep.speed_of_sound_m_per_s != first.speed_of_sound_m_per_s
            || sweep.density_kg_per_m3 != first.density_kg_per_m3
            || sweep.driver_count.max(1) != first.driver_count.max(1)
            || sweep.provenance != first.provenance
            || input["fem_degree"] != inputs[0].provenance["fem_degree"]
            || input["source_revision"].as_str() != Some(revision)
        {
            return Err("mesh diagnostics differ in frequency, medium, drivers, FEM degree, provenance, or source revision".into());
        }
        for (index, mesh) in source.resolved.iter().enumerate() {
            let point = if let Some(ladder) = sweep.mesh_convergence.first() {
                &ladder.levels[index].point
            } else {
                &sweep.points[0]
            };
            let evidence = point
                .monolithic_evidence
                .as_ref()
                .ok_or("mesh diagnostic has no monolithic evidence")?;
            let size = mesh["requested_max_element_size_m"]
                .as_f64()
                .ok_or("mesh diagnostic has no requested size")?;
            let edge = evidence
                .maximum_tetrahedron_edge_m
                .ok_or("mesh diagnostic has no measured edge")?;
            let panels = mesh["exterior_panel_count"]
                .as_u64()
                .ok_or("missing exterior panel count")?;
            if mesh["label"].as_str() != Some(format!("mesh-{}", levels.len() + 1).as_str())
                || panels <= previous_panels
                || size >= previous_size
                || evidence.mesh_node_count <= previous_nodes
                || evidence.mesh_tetrahedron_count <= previous_tetrahedra
                || edge >= previous_edge
                || !fingerprints.insert(&evidence.mesh_geometry_fingerprint)
            {
                return Err("single-mesh diagnostics are not strictly refined".into());
            }
            previous_panels = panels;
            previous_size = size;
            previous_nodes = evidence.mesh_node_count;
            previous_tetrahedra = evidence.mesh_tetrahedron_count;
            previous_edge = edge;
            levels.push(ProductMeshConvergenceLevel {
                label: mesh["label"]
                    .as_str()
                    .ok_or("mesh diagnostic has no label")?
                    .to_owned(),
                characteristic_size_m: size,
                point: point.clone(),
            });
        }
    }
    let ladder = ProductMeshConvergenceEvidence::from_levels(levels)?;
    let finest = &inputs
        .last()
        .ok_or("mesh convergence has no finest level")?
        .sweep;
    let combined = ProductReferenceSweep {
        speed_of_sound_m_per_s: finest.speed_of_sound_m_per_s,
        density_kg_per_m3: finest.density_kg_per_m3,
        interior_dofs: finest.interior_dofs,
        aperture_elements: finest.aperture_elements,
        points: finest.points.clone(),
        driver_count: finest.driver_count,
        provenance: finest.provenance,
        rom_promotion: None,
        mesh_convergence: vec![ladder],
    };
    combined.validate_monolithic_product_evidence(MonolithicEvidenceGate {
        require_mesh_convergence_ladder: true,
        max_mesh_convergence_error: f64::MAX,
        ..MonolithicEvidenceGate::default()
    })?;
    Ok(combined)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let model_path = PathBuf::from(
        arguments
            .next()
            .ok_or("expected MODEL.json OUTPUT_DIR MESH_DIR...")?,
    );
    let output_dir = PathBuf::from(
        arguments
            .next()
            .ok_or("expected MODEL.json OUTPUT_DIR MESH_DIR...")?,
    );
    let input_dirs = arguments.map(PathBuf::from).collect::<Vec<_>>();
    if input_dirs.len() < 2 {
        return Err("expected solved mesh levels, or a ladder followed by a finer mesh".into());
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

    let mut inputs = Vec::new();
    let mut next_index = 1;
    for directory in &input_dirs {
        let source = read_input(directory, &model_sha256, next_index)?;
        next_index += source.resolved.len();
        inputs.push(source);
    }
    let combined = combine_inputs(&inputs)?;
    let ladder = &combined.mesh_convergence[0];
    let source_revision = inputs[0].provenance["source_revision"]
        .as_str()
        .ok_or("input has no source revision")?;
    let report = json!({
        "kind": "phase_b_product_broadband_gate_probe",
        "schema_version": 2,
        "source_model": model_path,
        "source_model_sha256": model_sha256,
        "inputs": inputs.iter().map(|source| &source.provenance).collect::<Vec<_>>(),
        "resolved_mesh_levels": inputs.iter().flat_map(|source| &source.resolved).collect::<Vec<_>>(),
        "frequencies_hz": [combined.points[0].frequency_hz],
        "maximum_adjacent_error_limit": BROADBAND_GATE_MAX_ADJACENT_ERROR,
        "maximum_adjacent_errors": [[ladder.frequency_hz, ladder.maximum_adjacent_observable_error]],
        "far_field_last_step_errors": [[ladder.frequency_hz, ladder.last_step_far_field_error()?]],
        "passed": false,
        "failure": "single-frequency diagnostic cannot pass the broadband gate",
        "diagnostic_only": true,
        "standalone_gate_only": true,
        "candidate_promoted": false,
        "source_revision": source_revision,
        "fem_degree": inputs[0].provenance["fem_degree"],
        "worktree_revision": git_output(&["rev-parse", "HEAD"]),
        "worktree_clean": git_output(&["status", "--porcelain"]).as_deref() == Some(""),
    });
    std::fs::create_dir_all(&output_dir)?;
    std::fs::write(
        output_dir.join("broadband_mesh_reference.json"),
        serde_json::to_vec_pretty(&combined)?,
    )?;
    std::fs::write(
        output_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Err("single-frequency diagnostic cannot pass the broadband gate; see gate_report.json".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_mesh_degree_matches_pressure_space() {
        let p2 = json!("P2");
        assert_eq!(single_mesh_fem_degree(None, 4, None, 4), Some("P1"));
        assert_eq!(
            single_mesh_fem_degree(Some(&p2), 4, Some(10), 10),
            Some("P2")
        );
        assert_eq!(single_mesh_fem_degree(Some(&p2), 4, Some(10), 4), None);
        assert_eq!(single_mesh_fem_degree(None, 4, Some(10), 10), None);
        assert_eq!(single_mesh_fem_degree(Some(&p2), 4, None, 4), None);
    }
}
