//! Shared validation for retained, single-frequency product ladders.
use serde_json::Value;
use sonium_sim_speaker_modeling::{BROADBAND_GATE_FREQUENCIES_HZ, ProductReferenceSweep};
use std::error::Error;

pub(super) fn verify_input(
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
        if (report["fem_degree"] == "P3"
            && (mesh.interior_pressure_dofs.is_none()
                || reported["cubic_pressure_dofs"].as_u64()
                    != mesh.interior_pressure_dofs.map(|n| n as u64)))
            || mesh.exterior_surface_sha256.is_none()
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
