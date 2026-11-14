//! Resolve an opt-in body-fitted cavity mesh for a saved product candidate.
//!
//! Usage: `phase_b_volume_mesh_probe MODEL.json RIM_EDGE_M VOLUME_EDGE_M`.

// Rust guideline compliant 2026-10-09

use std::error::Error;
use std::time::Instant;

use serde_json::json;
use sonium_sim_speaker::model::LoudspeakerModel;
use sonium_sim_speaker_modeling::{
    ProductInteriorMeshConfig, build_body_fitted_sealed_product_interior_mesh,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let model_path = arguments
        .next()
        .ok_or("expected MODEL.json RIM_EDGE_M VOLUME_EDGE_M")?;
    let rim_edge_m = arguments
        .next()
        .ok_or("expected RIM_EDGE_M")?
        .parse::<f64>()?;
    let volume_edge_m = arguments
        .next()
        .ok_or("expected VOLUME_EDGE_M")?
        .parse::<f64>()?;
    if arguments.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let model: LoudspeakerModel = serde_json::from_slice(&std::fs::read(&model_path)?)?;
    let product = model
        .product_design
        .as_ref()
        .ok_or("model has no product design")?;
    let config = ProductInteriorMeshConfig {
        max_element_size_m: rim_edge_m,
        volume_target_edge_m: Some(volume_edge_m),
        ..ProductInteriorMeshConfig::default()
    };
    let started = Instant::now();
    let mesh = build_body_fitted_sealed_product_interior_mesh(product, config)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "phase_b_volume_mesh_probe",
            "source_model": model_path,
            "config": config,
            "diagnostics": mesh.diagnostics,
            "maximum_tetrahedron_edge_m": mesh.maximum_tetrahedron_edge_m(),
            "geometry_fingerprint": mesh.geometry_fingerprint,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        }))?
    );
    Ok(())
}
