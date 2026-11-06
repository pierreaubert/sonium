//! Export actual canonical chamber meshes, typed patches and geometry evidence.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_sim_speaker::canonical_interior_mesh::{
    CanonicalInteriorMeshConfig, build_canonical_interior_meshes,
};
use sonium_sim_speaker::interior_load::InteriorAcousticOperator;
use sonium_sim_speaker_modeling::AcousticMedium;
use sonium_speaker_contract::document::ProjectDocument;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(1..=3).contains(&args.len()) {
        return Err(
            "usage: canonical_interior_mesh PROJECT_JSON [CONFIG_JSON [FREQUENCIES_JSON]]".into(),
        );
    }
    let raw = std::fs::read(&args[0])?;
    let document = ProjectDocument::decode(std::str::from_utf8(&raw)?)?;
    let config: CanonicalInteriorMeshConfig = if let Some(path) = args.get(1) {
        serde_json::from_slice(&std::fs::read(path)?)?
    } else {
        CanonicalInteriorMeshConfig::default()
    };
    let meshes = build_canonical_interior_meshes(&document, config)?;
    let frequencies: Vec<f64> = if let Some(path) = args.get(2) {
        serde_json::from_slice(&std::fs::read(path)?)?
    } else {
        Vec::new()
    };
    if frequencies.len() > 64 || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err("bounded reference requires at most 64 finite positive frequencies".into());
    }
    let medium = AcousticMedium::standard_air();
    let chambers:Vec<_>=meshes.into_iter().map(|c| -> Result<serde_json::Value,Box<dyn std::error::Error>> {
        let mut points=Vec::new();
        for &frequency in &frequencies {
            let started=std::time::Instant::now();
            let operator=InteriorAcousticOperator::build(&c.interior,&c.sources,frequency,medium.density_kg_per_m3,medium.sound_speed_m_per_s)?;
            let elapsed_seconds=started.elapsed().as_secs_f64();
            let mut fields=Vec::new();
            for column in 0..c.sources.len() {
                let mut q=vec![Complex64::default();c.sources.len()];q[column]=Complex64::new(1.0,0.0);
                fields.push(operator.pressure(&q)?.into_iter().map(|p|[p.re,p.im]).collect::<Vec<_>>());
            }
            points.push(json!({"frequency_hz":frequency,"impedance_pa_s_per_m3":operator.impedance().iter().map(|row|row.iter().map(|p|[p.re,p.im]).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "unit_inward_flow_nodal_pressure_pa":fields,"diagnostics":operator.diagnostics(),"areas_m2":operator.areas_m2(),"build_elapsed_seconds":elapsed_seconds}));
        }
        Ok(json!({
        "chamber_id":c.chamber_id,"sources":c.sources,"solid_exclusion_ids":c.solid_exclusion_ids,
        "geometry_fingerprint":c.interior.geometry_fingerprint,"diagnostics":c.diagnostics,"mesh_diagnostics":c.interior.diagnostics,
        "nodes_m":c.interior.mesh.nodes.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>(),
        "tetrahedra":c.interior.mesh.elements.iter().map(|e|&e.nodes).collect::<Vec<_>>(),
        "boundary_faces":c.interior.mesh.boundaries.iter().map(|b|json!({"nodes":b.nodes,"marker":b.marker})).collect::<Vec<_>>(),
        "patches":c.interior.patches,"points":points
    }))}).collect::<Result<_,_>>()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version":1,"project_sha256":format!("{:x}",Sha256::digest(raw)),"project":document,"config":config,"chambers":chambers,
            "medium":{"density_kg_per_m3":medium.density_kg_per_m3,"sound_speed_m_per_s":medium.sound_speed_m_per_s},
            "scope":"Canonical conforming layered polygonal chamber/solid/tube meshes. No interior-circuit/native field integration, mesh-converged acoustic or measured-speaker qualification."
        }))?
    );
    Ok(())
}
