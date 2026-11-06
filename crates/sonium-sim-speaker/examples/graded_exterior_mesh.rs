//! Export actual aperture-graded exterior geometry without running BEM.

// Rust guideline compliant 2026-02-21

use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_sim_speaker::{
    exterior_refinement::{GradedExteriorMeshConfig, refine_graded_exterior_mesh},
    mesh_gen::{MeshRegion, SpeakerMesh, conform_planar_surface_mesh},
    passive_radiation::preview_passive_radiation,
};
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: graded_exterior_mesh PROJECT_JSON POLICY_JSON".into());
    }
    let project_bytes = std::fs::read(&args[0])?;
    let policy_bytes = std::fs::read(&args[1])?;
    let document = ProjectDocument::decode(std::str::from_utf8(&project_bytes)?)?;
    let config: GradedExteriorMeshConfig = serde_json::from_slice(&policy_bytes)?;
    let study = document
        .studies
        .iter()
        .find(|s| matches!(s.inputs, Some(StudyInputs::PassiveRadiation { .. })))
        .ok_or("project requires a passive radiation study")?;
    let geometry = preview_passive_radiation(&document, &study.study.id)?.geometry;
    let mesh = SpeakerMesh {
        node_normals: vec![[0.; 3]; geometry.nodes_m.len()],
        nodes: geometry.nodes_m,
        triangles: geometry.triangles,
        region: geometry
            .source_index
            .into_iter()
            .map(|s| s.map_or(MeshRegion::CabinetWall, MeshRegion::DriverAperture))
            .collect(),
    };
    let (base, conformity) = conform_planar_surface_mesh(&mesh)?;
    let outcome = match refine_graded_exterior_mesh(&base, &config) {
        Ok((mesh, report)) => {
            json!({"status":"completed","report":report,"geometry":{"nodes_m":mesh.nodes,"triangles":mesh.triangles,"source_index":mesh.region.iter().map(|r|if let MeshRegion::DriverAperture(i)=r {Some(*i)} else {None}).collect::<Vec<_>>()}})
        }
        Err(reason) => json!({"status":"rejected","reason":reason}),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema_version":1,"source_project_sha256":format!("{:x}",Sha256::digest(project_bytes)),"policy_sha256":format!("{:x}",Sha256::digest(policy_bytes)),"config":config,"base_conformity":conformity,"input_geometry":{"nodes_m":base.nodes,"triangles":base.triangles,"source_index":base.region.iter().map(|r|if let MeshRegion::DriverAperture(i)=r {Some(*i)} else {None}).collect::<Vec<_>>()},"outcome":outcome,"scope":"Geometric refinement only; no acoustic solve or error qualification."})
        )?
    );
    Ok(())
}
