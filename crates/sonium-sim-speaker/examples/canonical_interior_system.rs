//! Export coupled canonical cavity fields and passive-network switch responses.

// Rust guideline compliant 2026-02-21

use serde_json::json;
use sonium_sim_speaker::{
    canonical_interior_mesh::CanonicalInteriorMeshConfig,
    interior_system::PreparedCanonicalInteriors,
};
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: canonical_interior_system PROJECT_JSON".into());
    }
    let document = ProjectDocument::decode(&std::fs::read_to_string(&args[0])?)?;
    let studies: Vec<_> = document
        .studies
        .iter()
        .filter(|s| s.study.enabled && matches!(s.inputs, Some(StudyInputs::PassiveSystem { .. })))
        .collect();
    if studies.is_empty() || studies.len() > 15 {
        return Err("bounded reference requires 1..=15 passive studies".into());
    }
    let config = CanonicalInteriorMeshConfig::default();
    let prepared = PreparedCanonicalInteriors::build(&document, &studies[0].study.id, config)?;
    let results: Vec<_> = studies
        .iter()
        .map(|s| {
            prepared
                .evaluate(&document, &s.study.id, None)
                .map(|result| json!({"study_id":s.study.id,"result":result}))
        })
        .collect::<Result<_, _>>()?;
    let meshes:Vec<_>=prepared.meshes().iter().map(|m|json!({"chamber_id":m.chamber_id,"sources":m.sources,
        "geometry_fingerprint":m.interior.geometry_fingerprint,"diagnostics":m.diagnostics,
        "nodes_m":m.interior.mesh.nodes.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>(),
        "tetrahedra":m.interior.mesh.elements.iter().map(|e|&e.nodes).collect::<Vec<_>>(),
        "boundary_faces":m.interior.mesh.boundaries.iter().map(|f|json!({"nodes":f.nodes,"marker":f.marker})).collect::<Vec<_>>(),
        "patches":m.interior.patches})).collect();
    println!(
        "{}",
        serde_json::to_string(
            &json!({"schema_version":1,"project":document,"config":config,"meshes":meshes,"results":results,
        "scope":"Bounded lossless rear-fluid FEM feedback with complete bores, cold passive circuit and independent baffled-piston exterior self loads. Not mesh-converged, monolithic pole-robust, full exterior mutual feedback, native field integration or measured-speaker qualification."})
        )?
    );
    Ok(())
}
