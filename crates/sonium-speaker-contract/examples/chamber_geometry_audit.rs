//! Validate a canonical project and export its explicit chamber volume audit.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    chamber_geometry::audit_chamber_geometry, document::ProjectDocument,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: chamber_geometry_audit PROJECT_JSON".into());
    }
    let raw = std::fs::read(&args[0])?;
    let document = ProjectDocument::decode(std::str::from_utf8(&raw)?)?;
    let reports = audit_chamber_geometry(&document.product)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version":1,"project_sha256":format!("{:x}",Sha256::digest(&raw)),
            "project":document,"chambers":reports,
            "scope":"Analytic geometry and volume accounting only. No meshing, connectivity, resolved cavity/neck solve, hardware or measured-speaker qualification."
        }))?
    );
    Ok(())
}
