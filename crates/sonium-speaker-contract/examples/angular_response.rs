//! Export the same unclipped normalized maps consumed by native Workbench.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    angular_response::{AngularPlane, NormalizedDirectivity},
    radiation_result::PassiveRadiationResult,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: angular_response RESULT_JSON")?;
    let bytes = std::fs::read(path)?;
    let result: PassiveRadiationResult = serde_json::from_slice(&bytes)?;
    let maps = [
        NormalizedDirectivity::from_result(&result, AngularPlane::Horizontal)?,
        NormalizedDirectivity::from_result(&result, AngularPlane::Vertical)?,
    ];
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version":1,
            "input_sha256":format!("{:x}",Sha256::digest(&bytes)),
            "implementation_sha256":format!("{:x}",Sha256::digest(include_bytes!("../src/angular_response.rs"))),
            "maps":maps,
            "saved_horizontal_beamwidth_degrees":result.horizontal_beamwidth_degrees,
            "scope":"Unclipped normalized saved fields; zero pressure and unavailable reference remain explicit. No new solve or mesh/angle/full-band qualification."
        }))?
    );
    Ok(())
}
