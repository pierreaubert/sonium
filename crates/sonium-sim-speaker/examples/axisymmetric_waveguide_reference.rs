//! Execute a bounded resolved guide/phase-plug component reference from immutable JSON.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker::waveguide_acoustics::AxisymmetricGuideStudy;
use std::{io::Read, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: axisymmetric_waveguide_reference STUDY_JSON".into());
    }
    let path = PathBuf::from(&args[0]);
    let meta = std::fs::symlink_metadata(&path)?;
    if !meta.file_type().is_file() || meta.len() > 1024 * 1024 {
        return Err("Guide study must be a regular JSON file within 1 MiB".into());
    }
    let mut raw = vec![];
    std::fs::File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > 1024 * 1024 {
        return Err("Guide study exceeds 1 MiB".into());
    }
    let study: AxisymmetricGuideStudy = serde_json::from_slice(&raw)?;
    let result = study.solve()?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"schema_version":1,"input_sha256":format!("{:x}",Sha256::digest(&raw)),"input_json":std::str::from_utf8(&raw)?,"result":result})
        )?
    );
    Ok(())
}
