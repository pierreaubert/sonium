//! Read-only shared validation of an external complete original motor field.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::motor_field_artifact::{Artifact, MAX_MANIFEST_BYTES};
use std::{io::Read, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: motor_field_artifact MANIFEST OBJECTS_DIRECTORY".into());
    }
    let manifest = PathBuf::from(&args[0]);
    let objects = PathBuf::from(&args[1]);
    if !std::fs::symlink_metadata(&manifest)?.file_type().is_file()
        || !std::fs::symlink_metadata(&objects)?.file_type().is_dir()
    {
        return Err("Manifest and objects must be regular files/directories".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(manifest)?
        .take(MAX_MANIFEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let artifact = Artifact::decode(&bytes)?;
    artifact.validate_with(|hash| {
        let path = objects.join(hash);
        let info = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if !info.file_type().is_file() || info.len() != artifact.field_bytes {
            return Err("Original field must be a regular object of its declared size".into());
        }
        std::fs::File::open(path).map_err(|e| e.to_string())
    })?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "field_bytes":artifact.field_bytes,"field_sha256":artifact.metadata.field_sha256,
            "source_sha256":artifact.metadata.source_sha256,"mesh_nodes":artifact.metadata.mesh_nodes,
            "parameters":artifact.metadata.parameters,"algebraic_checks":artifact.metadata.algebraic_checks,
            "independent_field_material_hardware_qualification":"unassessed",
        }))?
    );
    Ok(())
}
