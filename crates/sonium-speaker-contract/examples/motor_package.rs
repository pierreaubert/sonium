//! Read-only replay of a portable full-field motor package.

// Rust guideline compliant 2026-10-09

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: motor_package ARCHIVE.sonium".into());
    }
    let path = std::path::Path::new(&args[0]);
    if !std::fs::symlink_metadata(path)?.file_type().is_file() {
        return Err("Motor package must be a regular file".into());
    }
    let opened = sonium_speaker_contract::motor_package::open(&mut std::fs::File::open(path)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "job_id": opened.header.job_id, "study_id": opened.header.study_id,
            "field_offset": opened.field_offset, "package_bytes": opened.total_bytes,
            "field_bytes": opened.artifact.field_bytes,
            "field_sha256": opened.artifact.metadata.field_sha256,
            "parameters": opened.artifact.metadata.parameters,
            "independent_field_material_hardware_qualification": "unassessed"
        }))?
    );
    Ok(())
}
