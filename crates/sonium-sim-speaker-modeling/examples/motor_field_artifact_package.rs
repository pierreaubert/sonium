//! Produce a complete motor-field object package without an inline field string.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{document::ProjectDocument, report_bundle::MAX_REPORT_INPUT_BYTES};
use std::{
    io::{BufWriter, Read, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: motor_field_artifact_package PROJECT STUDY EXISTING_PARENT_DIRECTORY".into(),
        );
    }
    let project = PathBuf::from(&args[0]);
    let study = args[1].to_str().ok_or("Study identity must be UTF-8")?;
    let parent = PathBuf::from(&args[2]).canonicalize()?;
    if !parent.is_dir() {
        return Err("Package parent must be a directory".into());
    }
    let mut input = Vec::new();
    std::fs::File::open(project)?
        .take(MAX_REPORT_INPUT_BYTES as u64 + 1)
        .read_to_end(&mut input)?;
    if input.len() > MAX_REPORT_INPUT_BYTES {
        return Err("Scientific input exceeds its existing byte budget".into());
    }
    let document = ProjectDocument::decode(std::str::from_utf8(&input)?)?;
    let folder = tempfile::Builder::new()
        .prefix("speaker-motor-field-")
        .tempdir_in(&parent)?;
    let objects = folder.path().join("objects");
    std::fs::create_dir(&objects)?;
    let mut temporary = tempfile::NamedTempFile::new_in(&objects)?;
    let artifact = {
        let mut writer = BufWriter::with_capacity(
            sonium_speaker_contract::motor_field_artifact::IO_CHUNK_BYTES,
            temporary.as_file_mut(),
        );
        sonium_sim_speaker_modeling::motor_field::execute_to_writer(&document, study, &mut writer)?
    };
    temporary.as_file().sync_all()?;
    let field_path = objects.join(&artifact.metadata.field_sha256);
    temporary.persist_noclobber(&field_path)?;
    artifact.validate_with(|_| std::fs::File::open(&field_path).map_err(|e| e.to_string()))?;
    let mut snapshot = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(folder.path().join("input.snapshot"))?;
    snapshot.write_all(&input)?;
    snapshot.sync_all()?;
    let receipt = serde_json::json!({"study_id":study,"input_sha256":format!("{:x}",Sha256::digest(&input)),
        "scope":"Complete original field package from actual canonical adapter. No native/job-service consumer or physical qualification claim."});
    let mut note = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(folder.path().join("receipt.json"))?;
    serde_json::to_writer_pretty(&mut note, &receipt)?;
    note.sync_all()?;
    // The manifest is the reader entry point and commits only after full replay.
    let mut manifest = tempfile::NamedTempFile::new_in(folder.path())?;
    // The manifest budget applies to encoded bytes. Keep the compact encoding
    // checked by Artifact::new; pretty-printing the display arrays exceeds it.
    serde_json::to_writer(&mut manifest, &artifact)?;
    manifest.as_file().sync_all()?;
    manifest.persist_noclobber(folder.path().join("motor-field.json"))?;
    let retained = folder.keep();
    println!("{}", retained.display());
    Ok(())
}
