//! Offline QA replay of a content-addressed cohort archive; no worker or solve.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::motor_cohort_archive::{MAX_MANIFEST_BYTES, Manifest};
use std::{fs::File, io::Read, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let manifest_path = args
        .next()
        .map(PathBuf::from)
        .ok_or("Usage: motor_cohort_archive MANIFEST OBJECT_DIRECTORY")?;
    let objects = args
        .next()
        .map(PathBuf::from)
        .ok_or("Object directory missing")?;
    if args.next().is_some() {
        return Err("Unexpected argument".into());
    }
    let mut bytes = Vec::new();
    File::open(manifest_path)?
        .take(MAX_MANIFEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let manifest = Manifest::decode(&bytes)?;
    let validated = manifest.validate_with(|reference| {
        // The library checks lowercase SHA-256 syntax before invoking this closure.
        File::open(objects.join(&reference.sha256))
            .map(|file| Box::new(file) as Box<dyn Read>)
            .map_err(|_| "Original cohort object unavailable".into())
    })?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &validated.assessment)?;
    println!();
    Ok(())
}
