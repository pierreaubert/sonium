//! Package exact completed diagnostic events and their original process receipt.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::resolved_refinement_archive::{
    Archive, MAX_ARCHIVE_BYTES, MAX_EVENTS_BYTES, MAX_RECEIPT_BYTES,
};
use std::io::{Read, Write};

fn read(path: &std::path::Path, limit: usize) -> Result<String, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("Expected a regular refinement input file".into());
    }
    let mut text = String::new();
    file.take(limit as u64 + 1).read_to_string(&mut text)?;
    if text.len() > limit {
        return Err("Refinement input exceeds its byte bound".into());
    }
    Ok(text)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: pack_resolved_refinement EVENTS.jsonl RECEIPT.json NEW_ARCHIVE.json".into(),
        );
    }
    let archive = Archive::from_run(
        read(std::path::Path::new(&args[0]), MAX_EVENTS_BYTES)?,
        read(std::path::Path::new(&args[1]), MAX_RECEIPT_BYTES)?,
    )?;
    let bytes = serde_json::to_vec_pretty(&archive)?;
    if bytes.len() > MAX_ARCHIVE_BYTES {
        return Err("Encoded refinement archive exceeds its byte bound".into());
    }
    let destination = std::path::Path::new(&args[2]);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(destination);
        return Err(error.into());
    }
    Ok(())
}
