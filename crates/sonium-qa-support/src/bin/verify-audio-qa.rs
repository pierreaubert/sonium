//! Require executed comparison records for every validation-manifest case.

// Rust guideline compliant 2026-02-21
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: verify-audio-qa <test-log>")?;
    let log = std::fs::read_to_string(path)?;
    let count = sonium_qa_support::wolfram_audio::verify_result_records(
        &log,
        include_str!("../../../sonium-qa/validation-manifest-audio.toml"),
    )?;
    println!("Verified {count} executed comparisons against the validation manifest");
    Ok(())
}
