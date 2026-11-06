//! Original whole-speaker CLI backed by the shared native pipeline.

// Rust guideline compliant 2026-10-09

fn main() {
    if let Err(error) = sonium_sim_speaker_modeling::whole_speaker::execute(
        std::env::args().skip(1).collect(),
        None,
    ) {
        eprintln!("FAILED: {error}");
        std::process::exit(1);
    }
}
