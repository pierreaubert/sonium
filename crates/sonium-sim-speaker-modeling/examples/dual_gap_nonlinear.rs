//! Export a nonlinear magnetic operating point from explicit project data.

// Rust guideline compliant 2026-10-09
use clap::Parser;
use serde::Deserialize;
use sonium_sim_speaker_modeling::dual_gap_motor::nonlinear::{Config, Material, extract};
use sonium_sim_speaker_modeling::dual_gap_motor::{Geometry, Resolution};
use std::path::PathBuf;

#[derive(Debug, Parser)]
struct Args {
    /// JSON containing geometry, resolution, material curves, DC currents and config.
    #[arg(long)]
    input: PathBuf,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    geometry: Geometry,
    resolution: Resolution,
    materials: Vec<Material>,
    bias_current_a: [f64; 2],
    config: Config,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    // Bound external project data before deserialization or FEM admission.
    const INPUT_LIMIT: u64 = 1024 * 1024;
    let file = std::fs::File::open(args.input)?;
    if file.metadata()?.len() > INPUT_LIMIT {
        return Err("Nonlinear motor input exceeds 1 MiB".into());
    }
    let input: Input = serde_json::from_reader(file)?;
    let field = extract(
        &input.geometry,
        input.resolution,
        &input.materials,
        input.bias_current_a,
        input.config,
    )?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "schema":1,
            "scope":"Declared monotone B-H static shared-field model, linear remanent magnets; differential matrix about the solved bias. Final quadrature samples must lie inside the material tables. No measured JBL identification, hysteresis, eddy currents, complete moving-geometry force or native integration qualification.",
            "field":field,
        }),
    )?;
    Ok(())
}
