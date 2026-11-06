//! Export isolated clamped-plate P1/P2 original equations and comparisons.

// Rust guideline compliant 2026-10-09

use serde_json::json;
use sonium_sim_speaker_modeling::structural_reference::{Config, Degree, solve};
use std::{error::Error, fs, io::Write, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let output = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("new output directory required")?,
    );
    // Refuse overwriting an earlier experiment, including its failed originals.
    fs::create_dir(&output)?;
    let mut cases = Vec::new();
    for degree in [Degree::P1, Degree::P2] {
        for (radial, axial) in [(6, 1), (12, 1), (24, 1), (48, 1), (24, 2), (24, 4), (48, 4)] {
            let config = Config {
                degree,
                radial_cells: radial,
                axial_cells: axial,
                ..Default::default()
            };
            let report = solve(config)?;
            let name = format!("{degree:?}-r{radial}-a{axial}.json");
            let mut file = fs::File::create_new(output.join(&name))?;
            serde_json::to_writer(&mut file, &report)?;
            file.write_all(b"\n")?;
            println!(
                "{name}: center error {:.6}%, mean error {:.6}%",
                100.0 * report.summary.center_relative_error,
                100.0 * report.summary.mean_relative_error
            );
            cases.push(json!({"file":name,"config":report.config,"summary":report.summary}));
        }
    }
    // A quadrature-only check at fixed P2 mesh, separate from degree comparison.
    let report = solve(Config {
        degree: Degree::P2,
        radial_cells: 48,
        axial_cells: 4,
        quadrature_order: 8,
        ..Default::default()
    })?;
    let mut file = fs::File::create_new(output.join("P2-r48-a4-q8.json"))?;
    serde_json::to_writer(&mut file, &report)?;
    file.write_all(b"\n")?;
    cases.push(json!({"file":"P2-r48-a4-q8.json","config":report.config,"summary":report.summary}));
    let metadata = json!({"schema_version":1,"scope":"isolated homogeneous static reference; not a loudspeaker qualification",
        "reference":"w(r)=q(a^2-r^2)^2/(64D); D=Eh^3/[12(1-nu^2)]",
        "reference_source":"https://pkel015.connect.amazon.auckland.ac.nz/SolidMechanicsBooks/Part_II/06_PlateTheory/06_PlateTheory_Complete.pdf",
        "reference_section":"6.6, equation 6.6.20; approximate thin-plate theory",
        "paper_examples_verified":[],"cases":cases});
    fs::write(
        output.join("study.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(())
}
