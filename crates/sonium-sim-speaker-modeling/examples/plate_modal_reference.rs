//! First bending eigenfrequency versus radial resolution (clamped disk).
//!
//! Tracks the FEM first mode across radial levels against the Kirchhoff
//! clamped-plate value. This isolates modal-frequency discretization
//! error — the quantity that fixed-frequency pressure criteria on a
//! resonance flank amplify — from motor/fluid coupling.
//!
//! Run: `cargo run -p sonium-sim-speaker-modeling --example plate_modal_reference`

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker_modeling::structural_reference::{
    Config, Degree, analytic_first_bending_frequency_hz, first_bending_frequency_hz,
};

const DENSITY_KG_PER_M3: f64 = 1_200.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let analytic = analytic_first_bending_frequency_hz(&Config::default(), DENSITY_KG_PER_M3);
    println!("{{");
    println!(
        "  \"scope\": \"isolated homogeneous clamped disk, FEM first bending mode vs Kirchhoff limit; not a loudspeaker qualification\","
    );
    println!("  \"analytic_f1_hz\": {analytic:.3}, \"density_kg_per_m3\": {DENSITY_KG_PER_M3},");
    println!("  \"cases\": [");
    let mut first = true;
    for degree in [Degree::P1, Degree::P2] {
        for (radial, axial) in [(6, 1), (12, 1), (24, 1), (48, 1), (24, 4), (48, 4)] {
            let config = Config {
                degree,
                radial_cells: radial,
                axial_cells: axial,
                ..Default::default()
            };
            let (frequency, iterations) = first_bending_frequency_hz(config, DENSITY_KG_PER_M3)?;
            let error_percent = 100.0 * (frequency / analytic - 1.0);
            if !first {
                println!(",");
            }
            first = false;
            print!(
                "    {{\"degree\": \"{degree:?}\", \"radial_cells\": {radial}, \"axial_cells\": {axial}, \"f1_hz\": {frequency:.3}, \"error_vs_kirchhoff_percent\": {error_percent:+.4}, \"inverse_iterations\": {iterations}}}"
            );
        }
    }
    println!();
    println!("  ]");
    println!("}}");
    Ok(())
}
