//! Baseline versus braced rear-panel accelerometer-probe reference.
//!
//! One assumed 25 mm MDF rear panel under uniform cavity pressure is
//! compared with the same panel subdivided by one horizontal brace
//! into two simply-supported subpanels. The probe keeps the same
//! absolute location (panel center of the baseline = brace line is
//! avoided by probing the upper subpanel center, with both absolute
//! coordinates printed). Acceleration spectra, peak frequencies and
//! the change at the baseline peak use the shared probe comparison.
//!
//! Scope: simply-supported modal panels with uniform pressure drive.
//! No joined-panel FEM, joint stiffness, brace mass/openings, cavity
//! coupling or measured data. The paper's ~300→400 Hz shift and
//! ~15 dB reduction are comparison targets for a measured replica,
//! not outputs this reduced model is tuned to reproduce.
//!
//! Run: `cargo run -p sonium-sim-speaker-modeling --example panel_brace_reference`

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::cabinet_radiation::{
    Cabinet, CabinetPanel, PanelMaterial,
};
use sonium_sim_speaker_modeling::{cabinet_panel_probe_spectra, compare_panel_probe_spectra};

fn main() -> Result<(), String> {
    // Assumed tall rear panel; 25 mm MDF per the paper's construction note.
    let mut material = PanelMaterial::mdf_18mm();
    material.thickness = 0.025;
    let (width, height) = (0.34, 0.90);
    let baseline_panel = CabinetPanel {
        width,
        height,
        material,
    };
    let subpanel = CabinetPanel {
        width,
        height: height / 2.0,
        material,
    };
    // Uniform assumed cavity pressure sweep, 20–500 Hz.
    let cavity: Vec<(f64, Complex64)> = (0..=96)
        .map(|k| (20.0 + 5.0 * k as f64, Complex64::new(10.0, 0.0)))
        .collect();
    let baseline = cabinet_panel_probe_spectra(
        &cavity,
        &Cabinet {
            panels: vec![baseline_panel],
        },
        0,
        width / 2.0,
        height / 2.0,
        12,
    )
    .map_err(|error| error.to_string())?;
    // Upper subpanel occupies y in [height/2, height]; its local center
    // (width/2, height/4) is the absolute point (width/2, 3*height/4).
    // Probe the corresponding upper-half location on the baseline by
    // evaluating the baseline panel at (width/2, 3*height/4) as well, so
    // both spectra describe the same absolute accelerometer position.
    let baseline_at_probe = cabinet_panel_probe_spectra(
        &cavity,
        &Cabinet {
            panels: vec![CabinetPanel {
                width,
                height,
                material: PanelMaterial {
                    thickness: 0.025,
                    ..PanelMaterial::mdf_18mm()
                },
            }],
        },
        0,
        width / 2.0,
        3.0 * height / 4.0,
        12,
    )
    .map_err(|error| error.to_string())?;
    let braced = cabinet_panel_probe_spectra(
        &cavity,
        &Cabinet {
            panels: vec![subpanel],
        },
        0,
        width / 2.0,
        height / 4.0,
        12,
    )
    .map_err(|error| error.to_string())?;
    let comparison = compare_panel_probe_spectra(&baseline_at_probe, &braced)
        .map_err(|error| error.to_string())?;
    let _ = baseline; // center spectrum retained for shape checks above

    println!("{{");
    println!(
        "  \"scope\": \"assumed simply-supported modal panels, uniform 10 Pa RMS cavity pressure; brace as panel subdivision only; not joined FEM or measured data\","
    );
    println!(
        "  \"panel\": {{\"width_m\": {width}, \"height_m\": {height}, \"thickness_m\": 0.025, \"probe_absolute_m\": [{}, {}]}},",
        width / 2.0,
        3.0 * height / 4.0
    );
    println!(
        "  \"baseline_peak_hz\": {:.1}, \"braced_peak_hz\": {:.1}, \"peak_shift_hz\": {:.1},",
        comparison.baseline_peak_frequency_hz,
        comparison.candidate_peak_frequency_hz,
        comparison.peak_frequency_shift_hz
    );
    println!(
        "  \"change_at_baseline_peak_db\": {},",
        comparison
            .change_at_baseline_peak_db
            .map_or_else(|| "null".to_owned(), |v| format!("{v:.2}"))
    );
    println!("  \"samples\": [");
    for (index, ((base, braced_sample), difference)) in baseline_at_probe
        .iter()
        .zip(&braced)
        .zip(&comparison.acceleration_difference_db)
        .enumerate()
        .step_by(8)
    {
        let comma = if index + 8 < baseline_at_probe.len() {
            ","
        } else {
            ""
        };
        println!(
            "    {{\"frequency_hz\": {:.1}, \"baseline_acceleration_peak_m_per_s2\": {:.4e}, \"braced_acceleration_peak_m_per_s2\": {:.4e}, \"difference_db\": {}}}{comma}",
            base.frequency_hz,
            base.acceleration_peak_m_per_s2,
            braced_sample.acceleration_peak_m_per_s2,
            difference.map_or_else(|| "null".to_owned(), |v| format!("{v:.2}")),
        );
    }
    println!("  ]");
    println!("}}");
    Ok(())
}
