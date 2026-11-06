//! Headless paper-style report from a saved typed radiation result.
//!
//! Applies the shared response-metric definitions (energy-average
//! sensitivity, 1/48-octave energy smoothing, interpolated −6 dB
//! cutoffs, sampled impedance minima, linearity extrema) to a saved
//! [`PassiveRadiationResult`] and prints Markdown. Every paper
//! reference band that the saved grid cannot support is reported as
//! unavailable with its reason; available-band substitutes are labelled
//! non-paper. Switch-state coverage and beamwidth support are computed
//! from the saved data, never assumed.
//!
//! Usage: `cargo run -p sonium-sim-speaker --example paper_report_reference -- [result.json]`
//! Defaults to the retained switch-sweep result in the outer worktree.

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker::response_metrics::{
    CutoffSide, cutoff_frequency_hz, fractional_octave_smooth_db, impedance_minimum,
    linearity_extrema_db, reference_band_sensitivity_db,
};
use sonium_speaker_contract::radiation_result::PassiveRadiationResult;
use sonium_speaker_contract::switch_result::PassiveSwitchOutcome;

fn fmt_option(value: Option<f64>, digits: usize) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |v| format!("{v:.digits$}"))
}

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../reference/speaker/validation/switch-sweep.result.json"
        )
        .to_owned()
    });
    let bytes = std::fs::read(&path).map_err(|error| format!("read {path}: {error}"))?;
    let result: PassiveRadiationResult =
        serde_json::from_slice(&bytes).map_err(|error| format!("parse {path}: {error}"))?;
    let frequencies = &result.frequencies_hz;
    let on_axis = &result.spinorama.on_axis_db;
    if frequencies.is_empty() || frequencies.len() != on_axis.len() {
        return Err("saved result has mismatched frequency/on-axis axes".into());
    }
    let (f_min, f_max) = (frequencies[0], frequencies[frequencies.len() - 1]);

    println!("# Paper-style report (headless, saved-result metrics)");
    println!();
    println!("- Source: `{path}`");
    println!("- Model: {}", result.model);
    println!(
        "- Receivers: physical {:.2} m, reported {:.2} m; frequencies {:.1}–{:.1} Hz ({} points)",
        result.observation_distance_m,
        result.reported_distance_m,
        f_min,
        f_max,
        frequencies.len()
    );
    println!(
        "- Flow/superposition checks: max volume-flow rel. error {:.3e}; superposition {}",
        result.maximum_volume_flow_relative_error,
        result
            .maximum_superposition_relative_error
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v:.3e}"))
    );
    println!();

    println!("## Sensitivity and bandwidth");
    println!();
    // Paper reference band for sensitivity/linearity: 300 Hz–3 kHz average,
    // linearity evaluated 50 Hz–14 kHz. Report support honestly.
    match reference_band_sensitivity_db(frequencies, on_axis, 300.0, 3_000.0) {
        Ok(value) => {
            println!("- Paper-band sensitivity (300 Hz–3 kHz energy average): {value:.2} dB")
        }
        Err(reason) => {
            println!("- Paper-band sensitivity (300 Hz–3 kHz): unavailable ({reason})")
        }
    }
    let available_sensitivity = reference_band_sensitivity_db(frequencies, on_axis, f_min, f_max)?;
    println!(
        "- Available-band energy average ({f_min:.1}–{f_max:.1} Hz, non-paper substitute): {available_sensitivity:.2} dB"
    );
    let low_cutoff = cutoff_frequency_hz(
        frequencies,
        on_axis,
        f_min,
        f_max,
        available_sensitivity,
        6.0,
        CutoffSide::Low,
    )?;
    let high_cutoff = cutoff_frequency_hz(
        frequencies,
        on_axis,
        f_min,
        f_max,
        available_sensitivity,
        6.0,
        CutoffSide::High,
    )?;
    println!(
        "- −6 dB cutoffs vs available-band average: low {} Hz, high {} Hz (grid-limited; paper neutral bandwidth needs 32 Hz–22 kHz coverage)",
        fmt_option(low_cutoff, 1),
        fmt_option(high_cutoff, 1)
    );
    match linearity_extrema_db(frequencies, on_axis, 50.0, 14_000.0, available_sensitivity) {
        Ok((low, high)) => println!(
            "- Linearity extrema in 50 Hz–14 kHz window vs available-band average: {low:+.2}/{high:+.2} dB (only saved samples in window count)"
        ),
        Err(reason) => println!("- Linearity extrema: unavailable ({reason})"),
    }
    // 1/48-octave display smoothing of on-axis magnitudes derived from dB.
    let magnitudes: Vec<f64> = on_axis
        .iter()
        .map(|level| 20e-6 * 10.0f64.powf(level / 20.0))
        .collect();
    let smoothed = fractional_octave_smooth_db(frequencies, &magnitudes, 48, 20e-6)?;
    print!("- On-axis (unsmoothed → 1/48-oct smoothed) dB:");
    for ((frequency, raw), smooth) in frequencies.iter().zip(on_axis).zip(&smoothed) {
        print!(" {frequency:.0} Hz: {raw:.2} → {};", fmt_option(*smooth, 2));
    }
    println!();
    println!();

    println!("## Terminal impedance");
    println!();
    let impedances: Vec<[f64; 2]> = result
        .network
        .points
        .iter()
        .map(|point| point.impedance_ohm)
        .collect();
    let network_frequencies: Vec<f64> = result
        .network
        .points
        .iter()
        .map(|point| point.frequency_hz)
        .collect();
    let (min_frequency, min_magnitude, min_phase) =
        impedance_minimum(&network_frequencies, &impedances)?;
    println!(
        "- Selected-state sampled minimum: {min_magnitude:.3} Ω at {min_frequency:.1} Hz (phase {min_phase:.1}°); paper reports 2.95 Ω at 5.8 kHz — outside this grid"
    );
    println!();

    println!("## Switch states and beamwidth");
    println!();
    match &result.switch_sweep {
        Some(sweep) => {
            let completed = sweep
                .states
                .iter()
                .filter(|state| matches!(state.outcome, PassiveSwitchOutcome::Completed { .. }))
                .count();
            println!(
                "- Switch states saved: {} ({} completed, {} failed); paper needs all 15 evaluated",
                sweep.states.len(),
                completed,
                sweep.states.len() - completed
            );
            for state in &sweep.states {
                let label: Vec<String> = state
                    .settings
                    .iter()
                    .map(|setting| format!("{}={}", setting.control_id, setting.position_id))
                    .collect();
                match &state.outcome {
                    PassiveSwitchOutcome::Completed { network, .. } => {
                        let state_frequencies: Vec<f64> =
                            network.points.iter().map(|p| p.frequency_hz).collect();
                        let state_impedances: Vec<[f64; 2]> =
                            network.points.iter().map(|p| p.impedance_ohm).collect();
                        match impedance_minimum(&state_frequencies, &state_impedances) {
                            Ok((frequency, magnitude, _)) => println!(
                                "  - {}: sampled |Z|min {magnitude:.3} Ω at {frequency:.1} Hz",
                                label.join(", ")
                            ),
                            Err(reason) => {
                                println!(
                                    "  - {}: impedance unavailable ({reason})",
                                    label.join(", ")
                                )
                            }
                        }
                    }
                    PassiveSwitchOutcome::Failed { reason } => {
                        println!("  - {}: FAILED ({reason})", label.join(", "))
                    }
                }
            }
        }
        None => println!("- Switch states saved: none (single-state result)"),
    }
    let beamwidth_summary: Vec<String> = result
        .horizontal_beamwidth_degrees
        .iter()
        .map(|value| fmt_option(*value, 1))
        .collect();
    println!(
        "- Saved horizontal beamwidths (deg): [{}] — 360/unavailable means no −6 dB crossing on the saved grid (omnidirectional bass), not qualified coverage",
        beamwidth_summary.join(", ")
    );
    println!();
    println!("## Support verdict");
    println!();
    println!(
        "- This result supports bass-band on-axis/spinorama/impedance inspection only. Full-band sensitivity, bandwidth, HF switch tilt, beamwidth-vs-frequency, distortion, compression and specification extraction remain unsupported by this grid and model."
    );
    for assumption in result.assumptions.iter().take(3) {
        println!("- Saved assumption: {assumption}");
    }
    Ok(())
}
