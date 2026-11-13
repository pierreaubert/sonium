//! Phase B6 probe: one speaker design iteration, dense vs compressed.
//!
//! Runs the bundled two-way model at a single frequency under the
//! default solver strategy (dense LU / dense iterative below the
//! H-matrix threshold) and under a forced H-matrix strategy, and
//! reports wall time, peak RSS, and field agreement. This is the
//! speaker-specific crossover evidence for the strategy thresholds:
//! the BEM-crate crossover was measured at ACA tolerance 1e-6,
//! while the speaker loop uses 1e-8, so its thresholds must be
//! justified on this assembly path, not transplanted.
//!
//! Run optimised:
//! `cargo run --release -p sonium-sim-speaker --example phase_b_speaker_iteration -- [frequency_hz] [aca_tolerance]`

// Rust guideline compliant 2026-02-21
use std::time::Instant;

use sonium_sim_speaker::SolverConfig;
use sonium_sim_speaker::mlg_loader::load_model;
use sonium_sim_speaker::simulation::try_run_simulation_with_config;

fn process_peak_rss_kib() -> Option<usize> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frequency: f64 = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_000.0);
    let aca_tolerance: f64 = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(SolverConfig::default().hmatrix_aca_tolerance);
    if !aca_tolerance.is_finite() || aca_tolerance <= 0.0 || aca_tolerance >= 1.0 {
        return Err("ACA tolerance must be finite and between zero and one".into());
    }
    let mut model = load_model(include_str!("two_way_speaker.mlg"), "two_way_speaker.mlg")?;
    model.simulation.freq_start = frequency;
    model.simulation.freq_end = frequency;
    model.simulation.freq_points = 1;
    model.simulation.max_mesh_frequency = Some(frequency);
    let front = model.baffle_center()[2];
    let points: Vec<[f64; 3]> = (-3..=3)
        .map(|angle| {
            let angle = (angle as f64 * 15.0).to_radians();
            [angle.sin(), 0.0, front + angle.cos()]
        })
        .collect();

    let start = Instant::now();
    let reference = try_run_simulation_with_config(&model, &points, &SolverConfig::default())?;
    let dense_s = start.elapsed().as_secs_f64();
    println!(
        "default strategy:  {dense_s:.2}s  frequencies={} peak_rss_kib={:?}",
        reference.frequencies.len(),
        process_peak_rss_kib()
    );

    // Force the compressed strategy at every size: direct LU for
    // nothing, H-matrix above one DOF.
    let compressed = SolverConfig {
        direct_threshold: 0,
        hmatrix_threshold: 1,
        hmatrix_aca_tolerance: aca_tolerance,
        ..SolverConfig::default()
    };
    let start = Instant::now();
    let result = try_run_simulation_with_config(&model, &points, &compressed)?;
    let hmatrix_s = start.elapsed().as_secs_f64();

    let scale = reference
        .complex_pressure
        .as_slice()
        .iter()
        .map(|p| p.norm())
        .fold(0.0_f64, f64::max);
    let max_relative_error = result
        .complex_pressure
        .as_slice()
        .iter()
        .zip(reference.complex_pressure.as_slice())
        .map(|(p, r)| (p - r).norm() / r.norm().max(scale * 1e-6).max(1e-30))
        .fold(0.0, f64::max);
    println!(
        "forced H-matrix:   {hmatrix_s:.2}s  ACA tolerance={aca_tolerance:.1e} max_relative_field_error={max_relative_error:.3e} peak_rss_kib={:?}",
        process_peak_rss_kib()
    );
    let timings = result
        .provenance
        .timings
        .ok_or("CPU speaker sweep did not report setup timing")?;
    let setup_build_seconds =
        timings.operator_build_seconds + timings.hmatrix_preconditioner_build_seconds;
    println!(
        "H-matrix setup: operator={:.3}s preconditioner={:.3}s lower-bound share={:.2}%",
        timings.operator_build_seconds,
        timings.hmatrix_preconditioner_build_seconds,
        100.0 * setup_build_seconds / hmatrix_s
    );
    if !max_relative_error.is_finite() || max_relative_error > 1.0e-6 {
        return Err("forced H-matrix field parity exceeded 1e-6".into());
    }
    if !setup_build_seconds.is_finite()
        || timings.operator_build_seconds <= 0.0
        || timings.hmatrix_preconditioner_build_seconds <= 0.0
        || setup_build_seconds > hmatrix_s
    {
        return Err("H-matrix setup timing record is invalid".into());
    }
    println!("ratio hmatrix/default: {:.3}", hmatrix_s / dense_s);
    Ok(())
}
