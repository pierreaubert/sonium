//! Paired straight versus flared port outlet-velocity reference.
//!
//! Two identical ports share one box compliance in parallel. The Tier-0
//! duct solve supplies each port's distributed branch impedance under
//! unit box pressure; the shared box pressure follows from an assumed
//! flat diaphragm volume flow through the parallel admittance
//! `p = Q_d / (i·ω·C + 2/Z_port)`. Per-port outlet flows then feed the
//! outlet-average velocity diagnostics (RMS/peak, Mach, displacement,
//! cutoff margin). The flared candidate's length is bisected so both
//! families share the same paired Helmholtz tuning (single-port tuning
//! evaluated at half box volume per port).
//!
//! Scope: Tier-0 plane-wave screening with full radiation-impedance
//! termination. Assumed geometry and drive; the spline flare is not the
//! paper's 32 mm circular flare, and no separation, noise or levelled
//! nonlinear claim follows. Velocity magnitudes scale linearly with
//! the assumed diaphragm flow in this tier.
//!
//! Run: `cargo run -p sonium-sim-speaker-modeling --example paired_port_reference`

// Rust guideline compliant 2026-02-21

use std::f64::consts::{PI, TAU};

use num_complex::Complex64;
use sonium_sim_speaker_modeling::AcousticMedium;
use sonium_sim_speaker_modeling::port_flow::duct1d::{
    Duct1dConfig, solve_duct_1d, tuning_frequency_hz,
};
use sonium_sim_speaker_modeling::port_flow::outlet_velocity::{
    paired_outlet_velocities, worst_outlet_velocity,
};
use sonium_sim_speaker_modeling::port_flow::profile::{ProfileOptions, SplinePortProfile};

const BORE_RADIUS_M: f64 = 0.030;
const THROAT_RADIUS_M: f64 = 0.025;
const STRAIGHT_LENGTH_M: f64 = 0.25;
const BOX_VOLUME_M3: f64 = 0.080;
const DIAPHRAGM_FLOW_RMS: f64 = 0.02;

fn paired_tuning_hz(profile: &SplinePortProfile, medium: AcousticMedium) -> Result<f64, String> {
    // Two identical branches in parallel halve the effective inertance,
    // equivalent to one port on half the box volume.
    let config = Duct1dConfig {
        n_segments: 128,
        thermoviscous: false,
        box_volume_m3: BOX_VOLUME_M3 / 2.0,
    };
    tuning_frequency_hz(profile, medium, &config).map_err(|error| error.to_string())
}

fn flared_profile(length_m: f64) -> Result<SplinePortProfile, String> {
    SplinePortProfile::from_normalized_flared(
        7,
        length_m,
        BORE_RADIUS_M,
        THROAT_RADIUS_M,
        0.055,
        &[-2.5, -1.0, 0.0, 0.0, 0.0, -1.0, -2.5],
        ProfileOptions::default(),
    )
    .map_err(|error| error.to_string())
}

fn outlet_curves(
    label: &str,
    profile: &SplinePortProfile,
    medium: AcousticMedium,
    frequencies: &[f64],
) -> Result<(), String> {
    let config = Duct1dConfig {
        n_segments: 128,
        thermoviscous: true,
        box_volume_m3: BOX_VOLUME_M3,
    };
    let compliance =
        BOX_VOLUME_M3 / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));
    let mut flows: Vec<Complex64> = Vec::with_capacity(frequencies.len());
    for &frequency in frequencies {
        let point = solve_duct_1d(profile, medium, frequency, &config)
            .map_err(|error| error.to_string())?;
        let omega = TAU * frequency;
        let admittance =
            Complex64::new(0.0, omega * compliance) + 2.0 / point.port_impedance_pa_s_per_m3;
        let box_pressure = Complex64::new(DIAPHRAGM_FLOW_RMS, 0.0) / admittance;
        // Unit-drive outlet flow scales linearly with box pressure here.
        flows.push(point.outlet_volume_velocity_rms_m3_per_s * box_pressure);
    }
    let mouth_radius = *profile
        .radii()
        .last()
        .ok_or("profile has no mouth radius")?;
    let mouth_area = PI * mouth_radius * mouth_radius;
    let ports = paired_outlet_velocities(
        frequencies,
        &[flows.clone(), flows],
        &[mouth_area, mouth_area],
        medium,
    )
    .map_err(|error| error.to_string())?;
    let (_, worst) = worst_outlet_velocity(&ports).ok_or("empty outlet curves")?;
    println!(
        "  \"{label}\": {{\"paired_tuning_hz\": {:.2}, \"mouth_radius_mm\": {:.1}, \"worst_peak_velocity_m_per_s\": {:.3}, \"worst_frequency_hz\": {:.1}, \"worst_mach_peak\": {:.4}, \"worst_displacement_over_radius\": {:.3}, \"min_plane_wave_margin\": {:.1}}}",
        paired_tuning_hz(profile, medium)?,
        mouth_radius * 1000.0,
        worst.average_velocity_peak_m_per_s,
        worst.frequency_hz,
        worst.mach_peak,
        worst.displacement_over_radius,
        ports[0]
            .iter()
            .map(|point| point.plane_wave_margin)
            .fold(f64::INFINITY, f64::min),
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let medium = AcousticMedium::standard_air();
    let straight = SplinePortProfile::straight(
        7,
        STRAIGHT_LENGTH_M,
        BORE_RADIUS_M,
        THROAT_RADIUS_M,
        ProfileOptions::default(),
    )
    .map_err(|error| error.to_string())?;
    let target_tuning = paired_tuning_hz(&straight, medium)?;
    // Bisect flared length for the same paired tuning (longer = lower).
    let (mut low, mut high) = (0.05, 0.60);
    for _ in 0..40 {
        let mid = 0.5 * (low + high);
        let tuning = paired_tuning_hz(&flared_profile(mid)?, medium)?;
        if tuning > target_tuning {
            low = mid;
        } else {
            high = mid;
        }
    }
    let flared = flared_profile(0.5 * (low + high))?;
    let frequencies: Vec<f64> = (0..=19).map(|k| 25.0 + 5.0 * k as f64).collect();

    println!("{{");
    println!(
        "  \"scope\": \"Tier-0 paired-port screening, assumed geometry/drive, tuning-matched spline flare (not 32 mm circular flare); no separation/noise/nonlinear claim\","
    );
    println!(
        "  \"drive\": {{\"diaphragm_flow_rms_m3_per_s\": {DIAPHRAGM_FLOW_RMS}, \"box_volume_m3\": {BOX_VOLUME_M3}}},"
    );
    outlet_curves("straight_paired", &straight, medium, &frequencies)?;
    print!(",");
    println!();
    outlet_curves("flared_paired", &flared, medium, &frequencies)?;
    println!();
    println!("}}");
    Ok(())
}
