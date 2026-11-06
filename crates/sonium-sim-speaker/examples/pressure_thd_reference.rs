//! End-to-end receiver-pressure THD reference on assumed inputs.
//!
//! Chain: nonlinear lumped driver (existing time-domain transducer with
//! `Bl(x)` roll-off) → steady-state velocity record → complex RMS
//! harmonic phasors → per-harmonic infinite-baffle piston far-field
//! transfer at `k·f0` → coherent receiver H1–H5/THD. Mechanical
//! (velocity) THD is printed beside pressure THD to keep the two
//! observables distinct.
//!
//! Scope limits, printed with the results: one assumed rigid piston in
//! an infinite baffle (2π), on-axis at 1 m, free-air lumped mechanics
//! with no enclosure, crossover, port, breakup or thermal model. Drive
//! voltages are sine peaks as supplied to the transducer. This is a
//! capability reference for the paper's distortion-measurement shape,
//! not an L150 prediction or a levelled 86/96 dB operating-point study.
//!
//! Run: `cargo run -p sonium-sim-speaker --example pressure_thd_reference`

// Rust guideline compliant 2026-02-21

use std::f64::consts::PI;

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::time_domain::{
    LumpedTransducerConfig, simulate_lumped_transducer,
};
use sonium_fem::physics::coupled::lumped_circuit::VoiceCoilParams;
use sonium_sim_speaker::pressure_distortion::{
    extract_rms_harmonic_phasors, receiver_pressure_distortion,
};
use sonium_sim_speaker_modeling::{AcousticMedium, baffled_piston_far_field_pressure};

const FUNDAMENTAL_HZ: f64 = 80.0;
const MAX_ORDER: usize = 5;
const BANDWIDTH_HZ: f64 = 20_000.0;
const PISTON_RADIUS_M: f64 = 0.065;
const DISTANCE_M: f64 = 1.0;
const SAMPLES_PER_PERIOD: usize = 200;
const SETTLE_PERIODS: usize = 15;
const MEASURE_PERIODS: usize = 10;

fn velocity_record(voltage_peak_v: f64) -> (Vec<f64>, f64) {
    let omega = 2.0 * PI * FUNDAMENTAL_HZ;
    let dt = 1.0 / (FUNDAMENTAL_HZ * SAMPLES_PER_PERIOD as f64);
    let total_steps = (SETTLE_PERIODS + MEASURE_PERIODS) * SAMPLES_PER_PERIOD;
    let bl0 = 5.0;
    let x_max = 0.005;
    let config = LumpedTransducerConfig {
        mms: 0.015,
        rms: 1.0,
        kms: 2400.0,
        voice_coil: VoiceCoilParams::nonlinear(
            6.0,
            move |x| bl0 * (1.0 - (x / x_max).powi(2)).max(0.1),
            |_x| 0.5e-3,
            |_x| 0.0,
        ),
        compliance_force_fn: None,
        voltage_fn: Box::new(move |t| voltage_peak_v * (omega * t).sin()),
        beta: 0.25,
        gamma: 0.5,
        dt,
        num_steps: total_steps,
    };
    let result = simulate_lumped_transducer(&config);
    let measure = MEASURE_PERIODS * SAMPLES_PER_PERIOD;
    let record = result.velocity[result.velocity.len() - measure..].to_vec();
    (record, dt)
}

fn main() -> Result<(), String> {
    let medium = AcousticMedium::standard_air();
    let area = PI * PISTON_RADIUS_M * PISTON_RADIUS_M;
    // Transfer per unit RMS volume velocity: evaluate the linear piston
    // far field at the surface velocity that produces Q = 1 m^3/s.
    let mut transfers: Vec<Option<[f64; 2]>> = Vec::with_capacity(MAX_ORDER);
    for order in 1..=MAX_ORDER {
        let pressure = baffled_piston_far_field_pressure(
            PISTON_RADIUS_M,
            FUNDAMENTAL_HZ * order as f64,
            Complex64::new(1.0 / area, 0.0),
            DISTANCE_M,
            0.0,
            medium,
        )
        .map_err(|error| error.to_string())?;
        transfers.push(Some([pressure.re, pressure.im]));
    }

    println!("{{");
    println!(
        "  \"scope\": \"assumed rigid piston, infinite baffle (2pi), on-axis 1 m, free-air lumped mechanics; not an L150 prediction\","
    );
    println!("  \"fundamental_hz\": {FUNDAMENTAL_HZ}, \"bandwidth_hz\": {BANDWIDTH_HZ},");
    println!("  \"levels\": [");
    let voltages = [0.5, 2.0, 8.0];
    for (index, &voltage_peak) in voltages.iter().enumerate() {
        let (record, dt) = velocity_record(voltage_peak);
        let velocity_phasors =
            extract_rms_harmonic_phasors(&record, dt, FUNDAMENTAL_HZ, MAX_ORDER)?;
        let flows: Vec<Option<[f64; 2]>> = velocity_phasors
            .iter()
            .map(|phasor| phasor.map(|[re, im]| [re * area, im * area]))
            .collect();
        let point = receiver_pressure_distortion(
            FUNDAMENTAL_HZ,
            BANDWIDTH_HZ,
            MAX_ORDER,
            &[flows],
            &[transfers.clone()],
        )?;
        // Velocity-magnitude THD for contrast (different observable).
        let magnitudes: Vec<f64> = velocity_phasors
            .iter()
            .map(|phasor| phasor.map_or(0.0, |[re, im]| re.hypot(im)))
            .collect();
        let velocity_thd =
            (magnitudes[1..].iter().map(|m| m * m).sum::<f64>()).sqrt() / magnitudes[0];
        let fundamental_pa = point.receiver_pressure_rms_pa[0]
            .map(|[re, im]| re.hypot(im))
            .unwrap_or(0.0);
        let spl_db = 20.0 * (fundamental_pa / 20e-6).log10();
        let harmonics: Vec<String> = point
            .harmonic_db_re_fundamental
            .iter()
            .skip(1)
            .map(|value| match value {
                Some(db) => format!("{db:.2}"),
                None => "null".to_owned(),
            })
            .collect();
        let comma = if index + 1 < voltages.len() { "," } else { "" };
        println!(
            "    {{\"voltage_peak_v\": {voltage_peak}, \"fundamental_spl_db_at_1m\": {spl_db:.2}, \
             \"pressure_thd_percent\": {:.4}, \"thd_complete\": {}, \
             \"harmonic_db_re_h1\": [{}], \"velocity_thd_percent\": {:.4}}}{comma}",
            point.thd_percent,
            point.thd_complete,
            harmonics.join(", "),
            100.0 * velocity_thd,
        );
    }
    println!("  ]");
    println!("}}");
    Ok(())
}
