//! Level-controlled receiver-pressure distortion and compression reference.
//!
//! For each fundamental, the drive voltage is iterated (solve, measure
//! fundamental SPL, rescale, re-solve) until the achieved fundamental
//! level at the receiver matches each target within tolerance or the
//! voltage cap/iteration budget is hit. Achieved level, voltage and
//! convergence are reported per point; a missed target is never
//! relabelled as met. H2–H5/THD come from per-harmonic baffled-piston
//! propagation. Compression reuses the same solves: the lowest target
//! level at each fundamental is the baseline curve, and
//! `C = L_ref + 20·log10(V/Vref) − L` is evaluated from the actual
//! fundamental pressures and voltages.
//!
//! Scope: assumed rigid piston, infinite baffle (2π), on-axis 1 m,
//! free-air lumped mechanics with `Bl(x)` roll-off only. No enclosure,
//! crossover, port, thermal history or dwell protocol. Targets are
//! fundamental-only levels at the stated receiver, matching the shape
//! of the paper's distortion/compression measurements without claiming
//! its acquisition protocol or hardware values.
//!
//! Run: `cargo run -p sonium-sim-speaker --example levelled_distortion_reference`

// Rust guideline compliant 2026-02-21

use std::f64::consts::PI;

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::time_domain::{
    LumpedTransducerConfig, simulate_lumped_transducer,
};
use sonium_fem::physics::coupled::lumped_circuit::VoiceCoilParams;
use sonium_sim_speaker::compression_analysis::compression_vs_frequency;
use sonium_sim_speaker::pressure_distortion::{
    PressureDistortionPoint, extract_rms_harmonic_phasors, receiver_pressure_distortion,
};
use sonium_sim_speaker_modeling::{AcousticMedium, baffled_piston_far_field_pressure};

const FUNDAMENTALS_HZ: [f64; 4] = [40.0, 63.0, 100.0, 160.0];
const TARGET_SPL_DB: [f64; 3] = [76.0, 86.0, 96.0];
const MAX_ORDER: usize = 5;
const BANDWIDTH_HZ: f64 = 20_000.0;
const PISTON_RADIUS_M: f64 = 0.065;
const DISTANCE_M: f64 = 1.0;
const SAMPLES_PER_PERIOD: usize = 200;
const SETTLE_PERIODS: usize = 15;
const MEASURE_PERIODS: usize = 10;
const MAX_VOLTAGE_PEAK_V: f64 = 60.0;
const LEVEL_TOLERANCE_DB: f64 = 0.25;
const MAX_LEVEL_ITERATIONS: usize = 5;
const P_REF_PA: f64 = 20e-6;

struct SolvedPoint {
    voltage_peak_v: f64,
    distortion: PressureDistortionPoint,
    fundamental_spl_db: f64,
}

fn solve_at(
    fundamental_hz: f64,
    voltage_peak_v: f64,
    transfers: &[Option<[f64; 2]>],
    area_m2: f64,
) -> Result<SolvedPoint, String> {
    let omega = 2.0 * PI * fundamental_hz;
    let dt = 1.0 / (fundamental_hz * SAMPLES_PER_PERIOD as f64);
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
    let record = &result.velocity[result.velocity.len() - measure..];
    let velocity_phasors = extract_rms_harmonic_phasors(record, dt, fundamental_hz, MAX_ORDER)?;
    let flows: Vec<Option<[f64; 2]>> = velocity_phasors
        .iter()
        .map(|phasor| phasor.map(|[re, im]| [re * area_m2, im * area_m2]))
        .collect();
    let distortion = receiver_pressure_distortion(
        fundamental_hz,
        BANDWIDTH_HZ,
        MAX_ORDER,
        &[flows],
        &[transfers.to_vec()],
    )?;
    let fundamental_pa = distortion.receiver_pressure_rms_pa[0]
        .map(|[re, im]| re.hypot(im))
        .filter(|magnitude| *magnitude > 0.0)
        .ok_or("missing fundamental pressure")?;
    Ok(SolvedPoint {
        voltage_peak_v,
        distortion,
        fundamental_spl_db: 20.0 * (fundamental_pa / P_REF_PA).log10(),
    })
}

fn transfers_for(fundamental_hz: f64, area_m2: f64) -> Result<Vec<Option<[f64; 2]>>, String> {
    let medium = AcousticMedium::standard_air();
    (1..=MAX_ORDER)
        .map(|order| {
            baffled_piston_far_field_pressure(
                PISTON_RADIUS_M,
                fundamental_hz * order as f64,
                Complex64::new(1.0 / area_m2, 0.0),
                DISTANCE_M,
                0.0,
                medium,
            )
            .map(|pressure| Some([pressure.re, pressure.im]))
            .map_err(|error| error.to_string())
        })
        .collect()
}

fn solve_levelled(
    fundamental_hz: f64,
    target_spl_db: f64,
    transfers: &[Option<[f64; 2]>],
    area_m2: f64,
    initial_voltage_peak_v: f64,
) -> Result<(SolvedPoint, bool), String> {
    let mut voltage = initial_voltage_peak_v;
    let mut point = solve_at(fundamental_hz, voltage, transfers, area_m2)?;
    for _ in 0..MAX_LEVEL_ITERATIONS {
        if (point.fundamental_spl_db - target_spl_db).abs() <= LEVEL_TOLERANCE_DB {
            return Ok((point, true));
        }
        // Linear rescaling estimate; the next solve measures the truth.
        voltage *= 10.0f64.powf((target_spl_db - point.fundamental_spl_db) / 20.0);
        if !voltage.is_finite() || voltage <= 0.0 || voltage > MAX_VOLTAGE_PEAK_V {
            return Ok((point, false));
        }
        point = solve_at(fundamental_hz, voltage, transfers, area_m2)?;
    }
    let converged = (point.fundamental_spl_db - target_spl_db).abs() <= LEVEL_TOLERANCE_DB;
    Ok((point, converged))
}

fn main() -> Result<(), String> {
    let bundle_path = std::env::args().nth(1);
    let mut bundle_points: Vec<PressureDistortionPoint> = Vec::new();
    let area_m2 = PI * PISTON_RADIUS_M * PISTON_RADIUS_M;
    println!("{{");
    println!(
        "  \"scope\": \"assumed rigid piston, infinite baffle (2pi), on-axis 1 m, per-frequency level-controlled fundamental; no enclosure/thermal/dwell protocol; not an L150 prediction\","
    );
    println!("  \"targets_spl_db\": [76, 86, 96], \"bandwidth_hz\": {BANDWIDTH_HZ},");
    println!("  \"fundamentals\": [");
    for (f_index, &fundamental_hz) in FUNDAMENTALS_HZ.iter().enumerate() {
        let transfers = transfers_for(fundamental_hz, area_m2)?;
        let mut points: Vec<(SolvedPoint, bool)> = Vec::new();
        let mut seed_voltage = 1.0;
        for &target in &TARGET_SPL_DB {
            let (point, converged) =
                solve_levelled(fundamental_hz, target, &transfers, area_m2, seed_voltage)?;
            seed_voltage = point.voltage_peak_v;
            bundle_points.push(point.distortion.clone());
            points.push((point, converged));
        }
        // Compression of higher levels against the lowest-level solve at
        // this fundamental, using actual pressures and voltages. Peak
        // voltages enter only as a ratio, identical to the RMS ratio.
        let baseline = &points[0].0;
        let baseline_pressure = baseline.distortion.receiver_pressure_rms_pa[0].unwrap();
        println!("    {{\"fundamental_hz\": {fundamental_hz}, \"levels\": [");
        for (l_index, (point, converged)) in points.iter().enumerate() {
            let test_pressure = point.distortion.receiver_pressure_rms_pa[0].unwrap();
            let compression = compression_vs_frequency(
                &[fundamental_hz],
                &[baseline_pressure],
                baseline.voltage_peak_v,
                &[test_pressure],
                point.voltage_peak_v,
                P_REF_PA,
            )?[0]
                .map(|sample| sample.compression_db);
            let harmonics: Vec<String> = point
                .distortion
                .harmonic_db_re_fundamental
                .iter()
                .skip(1)
                .map(|value| match value {
                    Some(db) => format!("{db:.2}"),
                    None => "null".to_owned(),
                })
                .collect();
            let compression_text =
                compression.map_or_else(|| "null".to_owned(), |value| format!("{value:.3}"));
            let comma = if l_index + 1 < points.len() { "," } else { "" };
            println!(
                "      {{\"target_spl_db\": {}, \"achieved_spl_db\": {:.2}, \"level_converged\": {}, \"voltage_peak_v\": {:.3}, \"pressure_thd_percent\": {:.4}, \"thd_complete\": {}, \"harmonic_db_re_h1\": [{}], \"compression_db_vs_lowest_level\": {}}}{comma}",
                TARGET_SPL_DB[l_index],
                point.fundamental_spl_db,
                converged,
                point.voltage_peak_v,
                point.distortion.thd_percent,
                point.distortion.thd_complete,
                harmonics.join(", "),
                compression_text,
            );
        }
        let comma = if f_index + 1 < FUNDAMENTALS_HZ.len() {
            ","
        } else {
            ""
        };
        println!("    ]}}{comma}");
    }
    println!("  ]");
    println!("}}");
    if let Some(path) = bundle_path {
        // Distortion-only bundle: level-controlled points are not
        // fixed-voltage compression curves and must not pose as them.
        let bundle = serde_json::json!({
            "schema_version": 1,
            "distortion_points": bundle_points,
            "compression_curves": [],
        });
        let text = serde_json::to_string_pretty(&bundle).map_err(|error| error.to_string())?;
        std::fs::write(&path, text + "\n").map_err(|error| format!("write {path}: {error}"))?;
        eprintln!("wrote contract bundle to {path}");
    }
    Ok(())
}
