//! Tier B / held-out campaign model for the Parts Express C-Note kit.
//!
//! First-principles rigid-piston BEM prediction for the public C-Note
//! design, built the same way as `mechano23_tierb`: published cabinet
//! geometry, manufacturer driver parameters, lumped electromechanical
//! piston velocities through the exact published crossover network,
//! and CEA-2034 evaluation on the 72-point grid. Unlike Mechano23 no
//! measured driver impedance tables exist for this kit, so driver
//! electrical impedances are synthesized from the Thiele-Small data
//! (`Re + jωLe + BL²/Z_mech`) with the same enclosure and baffled-
//! piston radiation loads that produce the velocities.
//!
//! Sources (all frozen into the model-input descriptor by source
//! hash; see `fixtures/heldout/README.md`):
//!
//! - C-Note assembly manual (Parts Express 300-7140): cabinet
//!   11×7.5×9.5 in, 1/2 in MDF, 0.32 ft³; baffle drawing (tweeter
//!   centre 2.5 in below the top edge, woofer centre 4.25 in below
//!   the tweeter centre, cutouts 3.13/4.3 in, tweeter recess
//!   4.13 in × 1/8 in); rear port hole 1.75 in, centre 2 in below
//!   the top; adjustable port 1-3/8 in ID at the recommended 7 in
//!   length; crossover schematic (woofer: 1.4 mH series, 6.8 µF
//!   shunt; tweeter: 6 Ω + 5.1 µF series, 0.25 mH shunt, 2 µF series,
//!   2 µF shunt; both drivers normal polarity).
//! - Dayton Audio DSA135-8 spec sheet: Re 5.9 Ω, Le 0.78 mH,
//!   Fs 51.81 Hz, Qms 2.04, Mms 9.5 g, Cms 0.99 mm/N, Sd 75.4 cm²,
//!   BL 6.22 T·m, Xmax 4.9 mm.
//! - Dayton Audio ND25FW-4 spec sheet: Re 3.2 Ω, Le 0.04 mH,
//!   Fs 1350 Hz, sensitivity 91 dB at 1 W/1 m, 104 mm faceplate.
//!   Mms/BL/Rms are not published; they are derived estimates (see
//!   `tweeter_motor_from_sensitivity`), not manufacturer data.
//! - Dayton Audio AC201-4 / AC20-25 inductor DCRs: 0.89 Ω / 0.35 Ω.
//!
//! Modelling boundaries, same class as Mechano23 Tier B: flat rigid
//! pistons, approximate shallow waveguide for the tweeter dome, no
//! cone/dome breakup (the DSA135-8 aluminium cone breakup above
//! ~7 kHz is outside the 4 kHz comparison band but its rise starts
//! inside it), no port direct radiation in the BEM (the lumped
//! enclosure load includes the port; the rear port's own radiation
//! is not a BEM source), no viscothermal port losses, no cabinet
//! panel vibration, simple voice-coil inductance (no semi-inductance
//! or eddy-current model). The ASR measurement (spinorama dataset
//! `Part Express DIY C-Note`, origin `asr`, CC BY-NC-SA 4.0) was not
//! used to choose any parameter.
//!
//! Usage:
//! `cargo run --release -p sonium-sim-speaker --example cnote_tierb -- [out-dir] [spinorama-dir]`
//! with `CNOTE_FREQ_POINTS` / `CNOTE_FREQ_END_HZ` / `CNOTE_MAX_MESH_HZ`
//! / `CNOTE_TOLERANCE` / `CNOTE_RESTART` / `CNOTE_RECYCLE` /
//! `CNOTE_ACA_TOLERANCE` / `CNOTE_MAX_ITERATIONS` / `CNOTE_MAX_LANES`
//! overrides mirroring the Mechano23 example.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_sim_speaker::cea2034_output;
use sonium_sim_speaker::held_out_validation::sha256_hex;
use sonium_sim_speaker::measurement_reference::{
    SpeakerObservable, SpeakerPrediction, SpeakerPredictionSet, bem_peak_to_measurement_rms,
};
use sonium_sim_speaker::model::{
    CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
    TransferPoint, WaveguideConfig,
};
use sonium_sim_speaker::simulation::{SolverConfig, run_simulation_with_config};
use sonium_sim_speaker::spinorama_ingest::{
    RadiationPlane, parse_cea2034_curves, plane_observation_id, plane_position_m,
};
use sonium_sim_speaker_modeling::{
    AcousticMedium, EnclosureSpec, MovingSystemSpec, PortSpec,
    baffled_piston_mechanical_radiation_impedance,
};
use std::path::{Path, PathBuf};

type ExampleResult<T> = Result<T, Box<dyn std::error::Error>>;

const DRIVE_V_RMS: f64 = 2.83;
const SOURCE_RESISTANCE_OHM: f64 = 0.001;
const INCH_M: f64 = 0.0254;
const CABINET_HEIGHT_M: f64 = 11.0 * INCH_M;
const CABINET_WIDTH_M: f64 = 7.5 * INCH_M;
const CABINET_DEPTH_M: f64 = 9.5 * INCH_M;
/// Net internal volume: (11−1)×(7.5−1)×(9.5−1) in³ gross minus an
/// declared 0.45 L for driver, port tube, and crossover displacement.
const ENCLOSURE_VOLUME_M3: f64 = 8.6e-3;
const TWEETER_Y_M: f64 = (11.0 / 2.0 - 2.5) * INCH_M;
const WOOFER_Y_M: f64 = TWEETER_Y_M - 4.25 * INCH_M;
const WOOFER_SD_M2: f64 = 75.4e-4;
/// Effective piston area from the sibling ND25FA-4 spec sheet
/// (same dome/motor, flat flange): Sd 7.5 cm². The ND25FW-4 sheet
/// itself leaves Sd unpublished.
const TWEETER_SD_M2: f64 = 7.5e-4;
const WOOFER_BL_TM: f64 = 6.22;
const COMPARISON_MIN_HZ: f64 = 100.0;
const COMPARISON_MAX_HZ: f64 = 4_000.0;

fn woofer_radius_m() -> f64 {
    (WOOFER_SD_M2 / std::f64::consts::PI).sqrt()
}

fn tweeter_radius_m() -> f64 {
    (TWEETER_SD_M2 / std::f64::consts::PI).sqrt()
}

fn capacitor(frequency_hz: f64, capacitance_f: f64, esr_ohm: f64) -> Complex64 {
    Complex64::new(
        esr_ohm,
        -1.0 / (std::f64::consts::TAU * frequency_hz * capacitance_f),
    )
}

fn inductor(frequency_hz: f64, inductance_h: f64, dcr_ohm: f64) -> Complex64 {
    Complex64::new(dcr_ohm, std::f64::consts::TAU * frequency_hz * inductance_h)
}

fn solve_linear<const N: usize>(
    mut matrix: [[Complex64; N]; N],
    mut rhs: [Complex64; N],
) -> ExampleResult<[Complex64; N]> {
    for column in 0..N {
        let pivot = (column..N)
            .max_by(|&a, &b| {
                matrix[a][column]
                    .norm()
                    .total_cmp(&matrix[b][column].norm())
            })
            .ok_or("empty circuit matrix")?;
        if matrix[pivot][column].norm() < 1.0e-14 {
            return Err("singular crossover circuit matrix".into());
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let divisor = matrix[column][column];
        for value in &mut matrix[column] {
            *value /= divisor;
        }
        rhs[column] /= divisor;
        for row in 0..N {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            if factor.norm() == 0.0 {
                continue;
            }
            let pivot_row = matrix[column];
            for (offset, value) in matrix[row].iter_mut().skip(column).enumerate() {
                *value -= factor * pivot_row[column + offset];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    Ok(rhs)
}

/// C-Note crossover transfers from the manual schematic.
///
/// Woofer nodes: [input, driver]. Tweeter nodes:
/// [input, after R1+C1, driver]. Component ESR/DCR: Dayton AC201-4
/// (1.4 mH, 0.89 Ω), AC20-25 (0.25 mH, 0.35 Ω), film-cap ESR 0.01 Ω.
fn crossover_transfers(
    frequency_hz: f64,
    woofer_impedance: Complex64,
    tweeter_impedance: Complex64,
) -> ExampleResult<(Complex64, Complex64)> {
    let source = Complex64::new(DRIVE_V_RMS, 0.0);
    let source_y = 1.0 / SOURCE_RESISTANCE_OHM;

    let y_in_woofer = 1.0 / inductor(frequency_hz, 1.4e-3, 0.89);
    let y_woofer_shunt = 1.0 / capacitor(frequency_hz, 6.8e-6, 0.01);
    let y_woofer_load = 1.0 / woofer_impedance;
    let woofer_matrix = [
        [source_y + y_in_woofer, -y_in_woofer],
        [-y_in_woofer, y_in_woofer + y_woofer_shunt + y_woofer_load],
    ];
    let woofer_nodes = solve_linear(woofer_matrix, [source * source_y, Complex64::new(0.0, 0.0)])?;

    let series_rc = Complex64::new(6.0, 0.0) + capacitor(frequency_hz, 5.1e-6, 0.01);
    let y_in_mid = 1.0 / series_rc;
    let y_mid_ground = 1.0 / inductor(frequency_hz, 0.25e-3, 0.35);
    let y_mid_out = 1.0 / capacitor(frequency_hz, 2.0e-6, 0.01);
    let y_out_ground = 1.0 / capacitor(frequency_hz, 2.0e-6, 0.01) + 1.0 / tweeter_impedance;
    let tweeter_matrix = [
        [source_y + y_in_mid, -y_in_mid, Complex64::new(0.0, 0.0)],
        [-y_in_mid, y_in_mid + y_mid_ground + y_mid_out, -y_mid_out],
        [
            Complex64::new(0.0, 0.0),
            -y_mid_out,
            y_mid_out + y_out_ground,
        ],
    ];
    let tweeter_nodes = solve_linear(
        tweeter_matrix,
        [
            source * source_y,
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )?;

    Ok((woofer_nodes[1] / source, tweeter_nodes[2] / source))
}

struct DriverTransfers {
    woofer_velocity_rms: Vec<Complex64>,
    tweeter_velocity_rms: Vec<Complex64>,
    woofer_terminal_transfer: Vec<Complex64>,
    tweeter_terminal_transfer: Vec<Complex64>,
}

/// Derive the ND25FW-4 motor from the sibling ND25FA-4 datasheet.
///
/// Dayton publishes no Mms/BL for either part, but the flat-flange
/// sibling ND25FA-4 (same dome and motor) publishes Sd 7.5 cm²,
/// Qms 3.87, Qes 2.61, and sensitivity 90 dB at 2.83 V/1 m. With
/// `BL = sqrt(2π·Fs·Mms·Re/Qes)` and `Rms = 2π·Fs·Mms/Qms`, the one
/// remaining unknown `Mms` is solved so the lumped model on an
/// infinite baffle reproduces that sensitivity at 3 kHz
/// (mass-controlled region, baffled-piston far field
/// `|p| = rho f |Q| / r` with RMS phasors). The FW's waveguide gain
/// is then produced by the BEM geometry, not baked into the motor.
/// These are estimates from published sibling data, recorded in the
/// model-input descriptor — not fits to the ASR validation curves.
fn tweeter_motor_from_sibling_datasheet(medium: AcousticMedium) -> ExampleResult<(f64, f64, f64)> {
    const TWEETER_RE_OHM: f64 = 3.2;
    const TWEETER_LE_H: f64 = 0.04e-3;
    const TWEETER_FS_HZ: f64 = 1350.0;
    const SIBLING_QMS: f64 = 3.87;
    const SIBLING_QES: f64 = 2.61;
    const SIBLING_SENSITIVITY_DB_2V83_1M: f64 = 90.0;
    let frequency_hz = 3000.0;
    let target_pa = 20.0e-6 * 10.0_f64.powf(SIBLING_SENSITIVITY_DB_2V83_1M / 20.0);
    let spl_for_mms = |mms: f64| -> ExampleResult<f64> {
        let omega_s = std::f64::consts::TAU * TWEETER_FS_HZ;
        let bl = (omega_s * mms * TWEETER_RE_OHM / SIBLING_QES).sqrt();
        let moving = MovingSystemSpec {
            moving_mass_kg: mms,
            mechanical_resistance_kg_per_s: omega_s * mms / SIBLING_QMS,
            stiffness_n_per_m: mms * omega_s.powi(2),
            xmax_m: None,
        };
        let mechanical = moving.try_mechanical_impedance(frequency_hz)?
            + baffled_piston_mechanical_radiation_impedance(
                tweeter_radius_m(),
                frequency_hz,
                medium,
            )?;
        let electrical = Complex64::new(
            TWEETER_RE_OHM,
            std::f64::consts::TAU * frequency_hz * TWEETER_LE_H,
        ) + bl.powi(2) / mechanical;
        let velocity = bl * (DRIVE_V_RMS / electrical) / mechanical;
        Ok(medium.density_kg_per_m3 * frequency_hz * TWEETER_SD_M2 * velocity.norm())
    };
    // Sensitivity falls as Mms rises in the mass-controlled region.
    let (mut lo, mut hi) = (0.05e-3_f64, 1.0e-3_f64);
    if spl_for_mms(lo)? < target_pa || spl_for_mms(hi)? > target_pa {
        return Err("tweeter Mms solve does not bracket the sibling sensitivity".into());
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if spl_for_mms(mid)? > target_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mms = 0.5 * (lo + hi);
    let omega_s = std::f64::consts::TAU * TWEETER_FS_HZ;
    let bl = (omega_s * mms * TWEETER_RE_OHM / SIBLING_QES).sqrt();
    let rms = omega_s * mms / SIBLING_QMS;
    eprintln!(
        "ND25FW-4 motor from ND25FA-4 datasheet: Mms {:.3} g (solved), BL {bl:.3} T.m, Rms {rms:.3} kg/s",
        mms * 1000.0
    );
    Ok((bl, rms, mms))
}

fn driver_transfers(frequencies_hz: &[f64]) -> ExampleResult<DriverTransfers> {
    let medium = AcousticMedium::standard_air();
    // DSA135-8 manufacturer data: Fs 51.81 Hz, Mms 9.5 g,
    // Cms 0.99 mm/N, Qms 2.04, BL 6.22 T*m, Re 5.9 ohm, Le 0.78 mH.
    // Rms follows from Qms: 2*pi*Fs*Mms/Qms = 1.52 kg/s.
    let woofer_moving = MovingSystemSpec {
        moving_mass_kg: 9.5e-3,
        mechanical_resistance_kg_per_s: std::f64::consts::TAU * 51.81 * 9.5e-3 / 2.04,
        stiffness_n_per_m: 1.0 / 0.99e-3,
        xmax_m: Some(4.9e-3),
    };
    let woofer_enclosure = EnclosureSpec::Vented {
        volume_m3: ENCLOSURE_VOLUME_M3,
        port: PortSpec {
            radius_m: (1.375 / 2.0) * INCH_M,
            length_m: 7.0 * INCH_M,
            end_correction_m: 0.025,
            resistance_pa_s_per_m3: 0.0,
        },
        leakage_resistance_pa_s_per_m3: 0.0,
        absorption_resistance_pa_s_per_m3: 0.0,
    };
    let (tweeter_bl, tweeter_rms, tweeter_mms) = tweeter_motor_from_sibling_datasheet(medium)?;
    let tweeter_moving = MovingSystemSpec {
        moving_mass_kg: tweeter_mms,
        mechanical_resistance_kg_per_s: tweeter_rms,
        stiffness_n_per_m: tweeter_mms * (std::f64::consts::TAU * 1350.0).powi(2),
        xmax_m: None,
    };

    let mut result = DriverTransfers {
        woofer_velocity_rms: Vec::with_capacity(frequencies_hz.len()),
        tweeter_velocity_rms: Vec::with_capacity(frequencies_hz.len()),
        woofer_terminal_transfer: Vec::with_capacity(frequencies_hz.len()),
        tweeter_terminal_transfer: Vec::with_capacity(frequencies_hz.len()),
    };
    for &frequency_hz in frequencies_hz {
        let woofer_mechanical = woofer_moving.try_mechanical_impedance(frequency_hz)?
            + woofer_enclosure.acoustic_impedance(frequency_hz, medium)? * WOOFER_SD_M2.powi(2)
            + baffled_piston_mechanical_radiation_impedance(
                woofer_radius_m(),
                frequency_hz,
                medium,
            )?;
        let tweeter_mechanical = tweeter_moving.try_mechanical_impedance(frequency_hz)?
            + baffled_piston_mechanical_radiation_impedance(
                tweeter_radius_m(),
                frequency_hz,
                medium,
            )?;
        let omega = std::f64::consts::TAU * frequency_hz;
        let woofer_z =
            Complex64::new(5.9, omega * 0.78e-3) + WOOFER_BL_TM.powi(2) / woofer_mechanical;
        let tweeter_z =
            Complex64::new(3.2, omega * 0.04e-3) + tweeter_bl.powi(2) / tweeter_mechanical;
        let (woofer_transfer, tweeter_transfer) =
            crossover_transfers(frequency_hz, woofer_z, tweeter_z)?;
        let woofer_current = Complex64::new(DRIVE_V_RMS, 0.0) * woofer_transfer / woofer_z;
        let tweeter_current = Complex64::new(DRIVE_V_RMS, 0.0) * tweeter_transfer / tweeter_z;
        result
            .woofer_velocity_rms
            .push(WOOFER_BL_TM * woofer_current / woofer_mechanical);
        result
            .tweeter_velocity_rms
            .push(tweeter_bl * tweeter_current / tweeter_mechanical);
        result.woofer_terminal_transfer.push(woofer_transfer);
        result.tweeter_terminal_transfer.push(tweeter_transfer);
    }
    Ok(result)
}

fn transfer_points(frequencies_hz: &[f64], velocities_rms: &[Complex64]) -> Vec<TransferPoint> {
    frequencies_hz
        .iter()
        .zip(velocities_rms)
        .map(|(&freq, &velocity_rms)| {
            // Circuit/lumped phasors are RMS with e^{+jωt}; the BEM input
            // is a peak phasor with e^{-iωt}.
            let bem_peak = velocity_rms.conj() * std::f64::consts::SQRT_2;
            TransferPoint {
                freq,
                magnitude: bem_peak.norm(),
                phase_deg: bem_peak.arg().to_degrees(),
            }
        })
        .collect()
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(default)
}

fn cnote_model(transfers: &DriverTransfers) -> LoudspeakerModel {
    let freq_end = env_f64("CNOTE_FREQ_END_HZ", 4_000.0);
    let simulation = SimulationConfig {
        freq_start: env_f64("CNOTE_FREQ_START_HZ", 50.0),
        freq_end,
        freq_points: env_f64("CNOTE_FREQ_POINTS", 17.0) as usize,
        speed_of_sound: 343.0,
        air_density: 1.204,
        max_mesh_frequency: Some(env_f64("CNOTE_MAX_MESH_HZ", freq_end)),
    };
    let frequencies = simulation.frequencies();
    LoudspeakerModel {
        cabinet: CabinetDimensions {
            height: CABINET_HEIGHT_M,
            width: CABINET_WIDTH_M,
            depth: CABINET_DEPTH_M,
        },
        woofer: DriverConfig {
            radius: woofer_radius_m(),
            x_offset: 0.0,
            y_offset: WOOFER_Y_M,
            piston_velocity: 0.0,
            transfer_function: Some(transfer_points(
                &frequencies,
                &transfers.woofer_velocity_rms,
            )),
            driver_model: None,
            cone: None,
        },
        tweeter: DriverConfig {
            radius: tweeter_radius_m(),
            x_offset: 0.0,
            y_offset: TWEETER_Y_M,
            piston_velocity: 0.0,
            transfer_function: Some(transfer_points(
                &frequencies,
                &transfers.tweeter_velocity_rms,
            )),
            driver_model: None,
            cone: None,
        },
        additional_drivers: Vec::new(),
        product_design: None,
        separator: SeparatorConfig {
            // The cutouts nearly touch on this baffle: the separator
            // centre must sit in the ~1 mm window between the woofer
            // piston circle (top at +17.3 mm) and the waveguide rim
            // bottom (+24.2 mm).
            y_position: 0.0239,
            thickness: 0.5 * INCH_M,
        },
        // ND25FW-4 integrated waveguide: 104 mm faceplate, shallow
        // flare. The 8 mm depth is an explicit approximation from the
        // spec-sheet side drawing; BEM HF directivity will differ
        // from the real profile.
        waveguide: Some(WaveguideConfig {
            horizontal_spline: vec![
                [0.0, 0.052],
                [0.35, 0.038],
                [0.70, 0.022],
                [1.0, tweeter_radius_m()],
            ],
            vertical_spline: vec![
                [0.0, 0.052],
                [0.35, 0.038],
                [0.70, 0.022],
                [1.0, tweeter_radius_m()],
            ],
            depth: 0.008,
        }),
        materials: Default::default(),
        simulation,
    }
}

/// Write the frozen model-input descriptor and return its SHA-256.
///
/// The hash covers exactly the descriptor bytes written: this source
/// file's hash (every physical constant and declared estimate lives
/// here), the frequency grid, the resolved solver configuration, and
/// every `CNOTE_*` environment override in effect. Called before the
/// BEM run so predictions can only ever be attested against inputs
/// fixed before any result exists.
fn write_model_input_descriptor(
    path: &Path,
    frequencies_hz: &[f64],
    solver_config: &SolverConfig,
) -> ExampleResult<String> {
    let source_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cnote_tierb.rs");
    let source_sha256 = sha256_hex(&std::fs::read(&source_path)?);
    let mut environment = serde_json::Map::new();
    for name in [
        "CNOTE_FREQ_START_HZ",
        "CNOTE_FREQ_POINTS",
        "CNOTE_FREQ_END_HZ",
        "CNOTE_MAX_MESH_HZ",
        "CNOTE_DENSE",
        "CNOTE_TOLERANCE",
        "CNOTE_MAX_LANES",
        "CNOTE_RESTART",
        "CNOTE_RECYCLE",
        "CNOTE_ACA_TOLERANCE",
        "CNOTE_MAX_ITERATIONS",
    ] {
        if let Ok(value) = std::env::var(name) {
            environment.insert(name.to_owned(), serde_json::Value::String(value));
        }
    }
    let descriptor = serde_json::json!({
        "schema_version": 1,
        "model_id": "cnote-tierb-example",
        "geometry_id": "c-note",
        "example_source_sha256": source_sha256,
        "frequencies_hz": frequencies_hz,
        "solver": {
            "tolerance": solver_config.tolerance,
            "hmatrix_aca_tolerance": solver_config.hmatrix_aca_tolerance,
            "hmatrix_threshold": solver_config.hmatrix_threshold,
            "max_iterations": solver_config.max_iterations,
            "restart": solver_config.restart,
            "recycle_subspace_size": solver_config.recycle_subspace_size,
            "max_frequency_lanes": solver_config.max_frequency_lanes,
        },
        "environment": environment,
    });
    let bytes = serde_json::to_vec(&descriptor)?;
    std::fs::write(path, &bytes)?;
    Ok(sha256_hex(&bytes))
}

/// Emit per-angle pressure predictions keyed to the measured planes.
fn write_predictions(
    path: &Path,
    result: &sonium_sim_speaker::SimulationResult,
    model_input_sha256: &str,
) -> ExampleResult<()> {
    let (n_freqs, n_points) = result.complex_pressure.shape();
    if n_freqs != result.frequencies.len() || n_points != 72 {
        return Err(format!(
            "prediction export expects the CEA 72-point grid, got {n_freqs}x{n_points}"
        )
        .into());
    }
    let mut observations = Vec::with_capacity(n_freqs * n_points);
    for (plane_index, plane) in [RadiationPlane::Horizontal, RadiationPlane::Vertical]
        .into_iter()
        .enumerate()
    {
        for step in 0..36usize {
            let degrees = (step * 10) as i32;
            let signed_degrees = if degrees <= 180 {
                degrees
            } else {
                degrees - 360
            };
            let position_m = plane_position_m(plane, signed_degrees, 1.0);
            for (frequency_index, &frequency_hz) in result.frequencies.iter().enumerate() {
                let peak = result.complex_pressure[(frequency_index, plane_index * 36 + step)];
                observations.push(SpeakerPrediction {
                    id: plane_observation_id(plane, signed_degrees, frequency_hz),
                    observable: SpeakerObservable::PressureRmsPa,
                    frequency_hz,
                    drive_voltage_rms_v: DRIVE_V_RMS,
                    position_m,
                    value: bem_peak_to_measurement_rms(peak),
                });
            }
        }
    }
    let predictions = SpeakerPredictionSet {
        schema_version: 1,
        geometry_id: "c-note".into(),
        provenance: format!(
            "cnote_tierb example; frozen descriptor model_input_sha256={model_input_sha256}"
        ),
        observations,
    };
    std::fs::write(path, serde_json::to_vec_pretty(&predictions)?)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn interpolate_db(frequencies_hz: &[f64], values: &[f64], target_hz: f64) -> ExampleResult<f64> {
    let first = frequencies_hz[0];
    let last = frequencies_hz[frequencies_hz.len() - 1];
    if !target_hz.is_finite() || target_hz < first || target_hz > last {
        return Err(
            format!("frequency {target_hz} Hz outside measured {first}-{last} Hz range").into(),
        );
    }
    let upper = frequencies_hz.partition_point(|value| *value <= target_hz);
    if upper == 0 {
        return Ok(values[0]);
    }
    if upper >= frequencies_hz.len() {
        return Ok(values[values.len() - 1]);
    }
    let weight = (target_hz.ln() - frequencies_hz[upper - 1].ln())
        / (frequencies_hz[upper].ln() - frequencies_hz[upper - 1].ln());
    Ok(values[upper - 1] + (values[upper] - values[upper - 1]) * weight)
}

/// One broadband-offset/shape comparison for the text summary.
fn summarize_curve(
    name: &str,
    frequencies_hz: &[f64],
    candidate: &[f64],
    reference: &[f64],
) -> String {
    let pairs: Vec<(f64, f64)> = frequencies_hz
        .iter()
        .zip(candidate.iter().zip(reference.iter()))
        .filter(|(frequency, _)| (COMPARISON_MIN_HZ..=COMPARISON_MAX_HZ).contains(&**frequency))
        .map(|(_, (&candidate_value, &reference_value))| (candidate_value, reference_value))
        .collect();
    if pairs.is_empty() {
        return format!("{name}: no points in comparison band\n");
    }
    let offset = pairs.iter().map(|(a, b)| a - b).sum::<f64>() / pairs.len() as f64;
    let shape_mae = pairs
        .iter()
        .map(|(a, b)| (a - b - offset).abs())
        .sum::<f64>()
        / pairs.len() as f64;
    let raw_mae = pairs.iter().map(|(a, b)| (a - b).abs()).sum::<f64>() / pairs.len() as f64;
    format!(
        "{name}: offset {offset:+.2} dB, shape MAE {shape_mae:.2} dB, raw MAE {raw_mae:.2} dB ({} points)\n",
        pairs.len()
    )
}

fn main() -> ExampleResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/cnote-tierb"));
    let spinorama_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("crates/sonium-sim-speaker/fixtures/heldout/c-note"));
    std::fs::create_dir_all(&out_dir)?;

    let probe = cnote_model(&DriverTransfers {
        woofer_velocity_rms: Vec::new(),
        tweeter_velocity_rms: Vec::new(),
        woofer_terminal_transfer: Vec::new(),
        tweeter_terminal_transfer: Vec::new(),
    });
    let frequencies = probe.simulation.frequencies();
    let transfers = driver_transfers(&frequencies)?;
    let model = cnote_model(&transfers);
    model.validate()?;

    // Evaluate around the tweeter (design/listening axis, as ASR).
    let eval_points =
        cea2034_output::generate_eval_points([0.0, TWEETER_Y_M, model.baffle_center()[2]]);
    eprintln!(
        "Running C-Note Sonium BEM: {} frequencies x {} points...",
        frequencies.len(),
        eval_points.len()
    );
    // Same production Krylov settings as the Mechano23 Tier B run:
    // the default restart-40/recycle-20 GCRO-DR stalls above ~1 kHz
    // on these cabinet meshes.
    let mut solver_config = SolverConfig {
        restart: 200,
        recycle_subspace_size: 50,
        ..SolverConfig::default()
    };
    if std::env::var_os("CNOTE_DENSE").is_some_and(|value| value == "1") {
        solver_config.hmatrix_threshold = usize::MAX;
    }
    solver_config.tolerance = env_f64("CNOTE_TOLERANCE", solver_config.tolerance);
    solver_config.hmatrix_aca_tolerance =
        env_f64("CNOTE_ACA_TOLERANCE", solver_config.hmatrix_aca_tolerance);
    solver_config.max_iterations =
        env_f64("CNOTE_MAX_ITERATIONS", solver_config.max_iterations as f64) as usize;
    solver_config.restart = env_f64("CNOTE_RESTART", solver_config.restart as f64) as usize;
    solver_config.recycle_subspace_size =
        env_f64("CNOTE_RECYCLE", solver_config.recycle_subspace_size as f64) as usize;
    if let Some(lanes) = std::env::var("CNOTE_MAX_LANES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&lanes| lanes > 0)
    {
        solver_config.max_frequency_lanes = Some(lanes);
    }

    // Freeze the model input before solving (see descriptor docs).
    let model_input_sha256 = write_model_input_descriptor(
        &out_dir.join("cnote_model_input.json"),
        &frequencies,
        &solver_config,
    )?;
    eprintln!("Frozen model_input_sha256={model_input_sha256}");

    let result = run_simulation_with_config(&model, &eval_points, &solver_config)?;
    write_predictions(
        &out_dir.join("cnote_predictions.json"),
        &result,
        &model_input_sha256,
    )?;

    // Aggregated curves: Sonium spinorama metrics vs the Klippel
    // CEA2034.txt aggregation interpolated onto the simulation grid.
    let metrics = cea2034_output::compute_spinorama_metrics(&result)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let cea_text = std::fs::read_to_string(spinorama_dir.join("CEA2034.txt"))?;
    let asr = parse_cea2034_curves(&cea_text)?;
    let interp = |curve: &[f64]| -> ExampleResult<Vec<f64>> {
        frequencies
            .iter()
            .map(|&frequency| interpolate_db(&asr.frequencies_hz, curve, frequency))
            .collect()
    };
    let asr_on_axis = interp(&asr.on_axis_db)?;
    let asr_lw = interp(&asr.listening_window_db)?;
    let asr_er = interp(&asr.early_reflections_db)?;
    let asr_sp = interp(&asr.sound_power_db)?;

    let mut csv = String::from(
        "frequency_hz,sonium_on_axis_db,sonium_listening_window_db,sonium_early_reflections_db,sonium_sound_power_db,sonium_estimated_in_room_db,asr_on_axis_db,asr_listening_window_db,asr_early_reflections_db,asr_sound_power_db\n",
    );
    for (index, &frequency) in frequencies.iter().enumerate() {
        csv.push_str(&format!(
            "{frequency:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
            metrics.on_axis[index],
            metrics.listening_window[index],
            metrics.early_reflections[index],
            metrics.sound_power[index],
            metrics.pir[index],
            asr_on_axis[index],
            asr_lw[index],
            asr_er[index],
            asr_sp[index],
        ));
    }
    std::fs::write(out_dir.join("cnote_curves.csv"), &csv)?;

    let mut summary = String::from(
        "C-Note Tier B comparison (100 Hz-4000 Hz; one broadband offset removed per curve)\n",
    );
    for (name, candidate, reference) in [
        ("On Axis (Sonium vs ASR)", &metrics.on_axis, &asr_on_axis),
        (
            "Listening Window (Sonium vs ASR)",
            &metrics.listening_window,
            &asr_lw,
        ),
        (
            "Early Reflections (Sonium vs ASR)",
            &metrics.early_reflections,
            &asr_er,
        ),
        ("Sound Power (Sonium vs ASR)", &metrics.sound_power, &asr_sp),
    ] {
        summary.push_str(&summarize_curve(name, &frequencies, candidate, reference));
    }
    std::fs::write(out_dir.join("summary.txt"), &summary)?;
    print!("{summary}");
    println!("Wrote {}", out_dir.join("cnote_curves.csv").display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossover_has_lowpass_and_highpass_asymptotes() {
        let (low_woofer, low_tweeter) =
            crossover_transfers(100.0, Complex64::new(6.0, 2.0), Complex64::new(3.4, 0.5)).unwrap();
        let (high_woofer, high_tweeter) =
            crossover_transfers(8_000.0, Complex64::new(9.0, 25.0), Complex64::new(3.6, 1.0))
                .unwrap();
        assert!(low_woofer.norm() > high_woofer.norm());
        assert!(high_tweeter.norm() > low_tweeter.norm());
        // The tweeter pad keeps the high-frequency transfer below one.
        assert!(high_tweeter.norm() < 0.5);
    }

    #[test]
    fn driver_transfers_produce_finite_velocities() {
        let transfers = driver_transfers(&[50.0, 200.0, 1_000.0, 4_000.0]).unwrap();
        for velocity in transfers
            .woofer_velocity_rms
            .iter()
            .chain(transfers.tweeter_velocity_rms.iter())
        {
            assert!(velocity.re.is_finite() && velocity.im.is_finite());
            assert!(velocity.norm() > 0.0);
        }
    }
}
