//! Run one frozen measured-room validation case against the FEM room model.
//!
//! Usage:
//! `cargo run --release -p sonium-sim-room --example room_held_out_case -- case.json measured-dir bundle-dir`
//!
//! The case descriptor (room geometry, assumed source/listener
//! positions, boundary absorption, frequency grid, and the
//! calibration/held-out curve split) is hashed together with this
//! source file into `room_model_input.json` **before** the FEM sweep
//! runs; the held-out campaign refuses bundles whose attestation hash
//! differs. One broadband level scalar is fitted on the single named
//! calibration transfer and applied to every predicted curve; the
//! calibration curve itself is excluded from the bundle. Everything
//! else — geometry, absorption, source model — is fixed by the
//! descriptor and its stated assumptions.
//!
//! Bundle output: `curves.csv` (`frequency_hz` plus
//! `measured_<name>_db`/`predicted_<name>_db` pairs, measured curves
//! log-frequency interpolated onto the simulation grid),
//! `attestation.json`, `calibration.json`, and
//! `room_model_input.json`.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sonium_sim_room::fem_runner::{FemMeshConfig, run_fem_with_mesh};
use sonium_sim_room::room_metrics::peak_pressure_to_spl;
use sonium_sim_room::{FrequencyProvenance, SimulationOutput};
use sonium_xem::{
    BoundaryConfig, CrossoverFilter, FrequencySpacing, Point3D, RectangularRoom, RoomGeometry,
    RoomSimulation, Source, SurfaceConfig,
};
use std::error::Error;
use std::path::{Path, PathBuf};

type CaseResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RoomDims {
    width_m: f64,
    depth_m: f64,
    height_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SourceSpec {
    name: String,
    position_m: [f64; 3],
    amplitude: f64,
    /// Butterworth highpass modelling the loudspeaker LF rolloff.
    #[serde(default)]
    highpass_hz: Option<f64>,
    #[serde(default = "default_highpass_order")]
    highpass_order: u32,
}

fn default_highpass_order() -> u32 {
    4
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ListenerSpec {
    mlp_m: [f64; 3],
    cluster_offsets_m: Vec<[f64; 3]>,
}

/// Single resistive-wall absorption for every surface.
///
/// The FEM `Absorption` variant renders as a 25 mm porous layer
/// matched at 500 Hz, which leaves LF room modes nearly undamped; a
/// frequency-independent resistive impedance matched to the Sabine
/// mean absorption is the honest one-parameter LF boundary model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct BoundarySpec {
    /// Normal-incidence absorption coefficient of every surface.
    alpha: f64,
}

/// Specific impedance (Pa·s/m) giving normal-incidence absorption `alpha`.
fn impedance_for_alpha(alpha: f64, rho_c: f64) -> f64 {
    let reflection = (1.0 - alpha).clamp(0.0, 1.0).sqrt();
    rho_c * (1.0 + reflection) / (1.0 - reflection)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct FrequencySpec {
    min_hz: f64,
    max_hz: f64,
    points: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CalibrationSpec {
    curve: String,
    source: String,
    measured_file: String,
    note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CurveSpec {
    name: String,
    source: String,
    listeners: String,
    measured_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CaseDescriptor {
    schema_version: u32,
    dataset_id: String,
    room: RoomDims,
    sources: Vec<SourceSpec>,
    listeners: ListenerSpec,
    boundaries: BoundarySpec,
    frequencies: FrequencySpec,
    speed_of_sound_m_per_s: f64,
    elements_per_wavelength: f64,
    calibration: CalibrationSpec,
    held_out_curves: Vec<CurveSpec>,
    assumptions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Attestation {
    dataset_id: String,
    model_input_sha256: String,
    prediction_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Parse one REW-exported `freq_hz,spl_db,phase_deg` magnitude curve.
fn parse_rew_spl(path: &Path) -> CaseResult<(Vec<f64>, Vec<f64>)> {
    let text = std::fs::read_to_string(path)?;
    let mut frequencies = Vec::new();
    let mut spl_db = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if index == 0 {
            if !line.starts_with("freq_hz") {
                return Err(format!("{} lacks the REW CSV header", path.display()).into());
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 2 {
            return Err(format!("{} row {} is ragged", path.display(), index + 1).into());
        }
        frequencies.push(
            fields[0]
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("{} row {} bad frequency", path.display(), index + 1))?,
        );
        spl_db.push(
            fields[1]
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("{} row {} bad SPL", path.display(), index + 1))?,
        );
    }
    if frequencies.len() < 2
        || frequencies
            .windows(2)
            .any(|pair| pair[1] <= pair[0] || !pair[0].is_finite() || pair[0] <= 0.0)
        || spl_db.iter().any(|value| !value.is_finite())
    {
        return Err(format!("{} is not a clean increasing REW curve", path.display()).into());
    }
    Ok((frequencies, spl_db))
}

fn interpolate_db(frequencies: &[f64], values: &[f64], target_hz: f64) -> CaseResult<f64> {
    let first = frequencies[0];
    let last = frequencies[frequencies.len() - 1];
    if !target_hz.is_finite() || target_hz < first || target_hz > last {
        return Err(
            format!("frequency {target_hz} Hz outside measured {first}-{last} Hz range").into(),
        );
    }
    let upper = frequencies.partition_point(|value| *value <= target_hz);
    if upper == 0 {
        return Ok(values[0]);
    }
    if upper >= frequencies.len() {
        return Ok(values[values.len() - 1]);
    }
    let weight = (target_hz.ln() - frequencies[upper - 1].ln())
        / (frequencies[upper].ln() - frequencies[upper - 1].ln());
    Ok(values[upper - 1] + (values[upper] - values[upper - 1]) * weight)
}

/// Power-average measured SPL files onto the simulation grid.
fn measured_curve_db(
    measured_dir: &Path,
    files: &[String],
    grid_hz: &[f64],
) -> CaseResult<Vec<f64>> {
    if files.is_empty() {
        return Err("curve has no measured files".into());
    }
    let mut power_sum = vec![0.0_f64; grid_hz.len()];
    for file in files {
        let (frequencies, spl_db) = parse_rew_spl(&measured_dir.join(file))?;
        for (index, &frequency) in grid_hz.iter().enumerate() {
            let db = interpolate_db(&frequencies, &spl_db, frequency)?;
            power_sum[index] += 10.0_f64.powf(db / 10.0);
        }
    }
    let count = files.len() as f64;
    Ok(power_sum
        .into_iter()
        .map(|sum| 10.0 * (sum / count).log10())
        .collect())
}

fn predicted_spl_db(
    output: &SimulationOutput,
    source_index: usize,
    listener_indices: &[usize],
) -> Vec<f64> {
    output
        .frequencies
        .iter()
        .enumerate()
        .map(|(frequency_index, _)| {
            let mean_square = listener_indices
                .iter()
                .map(|&listener| {
                    let pressure = output.pressures[source_index][listener][frequency_index];
                    pressure.norm_sqr()
                })
                .sum::<f64>()
                / listener_indices.len() as f64;
            // peak_pressure_to_spl takes a phasor; the spatial average
            // is a mean-square, so convert through its RMS magnitude.
            peak_pressure_to_spl(num_complex::Complex64::new(mean_square.sqrt(), 0.0))
        })
        .collect()
}

fn main() -> CaseResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: room_held_out_case case.json measured-dir bundle-dir".into());
    }
    let case_path = PathBuf::from(&args[0]);
    let measured_dir = PathBuf::from(&args[1]);
    let bundle_dir = PathBuf::from(&args[2]);
    let case: CaseDescriptor = serde_json::from_slice(&std::fs::read(&case_path)?)?;
    if case.schema_version != 1 || case.sources.is_empty() || case.held_out_curves.is_empty() {
        return Err("case descriptor is incomplete".into());
    }
    std::fs::create_dir_all(&bundle_dir)?;

    // Freeze before solving: canonical descriptor + this source file.
    let source_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/room_held_out_case.rs");
    let model_input = serde_json::json!({
        "descriptor": case,
        "example_source_sha256": sha256_hex(&std::fs::read(&source_path)?),
    });
    let model_input_bytes = serde_json::to_vec(&model_input)?;
    std::fs::write(bundle_dir.join("room_model_input.json"), &model_input_bytes)?;
    let model_input_sha256 = sha256_hex(&model_input_bytes);
    eprintln!("Frozen model_input_sha256={model_input_sha256}");
    let case: CaseDescriptor = serde_json::from_value(model_input["descriptor"].clone())?;

    let mlp = Point3D::new(
        case.listeners.mlp_m[0],
        case.listeners.mlp_m[1],
        case.listeners.mlp_m[2],
    );
    let mut listening_positions = vec![mlp];
    for offset in &case.listeners.cluster_offsets_m {
        listening_positions.push(Point3D::new(
            mlp.x + offset[0],
            mlp.y + offset[1],
            mlp.z + offset[2],
        ));
    }
    let cluster_indices: Vec<usize> = (1..listening_positions.len()).collect();
    let sources: Vec<Source> = case
        .sources
        .iter()
        .map(|spec| {
            let source = Source::omnidirectional(
                Point3D::new(spec.position_m[0], spec.position_m[1], spec.position_m[2]),
                spec.amplitude,
            )
            .with_name(spec.name.clone());
            match spec.highpass_hz {
                Some(cutoff_hz) => source.with_crossover(CrossoverFilter::Highpass {
                    cutoff_freq: cutoff_hz,
                    order: spec.highpass_order,
                }),
                None => source,
            }
        })
        .collect();
    let mut simulation = RoomSimulation::with_frequencies_spaced(
        RoomGeometry::Rectangular(RectangularRoom::new(
            case.room.width_m,
            case.room.depth_m,
            case.room.height_m,
        )),
        sources,
        listening_positions,
        case.frequencies.min_hz,
        case.frequencies.max_hz,
        case.frequencies.points,
        FrequencySpacing::Log,
    );
    // Air density of the FEM medium convention (1.204 kg/m3 at 20 C).
    let rho_c = 1.204 * case.speed_of_sound_m_per_s;
    let wall = SurfaceConfig::Impedance {
        real: impedance_for_alpha(case.boundaries.alpha, rho_c),
        imag: 0.0,
    };
    simulation.boundaries = BoundaryConfig {
        floor: wall.clone(),
        ceiling: wall.clone(),
        walls: wall,
        ..Default::default()
    };
    simulation.speed_of_sound = case.speed_of_sound_m_per_s;

    let mesh_config = FemMeshConfig {
        elements_per_wavelength: case.elements_per_wavelength,
        ..Default::default()
    };
    eprintln!(
        "Running room FEM: {} sources x {} listeners x {} frequencies...",
        case.sources.len(),
        simulation.listening_positions.len(),
        simulation.frequencies.len()
    );
    let output = run_fem_with_mesh(&simulation, &mesh_config)?;
    output.validate_layout()?;
    if output
        .provenance
        .iter()
        .any(|provenance| *provenance != FrequencyProvenance::Solved)
    {
        return Err("FEM output contains non-solved frequencies; refusing to attest".into());
    }
    let grid_hz = output.frequencies.clone();
    let source_index = |name: &str| -> CaseResult<usize> {
        case.sources
            .iter()
            .position(|spec| spec.name == name)
            .ok_or_else(|| format!("unknown source {name}").into())
    };

    // One broadband level scalar from the calibration transfer only.
    let calibration_measured = measured_curve_db(
        &measured_dir,
        std::slice::from_ref(&case.calibration.measured_file),
        &grid_hz,
    )?;
    let calibration_predicted =
        predicted_spl_db(&output, source_index(&case.calibration.source)?, &[0]);
    let level_offset_db = calibration_measured
        .iter()
        .zip(&calibration_predicted)
        .map(|(measured, predicted)| measured - predicted)
        .sum::<f64>()
        / grid_hz.len() as f64;
    eprintln!(
        "Calibration {} level offset {:+.2} dB (applied to all predicted curves)",
        case.calibration.curve, level_offset_db
    );
    std::fs::write(
        bundle_dir.join("calibration.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "curve": case.calibration.curve,
            "measured_file": case.calibration.measured_file,
            "level_offset_db": level_offset_db,
            "frequencies_hz": grid_hz,
            "measured_db": calibration_measured,
            "predicted_db_after_offset": calibration_predicted
                .iter()
                .map(|db| db + level_offset_db)
                .collect::<Vec<_>>(),
            "note": case.calibration.note,
        }))?,
    )?;

    let mut header = String::from("frequency_hz");
    let mut columns: Vec<Vec<f64>> = vec![grid_hz.clone()];
    for curve in &case.held_out_curves {
        let measured = measured_curve_db(&measured_dir, &curve.measured_files, &grid_hz)?;
        let listener_indices: &[usize] = match curve.listeners.as_str() {
            "mlp" => &[0],
            "cluster" => &cluster_indices,
            other => return Err(format!("unknown listener group {other}").into()),
        };
        let predicted: Vec<f64> =
            predicted_spl_db(&output, source_index(&curve.source)?, listener_indices)
                .into_iter()
                .map(|db| db + level_offset_db)
                .collect();
        header.push_str(&format!(
            ",measured_{}_db,predicted_{}_db",
            curve.name, curve.name
        ));
        columns.push(measured);
        columns.push(predicted);
    }
    let mut csv = format!("{header}\n");
    for row in 0..grid_hz.len() {
        let values: Vec<String> = columns
            .iter()
            .map(|column| format!("{:.6}", column[row]))
            .collect();
        csv.push_str(&values.join(","));
        csv.push('\n');
    }
    let csv_bytes = csv.as_bytes();
    std::fs::write(bundle_dir.join("curves.csv"), csv_bytes)?;
    let attestation = Attestation {
        dataset_id: case.dataset_id.clone(),
        model_input_sha256,
        prediction_sha256: sha256_hex(csv_bytes),
    };
    std::fs::write(
        bundle_dir.join("attestation.json"),
        serde_json::to_vec_pretty(&attestation)?,
    )?;
    println!(
        "Wrote {} (attestation {})",
        bundle_dir.join("curves.csv").display(),
        attestation.prediction_sha256
    );
    Ok(())
}
