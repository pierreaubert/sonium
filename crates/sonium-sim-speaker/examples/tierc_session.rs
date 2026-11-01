//! Freeze one Tier C measurement session into a model input.
//!
//! Implements the characterization/freeze half of
//! `fixtures/tierc/PROTOCOL.md`: given a session directory holding
//! `session.md` (the human record), `geometry.json` (caliper
//! geometry and per-driver sweep assignments), and the raw
//! impedance text exports it references, this tool extracts
//! Thiele-Small parameters per driver, enforces the protocol's
//! ≤ 5% impedance-fit-residual gate (10–500 Hz), and writes the
//! frozen `model_input.json` plus an `extraction_report.json`.
//!
//! Freeze discipline: if `model_input.json` already exists with
//! different contents, the tool refuses to overwrite it — a changed
//! input is a new session, per the protocol. The tool prints the
//! SHA-256 of every session file for the `session.md` hash table
//! and warns when the frozen model hash is not recorded there.
//!
//! Usage:
//! `cargo run --release -p sonium-sim-speaker --example tierc_session -- session-dir`

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};
use sonium_sim_speaker_modeling::ts_extraction::{
    AddedMassSweep, ExtractionInputs, ImpedanceSweep, ThieleSmallEstimate, estimate_thiele_small,
    sha256_hex,
};
use std::error::Error;
use std::path::{Path, PathBuf};

type SessionResult<T> = Result<T, Box<dyn Error>>;

/// Protocol gate: model impedance must match the measured sweep.
const MAX_FIT_RESIDUAL_FRACTION: f64 = 0.05;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CabinetGeometry {
    height_m: f64,
    width_m: f64,
    depth_m: f64,
    wall_m: f64,
    net_volume_m3: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PortGeometry {
    radius_m: f64,
    length_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DriverGeometry {
    name: String,
    sd_m2: f64,
    /// Baffle-centre-relative `[right, up, forward]` position in metres.
    position_m: [f64; 3],
    /// Multimeter DC resistance when measured.
    #[serde(default)]
    re_dc_ohm: Option<f64>,
    /// Free-air impedance text export, relative to the session dir.
    impedance_free_air: String,
    /// Added mass in kilograms (with `impedance_added_mass`).
    #[serde(default)]
    added_mass_kg: Option<f64>,
    /// Added-mass impedance text export, relative to the session dir.
    #[serde(default)]
    impedance_added_mass: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SessionGeometry {
    cabinet: CabinetGeometry,
    drivers: Vec<DriverGeometry>,
    #[serde(default)]
    port: Option<PortGeometry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DriverModelInput {
    name: String,
    sd_m2: f64,
    position_m: [f64; 3],
    thiele_small: ThieleSmallEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ModelInput {
    schema_version: u32,
    geometry: SessionGeometry,
    drivers: Vec<DriverModelInput>,
}

fn validate_geometry(geometry: &SessionGeometry) -> SessionResult<()> {
    let cabinet = &geometry.cabinet;
    if ![
        cabinet.height_m,
        cabinet.width_m,
        cabinet.depth_m,
        cabinet.wall_m,
        cabinet.net_volume_m3,
    ]
    .iter()
    .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err("cabinet geometry must be positive and finite".into());
    }
    if geometry.drivers.is_empty() {
        return Err("session geometry declares no drivers".into());
    }
    for driver in &geometry.drivers {
        if driver.name.trim().is_empty()
            || driver.sd_m2 <= 0.0
            || !driver.sd_m2.is_finite()
            || driver.position_m.iter().any(|value| !value.is_finite())
            || driver.position_m[0].abs() > cabinet.width_m / 2.0
            || driver.position_m[1].abs() > cabinet.height_m / 2.0
        {
            return Err(format!("driver {} geometry is invalid", driver.name).into());
        }
        match (&driver.added_mass_kg, &driver.impedance_added_mass) {
            (Some(_), Some(_)) | (None, None) => {}
            _ => {
                return Err(format!(
                    "driver {} must declare added mass and its sweep together",
                    driver.name
                )
                .into());
            }
        }
    }
    Ok(())
}

fn load_sweep(session_dir: &Path, relative: &str) -> SessionResult<ImpedanceSweep> {
    let text = std::fs::read_to_string(session_dir.join(relative))
        .map_err(|error| format!("cannot read sweep {relative}: {error}"))?;
    Ok(ImpedanceSweep::parse_text_export(&text)?)
}

fn main() -> SessionResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: tierc_session session-dir".into());
    }
    let session_dir = PathBuf::from(&args[0]);
    let session_md_path = session_dir.join("session.md");
    let session_md = std::fs::read_to_string(&session_md_path)
        .map_err(|error| format!("session.md is required by the Tier C protocol: {error}"))?;
    if session_md.trim().is_empty() {
        return Err("session.md is empty; the human record comes first".into());
    }
    let geometry: SessionGeometry =
        serde_json::from_slice(&std::fs::read(session_dir.join("geometry.json"))?)?;
    validate_geometry(&geometry)?;

    let mut drivers = Vec::with_capacity(geometry.drivers.len());
    let mut report = Vec::new();
    for driver in &geometry.drivers {
        let free_air = load_sweep(&session_dir, &driver.impedance_free_air)?;
        let added_mass = match (driver.added_mass_kg, &driver.impedance_added_mass) {
            (Some(mass), Some(file)) => Some(AddedMassSweep {
                added_mass_kg: mass,
                sweep: load_sweep(&session_dir, file)?,
            }),
            _ => None,
        };
        let estimate = estimate_thiele_small(&ExtractionInputs {
            free_air,
            sd_m2: driver.sd_m2,
            re_dc_ohm: driver.re_dc_ohm,
            added_mass,
            air_density_kg_per_m3: 1.204,
            sound_speed_m_per_s: 343.0,
        })?;
        match estimate.fit_residual_max_fraction_10_500hz {
            Some(residual) if residual <= MAX_FIT_RESIDUAL_FRACTION => {}
            Some(residual) => {
                return Err(format!(
                    "driver {} impedance fit residual {:.1}% exceeds the {:.0}% protocol gate; \
                     inspect the sweep before freezing",
                    driver.name,
                    residual * 100.0,
                    MAX_FIT_RESIDUAL_FRACTION * 100.0
                )
                .into());
            }
            None => {
                eprintln!(
                    "WARNING: driver {} has no added-mass sweep; Mms/BL/Vas and the fit-residual gate are unavailable",
                    driver.name
                );
            }
        }
        eprintln!(
            "{}: Re {:.2} ohm, Fs {:.1} Hz, Qms {:.2}, Qes {:.2}, Qts {:.2}, Le {:.3} mH{}",
            driver.name,
            estimate.re_ohm,
            estimate.fs_hz,
            estimate.qms,
            estimate.qes,
            estimate.qts,
            estimate.le_h * 1000.0,
            match estimate.bl_tm {
                Some(bl) => format!(
                    ", BL {bl:.2} T.m, Vas {:.2} L",
                    estimate.vas_m3.unwrap_or(0.0) * 1000.0
                ),
                None => String::new(),
            }
        );
        report.push(serde_json::json!({
            "driver": driver.name,
            "estimate": estimate,
        }));
        drivers.push(DriverModelInput {
            name: driver.name.clone(),
            sd_m2: driver.sd_m2,
            position_m: driver.position_m,
            thiele_small: estimate,
        });
    }

    let model_input = ModelInput {
        schema_version: 1,
        geometry,
        drivers,
    };
    let model_bytes = serde_json::to_vec(&model_input)?;
    let model_hash = sha256_hex(&model_bytes);
    let model_path = session_dir.join("model_input.json");
    if model_path.exists() {
        let existing = std::fs::read(&model_path)?;
        if existing != model_bytes {
            return Err("model_input.json already exists with different contents; \
                 a changed input is a new session (Tier C protocol)"
                .into());
        }
        eprintln!("model_input.json already frozen with identical contents");
    } else {
        std::fs::write(&model_path, &model_bytes)?;
        eprintln!("froze {}", model_path.display());
    }
    std::fs::write(
        session_dir.join("extraction_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;

    println!("model_input_sha256={model_hash}");
    println!("Session file hashes (record in session.md):");
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&session_dir)? {
        let path = entry?.path();
        if path.is_file() {
            files.push(path);
        } else if path.is_dir() {
            for nested in std::fs::read_dir(&path)? {
                let nested = nested?.path();
                if nested.is_file() {
                    files.push(nested);
                }
            }
        }
    }
    files.sort();
    for path in files {
        let relative = path
            .strip_prefix(&session_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        println!("{relative}  {}", sha256_hex(&std::fs::read(&path)?));
    }
    if !session_md.contains(&model_hash) {
        eprintln!("WARNING: session.md does not record model_input_sha256={model_hash} yet");
    }
    Ok(())
}
