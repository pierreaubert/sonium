//! Replay a resolved guide under an explicit cold driver model or assumed demonstration.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker::guide_driver;
use sonium_sim_speaker_modeling::{SpeakerDriverStudy, driver_model::DriverModel};
use sonium_speaker_contract::guide::GuideRun;
use std::{error::Error, io::Read, path::Path};

fn read(path: &Path, limit: u64) -> Result<String, Box<dyn Error>> {
    if !std::fs::metadata(path)?.is_file() || std::fs::metadata(path)?.len() > limit {
        return Err("Input must be a regular file within the declared byte limit".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("Input exceeds byte limit".into());
    }
    Ok(String::from_utf8(bytes)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err(
            "Usage: guide_driver_reference GUIDE_RUN.json DRIVER_MODEL.json|--assumed-demo; or --verify ARCHIVE.json".into(),
        );
    }
    if args[0] == "--verify" {
        // Includes the escaped original basis/model strings and materialized fields.
        let archive: sonium_speaker_contract::guide_driver::Archive =
            serde_json::from_str(&read(Path::new(&args[1]), 256 * 1024 * 1024)?)?;
        guide_driver::verify_archive(&archive)?;
        let response = archive.response;
        println!(
            "{}",
            serde_json::to_string(
                &serde_json::json!({"verified":true,"frequency_states":response.points.len(),"basis_sha256":response.basis_sha256,"driver_sha256":response.driver_sha256,"new_pde_states":0})
            )?
        );
        return Ok(());
    }
    // Consistent with other retained guide readers; driver tables have a smaller bound.
    let basis_json = read(Path::new(&args[0]), 64 * 1024 * 1024)?;
    let basis: GuideRun = serde_json::from_str(&basis_json)?;
    basis.validate()?;
    let (driver_json, assumed_study) = if args[1] == "--assumed-demo" {
        let mut study = SpeakerDriverStudy::detailed_frequency_domain_driver();
        study.name = "Assumed matched-area small-signal piston; not identified L150 data".into();
        study.geometry.diaphragm_radius_m =
            (basis.result.source_area_m2 / std::f64::consts::PI).sqrt();
        study.geometry.voice_coil_radius_m = study.geometry.diaphragm_radius_m * 0.5;
        study.voice_coil.resistance_ohm = 4.6;
        study.voice_coil.inductance_h = 50e-6;
        study.voice_coil.bl_tm = 2.3;
        study.moving_system.moving_mass_kg = 0.4e-3;
        study.moving_system.mechanical_resistance_kg_per_s = 0.8;
        study.moving_system.stiffness_n_per_m = 1. / 78e-6;
        study.frequency_hz = basis.result.study.frequencies_hz.clone();
        study.acoustic_medium.density_kg_per_m3 = basis.result.study.air_density_kg_per_m3;
        study.acoustic_medium.sound_speed_m_per_s = basis.result.study.sound_speed_m_per_s;
        let model = DriverModel::from_study(&study)?;
        (serde_json::to_string_pretty(&model)?, Some(study))
    } else {
        (read(Path::new(&args[1]), 16 * 1024 * 1024)?, None)
    };
    let driver: DriverModel = serde_json::from_str(&driver_json)?;
    let response = guide_driver::solve(&basis, &driver)?;
    // Stdout only: callers select a separate artifact destination explicitly.
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "basis_json": basis_json,
            "basis_raw_sha256": format!("{:x}", Sha256::digest(basis_json.as_bytes())),
            "driver_json": driver_json,
            "driver_raw_sha256": format!("{:x}", Sha256::digest(driver_json.as_bytes())),
            "assumed_driver_study": assumed_study,
            "scope": "Cold planar piston load feedback by linear reuse of an existing acoustic basis; no new PDE states or hardware validation. --assumed-demo parameters are declared assumptions, not L150 measurements.",
            "response": response,
        }))?
    );
    Ok(())
}
