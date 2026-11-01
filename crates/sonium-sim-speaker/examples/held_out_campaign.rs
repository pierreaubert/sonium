//! Run one held-out measured-validation campaign from its manifest.
//!
//! Usage:
//! `cargo run --release -p sonium-sim-speaker --example held_out_campaign -- manifest.json bundle-dir out-dir`
//!
//! The bundle directory holds one subdirectory per dataset id:
//! `predictions.json` (speaker prediction set whose provenance carries
//! `model_input_sha256=<hex>`), an optional `*_curves.csv` with
//! `sonium_<curve>_db` / `asr_<curve>_db` columns (speaker CEA-2034) or
//! `measured_<curve>_db` / `predicted_<curve>_db` columns (rooms, with
//! a companion `attestation.json`), and an optional
//! `mesh_convergence.json`. Measured speaker planes are read from the
//! manifest's frozen files after SHA-256 verification. The campaign
//! report (`report.json` + `REPORT.md`) is always written; the process
//! then exits non-zero unless the campaign passed in full.

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker::held_out_validation::{
    CampaignManifest, CurveBudget, DatasetEntry, DatasetKind, DatasetOutcome, DatasetRole,
    MeshConvergenceRecord, PredictionAttestation, RoomOutcome, SpeakerOutcome,
    attest_speaker_predictions, curve_budget, evaluate_campaign, sha256_hex,
    speaker_pressure_budgets, verify_measured_files,
};
use sonium_sim_speaker::measurement_reference::{
    SampleRole, SpeakerPredictionSet, compare_speaker_measurements,
};
use sonium_sim_speaker::spinorama_ingest::{measurement_set_from_planes, parse_spl_plane};
use sonium_sim_speaker_modeling::IndependentMeasurementMetadata;
use std::error::Error;
use std::path::{Path, PathBuf};

/// Relative tolerance for the complex gate on magnitude-only data:
/// `10^(1/20) − 1`, a 1 dB magnitude allowance. Phase is unmeasured in
/// spinorama exports, so this gate is expected to fail; it is run and
/// reported, never hidden.
const COMPLEX_GATE_RELATIVE_TOLERANCE: f64 = 0.122_018_454_301_963_3;

type CampaignResult<T> = Result<T, Box<dyn Error>>;

fn model_hash_from_provenance(provenance: &str) -> Result<String, Box<dyn Error>> {
    let token = "model_input_sha256=";
    let start = provenance
        .find(token)
        .ok_or("prediction provenance carries no model_input_sha256 token")?
        + token.len();
    let hash: String = provenance[start..]
        .chars()
        .take_while(|character| character.is_ascii_hexdigit())
        .collect();
    if hash.len() != 64 {
        return Err("prediction provenance model hash is malformed".into());
    }
    Ok(hash.to_ascii_lowercase())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> CampaignResult<T> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn optional_json<T: serde::de::DeserializeOwned>(path: &Path) -> CampaignResult<Option<T>> {
    if path.exists() {
        Ok(Some(read_json(path)?))
    } else {
        Ok(None)
    }
}

fn frozen_file(dataset: &DatasetEntry, manifest_dir: &Path, name: &str) -> CampaignResult<PathBuf> {
    dataset
        .measured_files
        .iter()
        .find(|file| file.path.ends_with(name))
        .map(|file| manifest_dir.join(&file.path))
        .ok_or_else(|| format!("dataset {} freezes no {name}", dataset.dataset_id).into())
}

fn parse_csv_table(text: &str) -> CampaignResult<(Vec<String>, Vec<Vec<f64>>)> {
    let mut lines = text.lines();
    let header: Vec<String> = lines
        .next()
        .ok_or("curves CSV is empty")?
        .split(',')
        .map(|field| field.trim().to_owned())
        .collect();
    let mut columns = vec![Vec::new(); header.len()];
    for (index, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != header.len() {
            return Err(format!("curves CSV row {} is ragged", index + 2).into());
        }
        for (column, field) in columns.iter_mut().zip(fields) {
            column.push(
                field
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("curves CSV row {} is not numeric", index + 2))?,
            );
        }
    }
    Ok((header, columns))
}

fn curve_budgets_from_csv(
    path: &Path,
    predicted_prefix: &str,
    measured_prefix: &str,
) -> CampaignResult<Vec<CurveBudget>> {
    let (header, columns) = parse_csv_table(&std::fs::read_to_string(path)?)?;
    let frequency_index = header
        .iter()
        .position(|name| name == "frequency_hz")
        .ok_or("curves CSV has no frequency_hz column")?;
    let mut budgets = Vec::new();
    for (index, name) in header.iter().enumerate() {
        let Some(curve) = name
            .strip_prefix(predicted_prefix)
            .and_then(|rest| rest.strip_suffix("_db"))
        else {
            continue;
        };
        let measured_name = format!("{measured_prefix}{curve}_db");
        let Some(measured_index) = header.iter().position(|name| name == &measured_name) else {
            continue;
        };
        let samples: Vec<(f64, f64, f64)> = columns[frequency_index]
            .iter()
            .zip(columns[measured_index].iter().zip(columns[index].iter()))
            .map(|(&frequency, (&measured, &predicted))| (frequency, measured, predicted))
            .collect();
        budgets.push(curve_budget(curve, &samples)?);
    }
    Ok(budgets)
}

fn first_csv_in(directory: &Path) -> CampaignResult<Option<PathBuf>> {
    if !directory.exists() {
        return Ok(None);
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "csv"))
        .collect();
    candidates.sort();
    Ok(candidates.into_iter().next())
}

fn speaker_outcome(
    dataset: &DatasetEntry,
    manifest_dir: &Path,
    bundle_dir: &Path,
) -> CampaignResult<Option<DatasetOutcome>> {
    let predictions_path = bundle_dir.join("predictions.json");
    if !predictions_path.exists() {
        return Ok(None);
    }
    let predicted: SpeakerPredictionSet = read_json(&predictions_path)?;
    if predicted.geometry_id != dataset.geometry_id {
        return Err(format!(
            "predictions for {} carry geometry {} not {}",
            dataset.dataset_id, predicted.geometry_id, dataset.geometry_id
        )
        .into());
    }
    let model_hash = model_hash_from_provenance(&predicted.provenance)?;
    let attestation = attest_speaker_predictions(&dataset.dataset_id, &model_hash, &predicted)?;

    let horizontal = parse_spl_plane(&std::fs::read_to_string(frozen_file(
        dataset,
        manifest_dir,
        "SPL Horizontal.txt",
    )?)?)?;
    let vertical = parse_spl_plane(&std::fs::read_to_string(frozen_file(
        dataset,
        manifest_dir,
        "SPL Vertical.txt",
    )?)?)?;
    let mut frequencies: Vec<f64> = Vec::new();
    for prediction in &predicted.observations {
        if !frequencies.contains(&prediction.frequency_hz) {
            frequencies.push(prediction.frequency_hz);
        }
    }
    let drive_voltage = predicted
        .observations
        .first()
        .ok_or("prediction set is empty")?
        .drive_voltage_rms_v;
    let role = match dataset.role {
        DatasetRole::Calibration => SampleRole::Calibration,
        DatasetRole::HeldOut => SampleRole::Validation,
    };
    let measured = measurement_set_from_planes(
        &horizontal,
        &vertical,
        &dataset.geometry_id,
        IndependentMeasurementMetadata {
            dataset_id: dataset.dataset_id.clone(),
            source: dataset.source.clone(),
            // Every speaker dataset in the current campaign is a
            // Klippel NFS spinorama export; a dataset acquired any
            // other way must extend this tool, not reuse the string.
            acquisition_method: "Klippel NFS spinorama text export (magnitude-only SPL)".into(),
        },
        role,
        drive_voltage,
        1.0,
        &frequencies,
        0.0,
        COMPLEX_GATE_RELATIVE_TOLERANCE,
    )?;
    let measurement_report = compare_speaker_measurements(&measured, &predicted)?;
    let pressure_budgets = speaker_pressure_budgets(&measured, &predicted)?;
    let curve_budgets = match first_csv_in(bundle_dir)? {
        Some(csv) => curve_budgets_from_csv(&csv, "sonium_", "asr_")?,
        None => Vec::new(),
    };
    let mesh_convergence: Option<MeshConvergenceRecord> =
        optional_json(&bundle_dir.join("mesh_convergence.json"))?;
    Ok(Some(DatasetOutcome::Speaker(Box::new(SpeakerOutcome {
        attestation,
        measurement_report,
        pressure_budgets,
        curve_budgets,
        mesh_convergence,
    }))))
}

fn room_outcome(
    dataset: &DatasetEntry,
    bundle_dir: &Path,
) -> CampaignResult<Option<DatasetOutcome>> {
    let Some(csv) = first_csv_in(bundle_dir)? else {
        return Ok(None);
    };
    let attestation: PredictionAttestation = read_json(&bundle_dir.join("attestation.json"))?;
    if attestation.dataset_id != dataset.dataset_id {
        return Err("room attestation names a different dataset".into());
    }
    if attestation.prediction_sha256 != sha256_hex(&std::fs::read(&csv)?) {
        return Err("room curve file does not match its attested prediction hash".into());
    }
    let curve_budgets = curve_budgets_from_csv(&csv, "predicted_", "measured_")?;
    let mesh_convergence: Option<MeshConvergenceRecord> =
        optional_json(&bundle_dir.join("mesh_convergence.json"))?;
    Ok(Some(DatasetOutcome::Room(RoomOutcome {
        attestation,
        curve_budgets,
        mesh_convergence,
    })))
}

fn main() -> CampaignResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: held_out_campaign manifest.json bundle-dir out-dir".into());
    }
    let manifest_path = PathBuf::from(&args[0]);
    let bundle_root = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let manifest_dir = manifest_path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let manifest: CampaignManifest = read_json(&manifest_path)?;
    manifest.validate()?;

    let mut outcomes = Vec::new();
    for dataset in &manifest.datasets {
        verify_measured_files(dataset, &manifest_dir)?;
        let bundle_dir = bundle_root.join(&dataset.dataset_id);
        let outcome = match dataset.kind {
            DatasetKind::Speaker => speaker_outcome(dataset, &manifest_dir, &bundle_dir)?,
            DatasetKind::Room => room_outcome(dataset, &bundle_dir)?,
        };
        if let Some(outcome) = outcome {
            outcomes.push(outcome);
        }
    }
    let report = evaluate_campaign(&manifest, &outcomes)?;
    std::fs::create_dir_all(&out_dir)?;
    std::fs::write(
        out_dir.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    std::fs::write(out_dir.join("REPORT.md"), report.to_markdown())?;
    println!(
        "Campaign {}: complete={} within-acceptance={} complete-speaker={} passed={}",
        report.campaign_id,
        report.campaign_complete,
        report.spl_budgets_within_acceptance,
        report.complete_speaker_evidence,
        report.campaign_passed,
    );
    if !report.campaign_passed {
        return Err("held-out campaign did not pass; see REPORT.md missing evidence".into());
    }
    Ok(())
}
