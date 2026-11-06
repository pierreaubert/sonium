//! Frozen Studio whole-speaker adaptation and execution-owned complete artifacts.

// Rust guideline compliant 2026-10-09

use crate::job_service::{ExecutionLease, JobProgress, JobStore, ReadyArtifact};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::{self as wire, Asset, Request, Run},
};
use std::{
    collections::BTreeSet,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

fn read(path: &Path, limit: usize) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > limit as u64 {
        return Err("Studio input must be a bounded regular UTF-8 file".into());
    }
    let mut source = String::new();
    file.take(limit as u64 + 1)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    if source.len() > limit {
        return Err("Studio input exceeds byte limit".into());
    }
    Ok(source)
}
fn resolved(base: &Path, source: &str) -> Result<PathBuf, String> {
    let path = if source == "~" || source.starts_with("~/") {
        PathBuf::from(std::env::var_os("HOME").ok_or("Cannot expand Studio home directory")?)
            .join(source.strip_prefix("~/").unwrap_or(""))
    } else if source.starts_with('~') {
        return Err(
            "Named-user home expansion is unsupported; supply the explicit original asset path"
                .into(),
        );
    } else {
        PathBuf::from(source)
    };
    base.join(path).canonicalize().map_err(|e| e.to_string())
}

/// Freeze all original JSON inputs relative to the reviewed original config.
///
/// # Errors
/// Rejects unsupported execution intent/overrides, invalid sources and missing assets.
pub fn freeze(path: &Path) -> Result<ProjectDocument, String> {
    let config_path = path.canonicalize().map_err(|e| e.to_string())?;
    let source_json = read(
        &config_path,
        sonium_speaker_contract::studio_config::MAX_CONFIG_BYTES,
    )?;
    let config = sonium_speaker_contract::studio_config::Config::parse(&source_json)?;
    let settings: wire::Settings =
        serde_json::from_value(config.effective["whole_speaker"].clone())
            .map_err(|e| e.to_string())?;
    if config.effective["study"] != "whole_speaker"
        || config.effective["execution"] != "local"
        || settings.executable_path.is_some()
    {
        return Err("Bundled whole-speaker preparation requires explicit local whole_speaker intent without a custom executable override; no fallback is applied".into());
    }
    let mut assets = std::collections::BTreeMap::new();
    for role in wire::ASSET_ROLES {
        if let Some(source) = config.effective["whole_speaker"][role]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            let path = resolved(
                config_path
                    .parent()
                    .ok_or("Original config directory missing")?,
                source,
            )?;
            let source_json = read(&path, wire::MAX_ASSET_BYTES)?;
            let sha256 = format!("{:x}", Sha256::digest(source_json.as_bytes()));
            assets.insert(
                role.into(),
                Asset {
                    source_path: path
                        .to_str()
                        .ok_or("Studio asset path must be UTF-8")?
                        .into(),
                    source_json,
                    sha256,
                },
            );
        }
    }
    let request = Request {
        schema_version: 1,
        source_json,
        config_source_path: config_path
            .to_str()
            .ok_or("Studio config path must be UTF-8")?
            .into(),
        assets,
    };
    let document = wire::document(request)?;
    if serde_json::to_vec_pretty(&document)
        .map_err(|e| e.to_string())?
        .len()
        > sonium_speaker_contract::report_bundle::MAX_REPORT_INPUT_BYTES
    {
        return Err("Frozen whole-speaker project exceeds canonical snapshot budget".into());
    }
    Ok(document)
}

/// Map every scientific Studio control to the original CLI argument parser.
///
/// # Errors
/// Rejects invalid sources or paths that cannot be represented by the native CLI.
pub fn arguments(request: &Request, output: &Path) -> Result<Vec<String>, String> {
    let s = request.settings()?;
    let mut args = vec![
        "--output".into(),
        output
            .to_str()
            .ok_or("Native output path must be UTF-8")?
            .into(),
        "--frequencies".into(),
        s.frequencies_hz
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        "--voltage".into(),
        s.voltage_rms_v.to_string(),
        "--progress-json".into(),
    ];
    if let Some(geometry) = &s.resolved_geometry {
        args.extend([
            "--resolved-geometry-json".into(),
            serde_json::to_string(geometry).map_err(|e| e.to_string())?,
        ]);
    }
    for (flag, value) in [
        ("--structural-radial-cells", s.structural_radial_cells),
        ("--structural-axial-cells", s.structural_axial_cells),
    ] {
        if let Some(value) = value {
            args.extend([flag.into(), value.to_string()]);
        }
    }
    if let Some(cells) = s.acoustic_cells_per_interval {
        args.extend(["--acoustic-interval-cells".into(), cells.to_string()]);
    }
    if let Some(reference) = s.pml_reference_hz {
        args.extend(["--pml-reference-frequency".into(), reference.to_string()]);
    }
    if s.spatial_only {
        args.push("--spatial-only".into());
    }
    if s.spatial_reference {
        args.push("--spatial-reference".into());
    }
    if !s.spatial_source.is_legacy() {
        args.extend([
            "--spatial-source".into(),
            s.spatial_source.argument().into(),
        ]);
    }
    if s.quick {
        args.push("--quick".into());
    }
    if s.with_sector_3d {
        args.push("--with-sector-3d".into());
    }
    if !s.acoustic_feedback {
        args.push("--no-acoustic-feedback".into());
    }
    for (flag, value) in [
        ("--minimum-impedance", s.minimum_impedance_ohm),
        ("--maximum-excursion", s.maximum_excursion_m),
    ] {
        if let Some(value) = value {
            args.extend([flag.into(), value.to_string()]);
        }
    }
    for (role, flag) in [
        ("driver_model_path", "--driver-model"),
        ("calibration_data_path", "--calibration-data"),
        ("calibration_tolerances_path", "--calibration-tolerances"),
        ("motor_completion_input_path", "--motor-completion-input"),
        ("port_noise_input_path", "--port-noise-input"),
    ] {
        if request.assets.contains_key(role) {
            args.extend([
                flag.into(),
                output
                    .join(format!("studio-input-{role}.json"))
                    .to_str()
                    .ok_or("Native input path must be UTF-8")?
                    .into(),
            ]);
        }
    }
    if let Some(large) = s.large_signal {
        for (flag, value) in [
            ("--large-signal-frequency", large.frequency_hz.to_string()),
            (
                "--large-signal-voltages",
                large
                    .voltages_rms_v
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            ("--large-signal-duration", large.duration_s.to_string()),
            (
                "--large-signal-samples-per-period",
                large.samples_per_period.to_string(),
            ),
            (
                "--port-loss-coefficient",
                large.port_loss_coefficient.to_string(),
            ),
            (
                "--secondary-voltage-ratio",
                large.secondary_voltage_ratio.to_string(),
            ),
        ] {
            args.extend([flag.into(), value]);
        }
        if let Some(value) = large.secondary_frequency_hz {
            args.extend(["--secondary-frequency".into(), value.to_string()]);
        }
    }
    Ok(args)
}

// Keep scratch flat so the existing supervisor can safely recover it after
// process termination. On ordinary errors remove only files created here.
struct Scratch {
    directory: PathBuf,
    retained: BTreeSet<PathBuf>,
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if let Ok(entries) = std::fs::read_dir(&self.directory) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|t| t.is_file())
                    && !self.retained.contains(&entry.path())
                {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
}

/// Complete result or verified completed substage of a failed parent study.
#[derive(Debug)]
pub enum Outcome {
    Complete(Run),
    Failed(sonium_speaker_contract::studio_partial::Partial),
}

/// Run the original native pipeline and seal every original output file.
///
/// # Errors
/// Rejects foreign jobs/owners, changed snapshots, original numerical/calibration
/// failures and incomplete/oversized output. The isolated worker owns cancellation.
pub fn execute_staged<'owner>(
    store: &JobStore,
    owner: &'owner ExecutionLease,
    id: &str,
    document: &ProjectDocument,
    study_id: &str,
    progress: Arc<Mutex<Option<JobProgress>>>,
) -> Result<(ReadyArtifact<'owner>, Outcome), String> {
    document
        .execution_worker(study_id)
        .map_err(|e| e.to_string())?;
    let request = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .and_then(|s| s.inputs.as_ref())
        .and_then(|i| {
            if let StudyInputs::StudioWholeSpeaker { request } = i {
                Some(request)
            } else {
                None
            }
        })
        .ok_or("Frozen whole-speaker study missing")?;
    let record = store.load(id).map_err(|e| e.to_string())?;
    let raw = read(
        &store.root().join(id).join("input.snapshot"),
        sonium_speaker_contract::report_bundle::MAX_REPORT_INPUT_BYTES,
    )?;
    if record.study_id != study_id
        || record.input_hash != format!("{:x}", Sha256::digest(raw.as_bytes()))
        || ProjectDocument::decode(&raw).map_err(|e| e.to_string())? != *document
    {
        return Err("Whole-speaker execution differs from immutable owning job".into());
    }
    let mut stage = store.stage_artifact(owner, id).map_err(|e| e.to_string())?;
    let directory = store.root().join(id).join(".artifact-staging");
    let retained = std::fs::read_dir(&directory)
        .map_err(|e| e.to_string())?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<BTreeSet<_>, _>>()
        .map_err(|e| e.to_string())?;
    if retained.len() != 1 {
        return Err(
            "Whole-speaker private staging must initially contain only its owned object".into(),
        );
    }
    let scratch = Scratch {
        directory: directory.clone(),
        retained,
    };
    let mut exclude = scratch.retained.clone();
    for (role, asset) in &request.assets {
        let path = directory.join(format!("studio-input-{role}.json"));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| e.to_string())?;
        file.write_all(asset.source_json.as_bytes())
            .map_err(|e| e.to_string())?;
        exclude.insert(path);
    }
    let failure =
        crate::whole_speaker::execute(arguments(request, &directory)?, Some(progress.clone()))
            .err()
            .map(|e| e.to_string());
    let checkpoint = if let Some(error) = &failure {
        let path = directory.join(sonium_speaker_contract::studio_partial::CHECKPOINT);
        if !path.is_file() {
            return Err(error.clone());
        }
        let raw = read(&path, 4 * 1024 * 1024)
            .map_err(|e| format!("{error}; completed spatial evidence unavailable: {e}"))?;
        let value: sonium_speaker_contract::studio_partial::Stage = serde_json::from_str(&raw)
            .map_err(|e| format!("{error}; completed spatial checkpoint invalid: {e}"))?;
        Some((raw, value))
    } else {
        None
    };
    let mut paths = std::fs::read_dir(&directory)
        .map_err(|e| e.to_string())?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    paths.sort();
    let mut total = Sha256::new();
    let mut object_bytes = 0u64;
    let mut files = Vec::new();
    let mut buffer = [0u8; 64 * 1024];
    for path in paths
        .into_iter()
        .filter(|p| !exclude.contains(p))
        .filter(|p| {
            checkpoint.as_ref().is_none_or(|(_, stage)| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n == sonium_speaker_contract::studio_partial::CHECKPOINT
                        || stage.members.iter().any(|m| m == n)
                })
            })
        })
    {
        let metadata = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if !metadata.file_type().is_file() || metadata.len() == 0 {
            return Err(
                "Native whole-speaker artifacts must be nonempty regular flat files".into(),
            );
        }
        let offset = object_bytes;
        let mut hash = Sha256::new();
        let mut input = std::fs::File::open(&path).map_err(|e| e.to_string())?;
        loop {
            let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            object_bytes = object_bytes
                .checked_add(n as u64)
                .filter(|n| *n <= wire::MAX_OBJECT_BYTES)
                .ok_or("Whole-speaker artifacts exceed object budget")?;
            hash.update(&buffer[..n]);
            total.update(&buffer[..n]);
            stage
                .writer()
                .write_all(&buffer[..n])
                .map_err(|e| e.to_string())?;
        }
        if object_bytes - offset != metadata.len() {
            return Err("Native whole-speaker artifact changed while sealing".into());
        }
        files.push(wire::File {
            name: path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or("Native artifact name must be UTF-8")?
                .into(),
            offset,
            bytes: metadata.len(),
            sha256: format!("{:x}", hash.finalize()),
        });
    }
    if let (Some(error), Some((stage_json, checkpoint))) = (failure, checkpoint) {
        use sonium_speaker_contract::studio_partial::{self, Partial};
        let partial = Partial {
            format: studio_partial::FORMAT.into(),
            schema_version: 1,
            diagnostic_only: true,
            job_id: id.into(),
            input_sha256: record.input_hash.clone(),
            canonical_document_sha256: format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
            ),
            study_id: study_id.into(),
            request_sha256: request.sha256()?,
            error,
            failure_phase: progress
                .lock()
                .ok()
                .and_then(|p| p.as_ref().map(|p| p.phase.clone())),
            stage_json,
            object_sha256: format!("{:x}", total.finalize()),
            object_bytes,
            files,
            scope: studio_partial::SCOPE.into(),
        };
        partial.validate(document, raw.as_bytes())?;
        sonium_speaker_contract::spatial_source::verify(
            &checkpoint.spatial_reference,
            &partial.files,
            |name, limit| read(&directory.join(name), limit).map(String::into_bytes),
        )?;
        partial.object_manifest().copy_file(
            stage.reader().map_err(|e| e.to_string())?,
            None,
            std::io::sink(),
        )?;
        let ready = stage
            .seal(&partial.object_sha256, partial.object_bytes)
            .map_err(|e| e.to_string())?;
        drop(scratch);
        return Ok((ready, Outcome::Failed(partial)));
    }
    let settings = request.settings()?;
    let run=Run{format:if settings.spatial_only { sonium_speaker_contract::studio_spatial::FORMAT } else { wire::FORMAT }.into(),schema_version:1,canonical_document_sha256:format!("{:x}",Sha256::digest(serde_json::to_vec(document).map_err(|e|e.to_string())?)),study_id:study_id.into(),request_sha256:request.sha256()?,report_json:read(&directory.join("whole-speaker-report.json"),4*1024*1024)?,object_sha256:format!("{:x}",total.finalize()),object_bytes,files,scope:if settings.spatial_only { sonium_speaker_contract::studio_spatial::SCOPE } else { "Native whole-speaker template: complete cylindrical PML, closed variational radiation, final-state QA and power-conjugate scalar transfer; separate lumped optional stages. Original artifact bytes retained. Mesh/material/measurement and L150 qualification remain unassessed." }.into()};
    run.validate(request)?;
    if let Some(reference) = serde_json::from_str::<serde_json::Value>(&run.report_json)
        .map_err(|e| e.to_string())?
        .get("spatial_reference")
    {
        let reference: sonium_speaker_contract::spatial_reference::Report =
            serde_json::from_value(reference.clone()).map_err(|e| e.to_string())?;
        sonium_speaker_contract::spatial_source::verify(&reference, &run.files, |name, limit| {
            read(&directory.join(name), limit).map(String::into_bytes)
        })?;
    }
    run.copy_file(
        stage.reader().map_err(|e| e.to_string())?,
        None,
        std::io::sink(),
    )?;
    let ready = stage
        .seal(&run.object_sha256, run.object_bytes)
        .map_err(|e| e.to_string())?;
    drop(scratch);
    Ok((ready, Outcome::Complete(run)))
}
