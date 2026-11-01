//! Held-out measured validation campaigns for the product spine.
//!
//! A campaign is a set of independently measured datasets split at the
//! dataset level into calibration data (which the model may be tuned
//! on) and held-out data (which it may not). The model input is frozen
//! by SHA-256 before any held-out comparison is accepted, and every
//! prediction carries an attestation binding it to that frozen input.
//! Error budgets are reported as decibel percentiles per ISO 266
//! third-octave band: for each band, the signed median bias and the
//! p50/p90/p95/max of `|ΔdB|`, both raw and after removing the single
//! broadband sensitivity offset (reported separately, never fitted per
//! band or per curve beyond that one number).
//!
//! Boundaries, stated once: spinorama-style measurements are
//! magnitude-only, so speaker budgets here are SPL-magnitude budgets.
//! The complex per-observation gate in
//! [`crate::measurement_reference::compare_speaker_measurements`] still
//! runs and its `complete_speaker_passed` verdict (all six observables,
//! complex agreement) is reported separately; a campaign cannot pass
//! on magnitude budgets alone. Missing datasets, missing observables,
//! and missing mesh-convergence records are listed in
//! [`CampaignReport::missing_evidence`] — the campaign fails closed,
//! it never silently shrinks to whatever evidence happens to exist.

// Rust guideline compliant 2026-02-21

use crate::measurement_reference::{
    SampleRole, SpeakerMeasurementReport, SpeakerMeasurementSet, SpeakerObservable,
    SpeakerPredictionSet,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Nominal ISO 266 third-octave band centre frequencies, 20 Hz–20 kHz.
///
/// Samples are assigned to the nearest centre in log2 frequency when
/// within a sixth of an octave; these rounded centres (not exact
/// `1000·2^(n/3)` values) are the labels measurement reports print.
pub const THIRD_OCTAVE_CENTERS_HZ: [f64; 31] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
];

/// Index of the third-octave band containing `frequency_hz`, if any.
///
/// Returns `None` for non-positive, non-finite, or out-of-coverage
/// frequencies (below `20/2^(1/6)` Hz or above `20000·2^(1/6)` Hz).
pub fn third_octave_band_index(frequency_hz: f64) -> Option<usize> {
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for (index, center) in THIRD_OCTAVE_CENTERS_HZ.iter().enumerate() {
        let distance = (frequency_hz / center).log2().abs();
        if distance <= 1.0 / 6.0 + 1.0e-12 && best.is_none_or(|(_, current)| distance < current) {
            best = Some((index, distance));
        }
    }
    best.map(|(index, _)| index)
}

/// Decibel error statistics for one third-octave band.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BandErrorBudget {
    /// Nominal band centre frequency in Hz.
    pub center_hz: f64,
    /// Number of `(predicted − measured)` samples in the band.
    pub samples: usize,
    /// Median signed error in dB (positive: prediction above measurement).
    pub bias_median_db: f64,
    /// Mean absolute error in dB.
    pub mae_db: f64,
    /// 50th percentile of `|error|` in dB (nearest-rank).
    pub p50_abs_db: f64,
    /// 90th percentile of `|error|` in dB (nearest-rank).
    pub p90_abs_db: f64,
    /// 95th percentile of `|error|` in dB (nearest-rank).
    pub p95_abs_db: f64,
    /// Largest `|error|` in dB.
    pub max_abs_db: f64,
}

/// Band budgets for one sample-role slice, raw and shape-only.
///
/// `shape` budgets are computed after subtracting the single broadband
/// offset (the mean signed error over all samples in the slice). The
/// offset is a reported sensitivity difference, not a fitted parameter:
/// raw budgets always remain the headline numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleBudgets {
    /// Number of samples in the slice.
    pub samples: usize,
    /// Mean signed error over the slice in dB.
    pub broadband_offset_db: f64,
    /// Per-band budgets of the raw signed errors.
    pub raw: Vec<BandErrorBudget>,
    /// Per-band budgets after removing `broadband_offset_db`.
    pub shape: Vec<BandErrorBudget>,
}

/// Speaker pressure budgets split by observation role.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PressureBudgets {
    /// Budgets over calibration-role pressure observations.
    pub calibration: RoleBudgets,
    /// Budgets over held-out (validation-role) pressure observations.
    pub held_out: RoleBudgets,
}

/// Band budgets for one named dB curve pair (CEA-2034 or room SPL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveBudget {
    /// Curve name as printed in the campaign report.
    pub curve: String,
    /// Budgets over the curve-pair samples (single role slice).
    pub budgets: RoleBudgets,
}

/// Compute per-band budgets from `(frequency_hz, delta_db)` samples.
///
/// Samples are pointwise decibel errors pooled into bands by their
/// sample frequency; these are percentiles of point errors, not
/// band-integrated power errors.
///
/// # Errors
/// Returns an error when a sample is non-finite or its frequency lies
/// outside third-octave coverage; such samples are never dropped
/// silently. An empty input yields an empty band list.
pub fn band_error_budgets(samples: &[(f64, f64)]) -> Result<Vec<BandErrorBudget>, String> {
    let mut by_band: Vec<Vec<f64>> = vec![Vec::new(); THIRD_OCTAVE_CENTERS_HZ.len()];
    for &(frequency_hz, delta_db) in samples {
        if !delta_db.is_finite() {
            return Err("error-budget sample delta is not finite".into());
        }
        let index = third_octave_band_index(frequency_hz).ok_or_else(|| {
            format!("frequency {frequency_hz} Hz is outside third-octave coverage")
        })?;
        by_band[index].push(delta_db);
    }
    let mut budgets = Vec::new();
    for (index, mut deltas) in by_band.into_iter().enumerate() {
        if deltas.is_empty() {
            continue;
        }
        deltas.sort_by(f64::total_cmp);
        let samples = deltas.len();
        let mae_db = deltas.iter().map(|delta| delta.abs()).sum::<f64>() / samples as f64;
        let mut absolute: Vec<f64> = deltas.iter().map(|delta| delta.abs()).collect();
        absolute.sort_by(f64::total_cmp);
        budgets.push(BandErrorBudget {
            center_hz: THIRD_OCTAVE_CENTERS_HZ[index],
            samples,
            bias_median_db: median(&deltas),
            mae_db,
            p50_abs_db: nearest_rank(&absolute, 0.50),
            p90_abs_db: nearest_rank(&absolute, 0.90),
            p95_abs_db: nearest_rank(&absolute, 0.95),
            max_abs_db: absolute[absolute.len() - 1],
        });
    }
    Ok(budgets)
}

fn median(sorted: &[f64]) -> f64 {
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

fn nearest_rank(sorted_absolute: &[f64], fraction: f64) -> f64 {
    let rank = (fraction * sorted_absolute.len() as f64).ceil() as usize;
    sorted_absolute[rank.clamp(1, sorted_absolute.len()) - 1]
}

fn role_budgets(samples: &[(f64, f64)]) -> Result<RoleBudgets, String> {
    let broadband_offset_db = if samples.is_empty() {
        0.0
    } else {
        samples.iter().map(|sample| sample.1).sum::<f64>() / samples.len() as f64
    };
    let shape_samples: Vec<(f64, f64)> = samples
        .iter()
        .map(|&(frequency, delta)| (frequency, delta - broadband_offset_db))
        .collect();
    Ok(RoleBudgets {
        samples: samples.len(),
        broadband_offset_db,
        raw: band_error_budgets(samples)?,
        shape: band_error_budgets(&shape_samples)?,
    })
}

/// Compute magnitude pressure budgets from paired speaker observations.
///
/// Only `PressureRmsPa` observations contribute; the error of each pair
/// is `20·log10(|predicted| / |measured|)` dB. Pairing and condition
/// checks mirror [`crate::measurement_reference::compare_speaker_measurements`]
/// for the pressure channel: duplicate ids, missing predictions, and
/// mismatched frequency/drive/position are errors. Run that function
/// as well for the complex all-observable gate.
///
/// # Errors
/// Returns an error on any pairing failure above, on a zero or
/// non-finite pressure magnitude, or on an out-of-coverage frequency.
pub fn speaker_pressure_budgets(
    measured: &SpeakerMeasurementSet,
    predicted: &SpeakerPredictionSet,
) -> Result<PressureBudgets, String> {
    if measured.geometry_id != predicted.geometry_id {
        return Err("measured and predicted geometry ids differ".into());
    }
    let mut ids = std::collections::BTreeSet::new();
    for prediction in &predicted.observations {
        if !ids.insert(prediction.id.as_str()) {
            return Err("duplicate prediction id".into());
        }
    }
    let mut calibration = Vec::new();
    let mut held_out = Vec::new();
    for sample in &measured.observations {
        if sample.observable != SpeakerObservable::PressureRmsPa {
            continue;
        }
        let prediction = predicted
            .observations
            .iter()
            .find(|candidate| candidate.id == sample.id)
            .ok_or_else(|| format!("missing prediction for {}", sample.id))?;
        if prediction.observable != sample.observable
            || prediction.frequency_hz != sample.frequency_hz
            || prediction.drive_voltage_rms_v != sample.drive_voltage_rms_v
            || prediction.position_m != sample.position_m
        {
            return Err(format!("prediction conditions differ for {}", sample.id));
        }
        let measured_magnitude = sample.value.norm();
        let predicted_magnitude = prediction.value.norm();
        if measured_magnitude <= 0.0
            || !measured_magnitude.is_finite()
            || predicted_magnitude <= 0.0
            || !predicted_magnitude.is_finite()
        {
            return Err(format!(
                "pressure magnitude for {} is not positive and finite",
                sample.id
            ));
        }
        let delta_db = 20.0 * (predicted_magnitude / measured_magnitude).log10();
        match sample.role {
            SampleRole::Calibration => calibration.push((sample.frequency_hz, delta_db)),
            SampleRole::Validation => held_out.push((sample.frequency_hz, delta_db)),
        }
    }
    Ok(PressureBudgets {
        calibration: role_budgets(&calibration)?,
        held_out: role_budgets(&held_out)?,
    })
}

/// Compute budgets for one measured/predicted dB curve pair.
///
/// Samples are `(frequency_hz, measured_db, predicted_db)` on an
/// already-common grid; grid alignment is the caller's responsibility
/// and any resampling must be declared there, not hidden here.
///
/// # Errors
/// Returns an error on an empty curve name, an empty sample list, a
/// non-finite sample, or an out-of-coverage frequency.
pub fn curve_budget(curve: &str, samples: &[(f64, f64, f64)]) -> Result<CurveBudget, String> {
    if curve.trim().is_empty() {
        return Err("curve budget needs a curve name".into());
    }
    if samples.is_empty() {
        return Err(format!("curve {curve} has no samples"));
    }
    let deltas: Vec<(f64, f64)> = samples
        .iter()
        .map(|&(frequency, measured_db, predicted_db)| (frequency, predicted_db - measured_db))
        .collect();
    Ok(CurveBudget {
        curve: curve.to_owned(),
        budgets: role_budgets(&deltas)?,
    })
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Kind of product-spine dataset in a campaign.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetKind {
    /// Anechoic loudspeaker measurement set (spinorama class).
    Speaker,
    /// Measured room response set.
    Room,
}

/// Whether a dataset may be used to tune the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetRole {
    /// May be tuned on; reported separately, never as validation.
    Calibration,
    /// Must not be tuned on; the validation evidence.
    HeldOut,
}

/// One frozen measured-data file with its expected SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredFile {
    /// Path relative to the campaign manifest directory.
    pub path: String,
    /// Lowercase hex SHA-256 recorded when the dataset was frozen.
    pub sha256: String,
}

/// One measured dataset declared in a campaign manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetEntry {
    /// Stable dataset identifier referenced by outcomes and `tuned_on`.
    pub dataset_id: String,
    /// Speaker or room dataset.
    pub kind: DatasetKind,
    /// Calibration or held-out role.
    pub role: DatasetRole,
    /// Geometry identifier the predictions must carry (speaker sets).
    pub geometry_id: String,
    /// Human-readable provenance: who measured what, and where published.
    pub source: String,
    /// Licence under which the measured files are redistributed here.
    pub licence: String,
    /// Frozen measured files, hash-verified before any comparison.
    pub measured_files: Vec<MeasuredFile>,
    /// Per-dataset frozen model-input SHA-256.
    ///
    /// Campaigns spanning several models (one per speaker design, a
    /// room model, …) freeze each model separately; when present this
    /// hash replaces the campaign-level freeze for this dataset's
    /// attestation check. Absent means the campaign freeze applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_input_sha256: Option<String>,
}

impl DatasetEntry {
    /// Model-input hash predictions for this dataset must attest to.
    pub fn expected_model_hash<'a>(&'a self, campaign: &'a CampaignManifest) -> &'a str {
        self.model_input_sha256
            .as_deref()
            .unwrap_or(&campaign.model_freeze.model_input_sha256)
    }
}

/// Frozen model-input declaration for one campaign.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFreeze {
    /// SHA-256 of the canonical model-input descriptor.
    pub model_input_sha256: String,
    /// Dataset ids the frozen model was tuned on (calibration only).
    pub tuned_on_dataset_ids: Vec<String>,
    /// What the frozen descriptor covers and how it was produced.
    pub freeze_note: String,
}

/// Pre-registered acceptance limits, fixed before outcomes are seen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AcceptanceLimits {
    /// Worst allowed per-band raw `p90 |ΔdB|` inside the band range.
    pub max_p90_abs_db: f64,
    /// Inclusive `[low, high]` Hz range over which the limit applies.
    pub band_range_hz: [f64; 2],
}

/// Versioned campaign manifest: datasets, freeze, and acceptance.
///
/// The manifest is written before predictions exist. Its `tuned_on`
/// list may name calibration datasets only; naming a held-out or
/// unknown dataset invalidates the manifest itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignManifest {
    /// Manifest schema version (currently 1).
    pub schema_version: u32,
    /// Stable campaign identifier printed in the report.
    pub campaign_id: String,
    /// Held-out speaker datasets required for a complete campaign.
    pub required_held_out_speakers: usize,
    /// Held-out room datasets required for a complete campaign.
    pub required_held_out_rooms: usize,
    /// Declared datasets in report order.
    pub datasets: Vec<DatasetEntry>,
    /// Frozen model-input declaration.
    pub model_freeze: ModelFreeze,
    /// Pre-registered acceptance limits.
    pub acceptance: AcceptanceLimits,
}

impl CampaignManifest {
    /// Validate manifest structure and the calibration/held-out split.
    ///
    /// # Errors
    /// Returns an error for an unsupported schema, blank identifiers,
    /// duplicate dataset ids, malformed hashes, an empty frozen-file
    /// list, a `tuned_on` entry that is held-out or unknown, or
    /// acceptance limits that are not positive and ordered.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.campaign_id.trim().is_empty() {
            return Err("campaign manifest has an unsupported schema or blank id".into());
        }
        if !is_sha256_hex(&self.model_freeze.model_input_sha256)
            || self.model_freeze.freeze_note.trim().is_empty()
        {
            return Err("model freeze needs a SHA-256 and a freeze note".into());
        }
        if !self.acceptance.max_p90_abs_db.is_finite()
            || self.acceptance.max_p90_abs_db <= 0.0
            || self.acceptance.band_range_hz[0] <= 0.0
            || self.acceptance.band_range_hz[1] <= self.acceptance.band_range_hz[0]
        {
            return Err("acceptance limits must be positive with an ordered band range".into());
        }
        let mut ids = std::collections::BTreeSet::new();
        for dataset in &self.datasets {
            if dataset.dataset_id.trim().is_empty()
                || dataset.geometry_id.trim().is_empty()
                || dataset.source.trim().is_empty()
                || dataset.licence.trim().is_empty()
                || dataset.measured_files.is_empty()
            {
                return Err(format!(
                    "dataset {} has blank provenance or no frozen files",
                    dataset.dataset_id
                ));
            }
            if !ids.insert(dataset.dataset_id.as_str()) {
                return Err(format!("duplicate dataset id {}", dataset.dataset_id));
            }
            for file in &dataset.measured_files {
                if file.path.trim().is_empty() || !is_sha256_hex(&file.sha256) {
                    return Err(format!(
                        "dataset {} file {} has a blank path or malformed SHA-256",
                        dataset.dataset_id, file.path
                    ));
                }
            }
            if let Some(hash) = &dataset.model_input_sha256
                && !is_sha256_hex(hash)
            {
                return Err(format!(
                    "dataset {} model freeze override is not a SHA-256",
                    dataset.dataset_id
                ));
            }
        }
        for tuned_on in &self.model_freeze.tuned_on_dataset_ids {
            match self
                .datasets
                .iter()
                .find(|dataset| &dataset.dataset_id == tuned_on)
            {
                Some(dataset) if dataset.role == DatasetRole::Calibration => {}
                Some(_) => {
                    return Err(format!(
                        "model was tuned on held-out dataset {tuned_on}; campaign is void"
                    ));
                }
                None => {
                    return Err(format!(
                        "model freeze names unknown tuned-on dataset {tuned_on}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Count declared held-out datasets of one kind.
    pub fn held_out_count(&self, kind: DatasetKind) -> usize {
        self.datasets
            .iter()
            .filter(|dataset| dataset.kind == kind && dataset.role == DatasetRole::HeldOut)
            .count()
    }
}

/// Verify every frozen measured file of one dataset against its hash.
///
/// File paths resolve against `base_dir` (the manifest directory).
///
/// # Errors
/// Returns an error when a file cannot be read or its SHA-256 differs
/// from the frozen manifest value.
pub fn verify_measured_files(
    dataset: &DatasetEntry,
    base_dir: &std::path::Path,
) -> Result<(), String> {
    for file in &dataset.measured_files {
        let path = base_dir.join(&file.path);
        let bytes = std::fs::read(&path)
            .map_err(|error| format!("cannot read frozen file {}: {error}", path.display()))?;
        let actual = sha256_hex(&bytes);
        if actual != file.sha256 {
            return Err(format!(
                "frozen file {} hashes to {actual}, manifest records {}",
                file.path, file.sha256
            ));
        }
    }
    Ok(())
}

/// Binding between one prediction artifact and the frozen model input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionAttestation {
    /// Dataset the predictions answer.
    pub dataset_id: String,
    /// SHA-256 of the model-input descriptor that produced them.
    pub model_input_sha256: String,
    /// SHA-256 of the canonical prediction-set JSON.
    pub prediction_sha256: String,
}

/// Attest one speaker prediction set against a frozen model input.
///
/// The prediction hash covers the serde JSON encoding of the set;
/// struct field order makes that encoding canonical for this schema.
///
/// # Errors
/// Returns an error when the model hash is malformed or the set
/// cannot be serialized.
pub fn attest_speaker_predictions(
    dataset_id: &str,
    model_input_sha256: &str,
    predicted: &SpeakerPredictionSet,
) -> Result<PredictionAttestation, String> {
    if !is_sha256_hex(model_input_sha256) {
        return Err("attestation needs a model-input SHA-256".into());
    }
    let bytes = serde_json::to_vec(predicted).map_err(|error| error.to_string())?;
    Ok(PredictionAttestation {
        dataset_id: dataset_id.to_owned(),
        model_input_sha256: model_input_sha256.to_owned(),
        prediction_sha256: sha256_hex(&bytes),
    })
}

/// Geometry/mesh convergence evidence attached to one dataset outcome.
///
/// `qoi_change_last_step_fraction` is the relative change of the
/// reported quantity of interest between the last two mesh refinement
/// levels. `None` means no refinement study was run, which the
/// campaign reports as missing evidence rather than a pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshConvergenceRecord {
    /// What was refined and which quantity of interest was tracked.
    pub description: String,
    /// Degrees of freedom of the production mesh, when known.
    pub dofs: Option<usize>,
    /// Relative QoI change between the last two refinement levels.
    pub qoi_change_last_step_fraction: Option<f64>,
    /// Tolerance the change was required to stay below.
    pub tolerance_fraction: Option<f64>,
}

impl MeshConvergenceRecord {
    /// `Some(true/false)` when both change and tolerance are recorded.
    pub fn passed(&self) -> Option<bool> {
        match (self.qoi_change_last_step_fraction, self.tolerance_fraction) {
            (Some(change), Some(tolerance)) => {
                Some(change.is_finite() && change >= 0.0 && change <= tolerance)
            }
            _ => None,
        }
    }
}

/// Comparison outcome for one speaker dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerOutcome {
    /// Prediction attestation binding results to the frozen input.
    pub attestation: PredictionAttestation,
    /// Complex all-observable gate result from `measurement_reference`.
    pub measurement_report: SpeakerMeasurementReport,
    /// Magnitude pressure budgets by observation role.
    pub pressure_budgets: PressureBudgets,
    /// Aggregated-curve budgets (CEA-2034), when computed.
    pub curve_budgets: Vec<CurveBudget>,
    /// Mesh-convergence evidence, when a refinement study was run.
    pub mesh_convergence: Option<MeshConvergenceRecord>,
}

/// Comparison outcome for one room dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomOutcome {
    /// Prediction attestation binding results to the frozen input.
    pub attestation: PredictionAttestation,
    /// Per-source/listener (or aggregated) SPL curve budgets.
    pub curve_budgets: Vec<CurveBudget>,
    /// Mesh-convergence evidence, when a refinement study was run.
    pub mesh_convergence: Option<MeshConvergenceRecord>,
}

/// Comparison outcome for one declared dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DatasetOutcome {
    /// Speaker dataset outcome (boxed: it dwarfs the room variant).
    Speaker(Box<SpeakerOutcome>),
    /// Room dataset outcome.
    Room(RoomOutcome),
}

impl DatasetOutcome {
    /// Dataset identifier this outcome answers.
    pub fn dataset_id(&self) -> &str {
        match self {
            DatasetOutcome::Speaker(outcome) => &outcome.attestation.dataset_id,
            DatasetOutcome::Room(outcome) => &outcome.attestation.dataset_id,
        }
    }

    /// Prediction attestation of this outcome.
    pub fn attestation(&self) -> &PredictionAttestation {
        match self {
            DatasetOutcome::Speaker(outcome) => &outcome.attestation,
            DatasetOutcome::Room(outcome) => &outcome.attestation,
        }
    }

    /// Mesh-convergence record of this outcome, when present.
    pub fn mesh_convergence(&self) -> Option<&MeshConvergenceRecord> {
        match self {
            DatasetOutcome::Speaker(outcome) => outcome.mesh_convergence.as_ref(),
            DatasetOutcome::Room(outcome) => outcome.mesh_convergence.as_ref(),
        }
    }

    /// Headline held-out budget slice used for acceptance.
    ///
    /// Speakers use the held-out pressure slice; rooms use the pooled
    /// curve budgets only through [`worst_p90_in_range`], so this
    /// returns the room's first curve slice for reporting convenience
    /// and `None` when a room outcome carries no curves.
    fn headline_budgets(&self) -> Option<&RoleBudgets> {
        match self {
            DatasetOutcome::Speaker(outcome) => Some(&outcome.pressure_budgets.held_out),
            DatasetOutcome::Room(outcome) => {
                outcome.curve_budgets.first().map(|curve| &curve.budgets)
            }
        }
    }
}

fn worst_p90_in_range(bands: &[BandErrorBudget], range_hz: [f64; 2]) -> Option<f64> {
    bands
        .iter()
        .filter(|band| band.center_hz >= range_hz[0] && band.center_hz <= range_hz[1])
        .map(|band| band.p90_abs_db)
        .fold(None, |acc: Option<f64>, value| {
            Some(acc.map_or(value, |current| current.max(value)))
        })
}

fn outcome_worst_p90(outcome: &DatasetOutcome, range_hz: [f64; 2]) -> Option<f64> {
    match outcome {
        DatasetOutcome::Speaker(speaker) => {
            worst_p90_in_range(&speaker.pressure_budgets.held_out.raw, range_hz)
        }
        DatasetOutcome::Room(room) => room
            .curve_budgets
            .iter()
            .filter_map(|curve| worst_p90_in_range(&curve.budgets.raw, range_hz))
            .fold(None, |acc: Option<f64>, value| {
                Some(acc.map_or(value, |current: f64| current.max(value)))
            }),
    }
}

/// Evaluated outcome for one dataset inside a campaign report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetReport {
    /// Declared dataset entry.
    pub dataset: DatasetEntry,
    /// Submitted outcome, `None` when predictions do not exist yet.
    pub outcome: Option<DatasetOutcome>,
    /// Worst raw band p90 inside the acceptance range, when computable.
    pub worst_p90_abs_db: Option<f64>,
    /// Whether worst p90 is within the pre-registered limit.
    pub within_acceptance: Option<bool>,
    /// Evidence gaps for this dataset, in report order.
    pub missing_evidence: Vec<String>,
}

/// Complete evaluated campaign: the public validation report payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignReport {
    /// Report schema version (currently 1).
    pub schema_version: u32,
    /// Campaign identifier from the manifest.
    pub campaign_id: String,
    /// Frozen model-input declaration the campaign ran under.
    pub model_freeze: ModelFreeze,
    /// Pre-registered acceptance limits.
    pub acceptance: AcceptanceLimits,
    /// Held-out speaker datasets with submitted outcomes.
    pub held_out_speakers_present: usize,
    /// Held-out speaker datasets required by the manifest.
    pub held_out_speakers_required: usize,
    /// Held-out room datasets with submitted outcomes.
    pub held_out_rooms_present: usize,
    /// Held-out room datasets required by the manifest.
    pub held_out_rooms_required: usize,
    /// Per-dataset reports in manifest order.
    pub datasets: Vec<DatasetReport>,
    /// Campaign-level evidence gaps (dataset gaps are per dataset).
    pub missing_evidence: Vec<String>,
    /// True when required counts are met and every held-out dataset
    /// declared in the manifest has an outcome.
    pub campaign_complete: bool,
    /// True when every held-out dataset has an outcome within acceptance.
    pub spl_budgets_within_acceptance: bool,
    /// True when every present held-out speaker also passes the
    /// complex all-observable gate (`complete_speaker_passed`).
    pub complete_speaker_evidence: bool,
    /// True only when the campaign is complete, within acceptance,
    /// has complete-speaker evidence, and every held-out outcome
    /// carries passing mesh-convergence evidence.
    pub campaign_passed: bool,
}

/// Evaluate submitted outcomes against one frozen campaign manifest.
///
/// Provenance violations are hard errors, not report entries: an
/// outcome whose attestation names a different model-input hash than
/// the freeze, an outcome for an undeclared dataset, a kind mismatch,
/// or a duplicate outcome rejects the whole evaluation. Everything
/// else (missing outcomes, missing observables, missing convergence
/// records, unmet counts) is reported as missing evidence.
///
/// # Errors
/// Returns an error for an invalid manifest or any provenance
/// violation listed above.
pub fn evaluate_campaign(
    manifest: &CampaignManifest,
    outcomes: &[DatasetOutcome],
) -> Result<CampaignReport, String> {
    manifest.validate()?;
    let mut by_id: std::collections::BTreeMap<&str, &DatasetOutcome> =
        std::collections::BTreeMap::new();
    for outcome in outcomes {
        let dataset_id = outcome.dataset_id();
        let entry = manifest
            .datasets
            .iter()
            .find(|dataset| dataset.dataset_id == dataset_id)
            .ok_or_else(|| format!("outcome names undeclared dataset {dataset_id}"))?;
        let kind_matches = matches!(
            (entry.kind, outcome),
            (DatasetKind::Speaker, DatasetOutcome::Speaker(_))
                | (DatasetKind::Room, DatasetOutcome::Room(_))
        );
        if !kind_matches {
            return Err(format!("outcome kind does not match dataset {dataset_id}"));
        }
        if outcome.attestation().model_input_sha256 != entry.expected_model_hash(manifest) {
            return Err(format!(
                "predictions for {dataset_id} were not produced by the frozen model input"
            ));
        }
        if by_id.insert(dataset_id, outcome).is_some() {
            return Err(format!("duplicate outcome for dataset {dataset_id}"));
        }
    }

    let mut datasets = Vec::with_capacity(manifest.datasets.len());
    let mut held_out_speakers_present = 0;
    let mut held_out_rooms_present = 0;
    for entry in &manifest.datasets {
        let outcome = by_id
            .get(entry.dataset_id.as_str())
            .map(|value| (*value).clone());
        let mut missing_evidence = Vec::new();
        let worst_p90_abs_db;
        let within_acceptance;
        match &outcome {
            None => {
                missing_evidence.push("no predictions submitted for this dataset".to_owned());
                worst_p90_abs_db = None;
                within_acceptance = None;
            }
            Some(outcome) => {
                if entry.role == DatasetRole::HeldOut {
                    match entry.kind {
                        DatasetKind::Speaker => held_out_speakers_present += 1,
                        DatasetKind::Room => held_out_rooms_present += 1,
                    }
                }
                worst_p90_abs_db = outcome_worst_p90(outcome, manifest.acceptance.band_range_hz);
                within_acceptance =
                    worst_p90_abs_db.map(|worst| worst <= manifest.acceptance.max_p90_abs_db);
                if worst_p90_abs_db.is_none() {
                    missing_evidence.push(
                        "no error-budget samples inside the acceptance band range".to_owned(),
                    );
                }
                if let DatasetOutcome::Speaker(speaker) = outcome {
                    if speaker.pressure_budgets.held_out.samples == 0
                        && entry.role == DatasetRole::HeldOut
                    {
                        missing_evidence
                            .push("no held-out pressure observations in outcome".to_owned());
                    }
                    if !speaker
                        .measurement_report
                        .missing_validation_observables
                        .is_empty()
                    {
                        let names: Vec<String> = speaker
                            .measurement_report
                            .missing_validation_observables
                            .iter()
                            .map(|observable| format!("{observable:?}"))
                            .collect();
                        missing_evidence.push(format!(
                            "missing complete-speaker observables: {}",
                            names.join(", ")
                        ));
                    }
                    if !speaker.measurement_report.complete_speaker_passed {
                        missing_evidence
                            .push("complex all-observable speaker gate did not pass".to_owned());
                    }
                }
                match outcome.mesh_convergence() {
                    None => missing_evidence.push("no mesh-convergence record attached".to_owned()),
                    Some(record) => {
                        if record.passed().is_none() {
                            missing_evidence.push(
                                "mesh-convergence record has no last-step QoI change".to_owned(),
                            );
                        }
                    }
                }
            }
        }
        datasets.push(DatasetReport {
            dataset: entry.clone(),
            outcome,
            worst_p90_abs_db,
            within_acceptance,
            missing_evidence,
        });
    }

    let declared_held_out_speakers = manifest.held_out_count(DatasetKind::Speaker);
    let declared_held_out_rooms = manifest.held_out_count(DatasetKind::Room);
    let mut missing_evidence = Vec::new();
    if declared_held_out_speakers < manifest.required_held_out_speakers {
        missing_evidence.push(format!(
            "manifest declares {} held-out speakers, {} required",
            declared_held_out_speakers, manifest.required_held_out_speakers
        ));
    }
    if declared_held_out_rooms < manifest.required_held_out_rooms {
        missing_evidence.push(format!(
            "manifest declares {} held-out rooms, {} required",
            declared_held_out_rooms, manifest.required_held_out_rooms
        ));
    }
    let campaign_complete = held_out_speakers_present == declared_held_out_speakers
        && held_out_rooms_present == declared_held_out_rooms
        && held_out_speakers_present >= manifest.required_held_out_speakers
        && held_out_rooms_present >= manifest.required_held_out_rooms;
    let held_out_reports: Vec<&DatasetReport> = datasets
        .iter()
        .filter(|report| report.dataset.role == DatasetRole::HeldOut)
        .collect();
    let spl_budgets_within_acceptance = !held_out_reports.is_empty()
        && held_out_reports
            .iter()
            .all(|report| report.within_acceptance == Some(true));
    let complete_speaker_evidence = held_out_reports.iter().all(|report| match &report.outcome {
        Some(DatasetOutcome::Speaker(speaker)) => {
            speaker.measurement_report.complete_speaker_passed
        }
        Some(DatasetOutcome::Room(_)) => true,
        None => false,
    });
    let convergence_ok = held_out_reports.iter().all(|report| {
        report
            .outcome
            .as_ref()
            .and_then(|outcome| outcome.mesh_convergence())
            .and_then(MeshConvergenceRecord::passed)
            == Some(true)
    });
    let campaign_passed = campaign_complete
        && spl_budgets_within_acceptance
        && complete_speaker_evidence
        && convergence_ok;

    Ok(CampaignReport {
        schema_version: 1,
        campaign_id: manifest.campaign_id.clone(),
        model_freeze: manifest.model_freeze.clone(),
        acceptance: manifest.acceptance,
        held_out_speakers_present,
        held_out_speakers_required: manifest.required_held_out_speakers,
        held_out_rooms_present,
        held_out_rooms_required: manifest.required_held_out_rooms,
        datasets,
        missing_evidence,
        campaign_complete,
        spl_budgets_within_acceptance,
        complete_speaker_evidence,
        campaign_passed,
    })
}

fn format_band_table(text: &mut String, bands: &[BandErrorBudget]) {
    if bands.is_empty() {
        text.push_str("No band samples.\n");
        return;
    }
    text.push_str("| Band (Hz) | n | bias med (dB) | MAE (dB) | p50 | p90 | p95 | max |\n");
    text.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for band in bands {
        text.push_str(&format!(
            "| {:.0} | {} | {:+.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
            band.center_hz,
            band.samples,
            band.bias_median_db,
            band.mae_db,
            band.p50_abs_db,
            band.p90_abs_db,
            band.p95_abs_db,
            band.max_abs_db,
        ));
    }
}

impl CampaignReport {
    /// Render the public Markdown validation report.
    ///
    /// The Markdown is a view of this report's JSON payload: headline
    /// verdicts, the freeze, per-dataset provenance, raw held-out band
    /// budgets, curve-budget summaries, and every missing-evidence
    /// entry. Nothing is recomputed or hidden at render time.
    pub fn to_markdown(&self) -> String {
        let mut text = String::new();
        text.push_str("# Held-out measured validation report\n\n");
        text.push_str(&format!(
            "Campaign `{}` (report schema {}). Generated from the machine-readable \
             campaign report; regenerate, do not edit by hand.\n\n",
            self.campaign_id, self.schema_version
        ));
        text.push_str("## Verdicts\n\n");
        text.push_str(&format!(
            "- Campaign complete: **{}** (held-out speakers {}/{}, held-out rooms {}/{})\n",
            self.campaign_complete,
            self.held_out_speakers_present,
            self.held_out_speakers_required,
            self.held_out_rooms_present,
            self.held_out_rooms_required,
        ));
        text.push_str(&format!(
            "- SPL budgets within pre-registered acceptance (worst raw band p90 \
             ≤ {:.1} dB over {:.0}-{:.0} Hz): **{}**\n",
            self.acceptance.max_p90_abs_db,
            self.acceptance.band_range_hz[0],
            self.acceptance.band_range_hz[1],
            self.spl_budgets_within_acceptance,
        ));
        text.push_str(&format!(
            "- Complete-speaker evidence (complex, all observables): **{}**\n",
            self.complete_speaker_evidence
        ));
        text.push_str(&format!(
            "- Campaign passed: **{}**\n\n",
            self.campaign_passed
        ));
        text.push_str("## Model freeze\n\n");
        text.push_str(&format!(
            "- Model-input SHA-256: `{}`\n",
            self.model_freeze.model_input_sha256
        ));
        if self.model_freeze.tuned_on_dataset_ids.is_empty() {
            text.push_str("- Tuned on: no measured dataset in this campaign\n");
        } else {
            text.push_str(&format!(
                "- Tuned on (calibration only): {}\n",
                self.model_freeze.tuned_on_dataset_ids.join(", ")
            ));
        }
        text.push_str(&format!(
            "- Freeze note: {}\n\n",
            self.model_freeze.freeze_note
        ));
        if !self.missing_evidence.is_empty() {
            text.push_str("## Campaign-level missing evidence\n\n");
            for gap in &self.missing_evidence {
                text.push_str(&format!("- {gap}\n"));
            }
            text.push('\n');
        }
        text.push_str("## Datasets\n\n");
        for report in &self.datasets {
            let dataset = &report.dataset;
            text.push_str(&format!(
                "### {} ({:?}, {:?})\n\n",
                dataset.dataset_id, dataset.kind, dataset.role
            ));
            text.push_str(&format!("- Source: {}\n", dataset.source));
            text.push_str(&format!("- Licence: {}\n", dataset.licence));
            if let Some(hash) = &dataset.model_input_sha256 {
                text.push_str(&format!("- Per-dataset model-input SHA-256: `{hash}`\n"));
            }
            for file in &dataset.measured_files {
                text.push_str(&format!(
                    "- Frozen file `{}` SHA-256 `{}`\n",
                    file.path, file.sha256
                ));
            }
            match &report.outcome {
                None => text.push_str("\nNo predictions submitted yet.\n"),
                Some(outcome) => {
                    let attestation = outcome.attestation();
                    text.push_str(&format!(
                        "- Prediction SHA-256: `{}`\n",
                        attestation.prediction_sha256
                    ));
                    if let Some(worst) = report.worst_p90_abs_db {
                        text.push_str(&format!(
                            "- Worst raw band p90 in acceptance range: {:.2} dB (within: {})\n",
                            worst,
                            report.within_acceptance.unwrap_or(false)
                        ));
                    }
                    if let Some(headline) = outcome.headline_budgets() {
                        text.push_str(&format!(
                            "- Headline budget: {} samples, broadband offset {:+.2} dB \
                             (reported separately; raw budgets below are not offset-corrected)\n\n",
                            headline.samples, headline.broadband_offset_db
                        ));
                        format_band_table(&mut text, &headline.raw);
                        text.push('\n');
                    }
                    let curves: &[CurveBudget] = match outcome {
                        DatasetOutcome::Speaker(speaker) => &speaker.curve_budgets,
                        DatasetOutcome::Room(room) => &room.curve_budgets,
                    };
                    if !curves.is_empty() {
                        text.push_str("| Curve | n | offset (dB) | worst raw p90 (dB) | worst raw max (dB) |\n");
                        text.push_str("| --- | --- | --- | --- | --- |\n");
                        for curve in curves {
                            let worst_p90 = curve
                                .budgets
                                .raw
                                .iter()
                                .map(|band| band.p90_abs_db)
                                .fold(f64::NEG_INFINITY, f64::max);
                            let worst_max = curve
                                .budgets
                                .raw
                                .iter()
                                .map(|band| band.max_abs_db)
                                .fold(f64::NEG_INFINITY, f64::max);
                            text.push_str(&format!(
                                "| {} | {} | {:+.2} | {:.2} | {:.2} |\n",
                                curve.curve,
                                curve.budgets.samples,
                                curve.budgets.broadband_offset_db,
                                worst_p90,
                                worst_max,
                            ));
                        }
                        text.push('\n');
                    }
                    match outcome.mesh_convergence() {
                        Some(record) => {
                            text.push_str(&format!(
                                "Mesh convergence: {} (DOFs: {}, last-step QoI change: {}, \
                                 tolerance: {})\n\n",
                                record.description,
                                record
                                    .dofs
                                    .map_or_else(|| "unknown".to_owned(), |dofs| dofs.to_string()),
                                record.qoi_change_last_step_fraction.map_or_else(
                                    || "not run".to_owned(),
                                    |value| format!("{value:.4}")
                                ),
                                record.tolerance_fraction.map_or_else(
                                    || "none".to_owned(),
                                    |value| format!("{value:.4}")
                                ),
                            ));
                        }
                        None => text.push_str("Mesh convergence: no record attached.\n\n"),
                    }
                }
            }
            if !report.missing_evidence.is_empty() {
                text.push_str("Missing evidence:\n");
                for gap in &report.missing_evidence {
                    text.push_str(&format!("- {gap}\n"));
                }
                text.push('\n');
            }
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measurement_reference::{SpeakerComparison, SpeakerObservation, SpeakerPrediction};
    use num_complex::Complex64;
    use sonium_sim_speaker_modeling::IndependentMeasurementMetadata;

    const HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn third_octave_assignment_uses_sixth_octave_edges() {
        assert_eq!(
            THIRD_OCTAVE_CENTERS_HZ[third_octave_band_index(1000.0).unwrap()],
            1000.0
        );
        // Geometric mean of 1000/1250 is the shared edge; just below
        // stays in the 1000 band, just above moves to 1250.
        assert_eq!(
            THIRD_OCTAVE_CENTERS_HZ[third_octave_band_index(1110.0).unwrap()],
            1000.0
        );
        assert_eq!(
            THIRD_OCTAVE_CENTERS_HZ[third_octave_band_index(1130.0).unwrap()],
            1250.0
        );
        assert!(third_octave_band_index(10.0).is_none());
        assert!(third_octave_band_index(40_000.0).is_none());
        assert!(third_octave_band_index(-5.0).is_none());
    }

    #[test]
    fn band_percentiles_match_hand_computed_nearest_rank() {
        // Ten samples in the 1 kHz band with |deltas| 1..=10 dB.
        let samples: Vec<(f64, f64)> = (1..=10)
            .map(|index| {
                (
                    1000.0,
                    if index % 2 == 0 { -1.0 } else { 1.0 } * index as f64,
                )
            })
            .collect();
        let budgets = band_error_budgets(&samples).unwrap();
        assert_eq!(budgets.len(), 1);
        let band = budgets[0];
        assert_eq!(band.samples, 10);
        assert_eq!(band.p50_abs_db, 5.0);
        assert_eq!(band.p90_abs_db, 9.0);
        assert_eq!(band.p95_abs_db, 10.0);
        assert_eq!(band.max_abs_db, 10.0);
        assert!((band.mae_db - 5.5).abs() < 1.0e-12);
        // Signed values: +1,-2,+3,-4,+5,-6,+7,-8,+9,-10 sorted median
        // is the mean of -2 and +1.
        assert!((band.bias_median_db - (-0.5)).abs() < 1.0e-12);
        assert!(band_error_budgets(&[(5.0, 1.0)]).is_err());
        assert!(band_error_budgets(&[(1000.0, f64::NAN)]).is_err());
    }

    fn speaker_fixture(predicted_scale: f64) -> (SpeakerMeasurementSet, SpeakerPredictionSet) {
        let observations = vec![
            SpeakerObservation {
                id: "a".into(),
                role: SampleRole::Validation,
                observable: SpeakerObservable::PressureRmsPa,
                frequency_hz: 1000.0,
                drive_voltage_rms_v: 2.83,
                position_m: [0.0, 0.0, 1.0],
                value: Complex64::new(1.0, 0.0),
                absolute_tolerance: 0.0,
                relative_tolerance: 0.1,
            },
            SpeakerObservation {
                id: "b".into(),
                role: SampleRole::Calibration,
                observable: SpeakerObservable::PressureRmsPa,
                frequency_hz: 500.0,
                drive_voltage_rms_v: 2.83,
                position_m: [0.0, 0.0, 1.0],
                value: Complex64::new(2.0, 0.0),
                absolute_tolerance: 0.0,
                relative_tolerance: 0.1,
            },
        ];
        let predictions = observations
            .iter()
            .map(|observation| SpeakerPrediction {
                id: observation.id.clone(),
                observable: observation.observable,
                frequency_hz: observation.frequency_hz,
                drive_voltage_rms_v: observation.drive_voltage_rms_v,
                position_m: observation.position_m,
                value: observation.value * predicted_scale,
            })
            .collect();
        (
            SpeakerMeasurementSet {
                schema_version: 1,
                geometry_id: "fixture".into(),
                metadata: IndependentMeasurementMetadata {
                    dataset_id: "synthetic-test-only".into(),
                    source: "unit test".into(),
                    acquisition_method: "constructed values".into(),
                },
                observations,
            },
            SpeakerPredictionSet {
                schema_version: 1,
                geometry_id: "fixture".into(),
                provenance: "unit test".into(),
                observations: predictions,
            },
        )
    }

    #[test]
    fn speaker_budgets_split_roles_and_report_offset() {
        // A factor 10^(6/20) is exactly +6 dB everywhere.
        let (measured, predicted) = speaker_fixture(10.0_f64.powf(6.0 / 20.0));
        let budgets = speaker_pressure_budgets(&measured, &predicted).unwrap();
        assert_eq!(budgets.held_out.samples, 1);
        assert_eq!(budgets.calibration.samples, 1);
        assert!((budgets.held_out.broadband_offset_db - 6.0).abs() < 1.0e-9);
        assert!((budgets.held_out.raw[0].mae_db - 6.0).abs() < 1.0e-9);
        assert!(budgets.held_out.shape[0].mae_db.abs() < 1.0e-9);
        let (measured, mut predicted) = speaker_fixture(1.0);
        predicted.observations[0].position_m = [1.0, 0.0, 0.0];
        assert!(speaker_pressure_budgets(&measured, &predicted).is_err());
        predicted.observations.remove(0);
        assert!(speaker_pressure_budgets(&measured, &predicted).is_err());
    }

    fn manifest(datasets: Vec<DatasetEntry>) -> CampaignManifest {
        CampaignManifest {
            schema_version: 1,
            campaign_id: "test-campaign".into(),
            required_held_out_speakers: 1,
            required_held_out_rooms: 0,
            datasets,
            model_freeze: ModelFreeze {
                model_input_sha256: HASH.into(),
                tuned_on_dataset_ids: Vec::new(),
                freeze_note: "unit test freeze".into(),
            },
            acceptance: AcceptanceLimits {
                max_p90_abs_db: 3.0,
                band_range_hz: [100.0, 4000.0],
            },
        }
    }

    fn entry(dataset_id: &str, role: DatasetRole) -> DatasetEntry {
        DatasetEntry {
            dataset_id: dataset_id.into(),
            kind: DatasetKind::Speaker,
            role,
            geometry_id: "fixture".into(),
            source: "unit test".into(),
            licence: "test".into(),
            measured_files: vec![MeasuredFile {
                path: "measured.txt".into(),
                sha256: HASH.into(),
            }],
            model_input_sha256: None,
        }
    }

    fn speaker_outcome(dataset_id: &str, model_hash: &str) -> DatasetOutcome {
        let (measured, predicted) = speaker_fixture(1.0);
        let pressure_budgets = speaker_pressure_budgets(&measured, &predicted).unwrap();
        DatasetOutcome::Speaker(Box::new(SpeakerOutcome {
            attestation: PredictionAttestation {
                dataset_id: dataset_id.into(),
                model_input_sha256: model_hash.into(),
                prediction_sha256: HASH.into(),
            },
            measurement_report: SpeakerMeasurementReport {
                schema_version: 1,
                dataset_id: dataset_id.into(),
                geometry_id: "fixture".into(),
                prediction_provenance: "unit test".into(),
                comparisons: vec![SpeakerComparison {
                    id: "a".into(),
                    role: SampleRole::Validation,
                    observable: SpeakerObservable::PressureRmsPa,
                    absolute_error: 0.0,
                    allowed_error: 0.1,
                    passed: true,
                }],
                missing_validation_observables: vec![SpeakerObservable::ElectricalImpedanceOhm],
                complete_speaker_passed: false,
            },
            pressure_budgets,
            curve_budgets: Vec::new(),
            mesh_convergence: None,
        }))
    }

    #[test]
    fn tuned_on_held_out_or_unknown_dataset_voids_manifest() {
        let mut void = manifest(vec![entry("held", DatasetRole::HeldOut)]);
        void.model_freeze.tuned_on_dataset_ids = vec!["held".into()];
        assert!(void.validate().is_err());
        void.model_freeze.tuned_on_dataset_ids = vec!["ghost".into()];
        assert!(void.validate().is_err());
        let mut ok = manifest(vec![
            entry("cal", DatasetRole::Calibration),
            entry("held", DatasetRole::HeldOut),
        ]);
        ok.model_freeze.tuned_on_dataset_ids = vec!["cal".into()];
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn campaign_rejects_unfrozen_predictions_and_reports_gaps() {
        let frozen = manifest(vec![
            entry("held", DatasetRole::HeldOut),
            entry("pending", DatasetRole::HeldOut),
        ]);
        let bad_hash = "f".repeat(64);
        assert!(evaluate_campaign(&frozen, &[speaker_outcome("held", &bad_hash)]).is_err());
        let report = evaluate_campaign(&frozen, &[speaker_outcome("held", HASH)]).unwrap();
        assert!(!report.campaign_complete);
        assert!(!report.campaign_passed);
        assert_eq!(report.held_out_speakers_present, 1);
        // Exact predictions are within acceptance, but complete-speaker
        // evidence and mesh convergence are still missing.
        assert!(!report.spl_budgets_within_acceptance);
        assert!(!report.complete_speaker_evidence);
        let held = &report.datasets[0];
        assert_eq!(held.within_acceptance, Some(true));
        assert!(
            held.missing_evidence
                .iter()
                .any(|gap| gap.contains("mesh-convergence"))
        );
        let pending = &report.datasets[1];
        assert!(
            pending
                .missing_evidence
                .iter()
                .any(|gap| gap.contains("no predictions submitted"))
        );
        let markdown = report.to_markdown();
        assert!(markdown.contains("Campaign passed: **false**"));
        assert!(markdown.contains("no predictions submitted"));
    }

    #[test]
    fn per_dataset_freeze_override_replaces_campaign_hash() {
        let override_hash = "f".repeat(64);
        let mut held = entry("held", DatasetRole::HeldOut);
        held.model_input_sha256 = Some(override_hash.clone());
        let frozen = manifest(vec![held]);
        // Campaign-level hash no longer attests this dataset.
        assert!(evaluate_campaign(&frozen, &[speaker_outcome("held", HASH)]).is_err());
        let report = evaluate_campaign(&frozen, &[speaker_outcome("held", &override_hash)])
            .expect("override hash must attest");
        assert_eq!(report.held_out_speakers_present, 1);
        let mut bad = manifest(vec![entry("held", DatasetRole::HeldOut)]);
        bad.datasets[0].model_input_sha256 = Some("not-a-hash".into());
        assert!(bad.validate().is_err());
    }

    #[test]
    fn sha256_hex_matches_known_digest() {
        // SHA-256 of the empty input is a published constant.
        assert_eq!(
            sha256_hex(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
