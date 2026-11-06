//! Exact-grid magnitude comparisons against declared calibrated acoustic measurements.
//!
//! This contract preserves acquisition declarations and raw derived data. It does
//! not authenticate instruments, recover recordings, fit gain/delay, interpolate,
//! or qualify the numerical prediction. Synthetic fixtures never validate hardware.

// Rust guideline compliant 2026-10-09

use crate::{
    angular_response::AngularPlane,
    circuit::SwitchSetting,
    document::{ProjectDocument, StudyInputs},
    radiation_result::PassiveRadiationResult,
    report_bundle::RadiationReportBundle,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Source identity for an external recording or calibration artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementArtifact {
    /// Human-readable filename or session identity.
    pub name: String,
    /// SHA-256 of the original external bytes; declaration, not an authentication proof.
    pub sha256: String,
}

/// Acquisition origin; synthetic data cannot establish measured hardware agreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementOrigin {
    /// A physical acquisition declared by the importer.
    Recorded,
    /// Simulated data for pipeline recovery tests.
    Synthetic,
}

/// Separation between fitting and independent evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementRole {
    /// Data used to fit or calibrate the prediction.
    Calibration,
    /// Data declared excluded from fitting.
    HeldOut,
}

/// One unsmoothed absolute-SPL observation with its own quality metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementSample {
    /// Frequency in hertz, never implicitly resampled.
    pub frequency_hz: f64,
    /// Physical H/V arc in the product coordinate convention.
    pub plane: AngularPlane,
    /// Signed-positive arc coordinate represented in 0..360 degrees.
    pub angle_degrees: u16,
    /// Absolute RMS SPL, dB re 20 micropascals, at the declared reporting radius.
    pub spl_db: Option<f64>,
    /// Expanded acquisition uncertainty in dB, using the stated coverage factor.
    pub expanded_uncertainty_db: f64,
    /// Measured signal-to-noise ratio in dB.
    pub snr_db: f64,
    /// Rejection reason from acquisition, including clipping or corruption.
    pub invalid_reason: Option<String>,
}

/// Original processed measurement and acquisition declarations, without a model fit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementData {
    /// Current version, one.
    pub schema_version: u32,
    /// Explicit physical unit identity, or synthetic fixture identity.
    pub unit_id: String,
    /// Independent acquisition session identity.
    pub session_id: String,
    /// Recorded versus synthetic provenance.
    pub origin: MeasurementOrigin,
    /// Fitting versus held-out evaluation role.
    pub role: MeasurementRole,
    /// Physical source recording or synthetic generator artifact identity.
    pub recording: MeasurementArtifact,
    /// Applied absolute SPL calibration identity.
    pub absolute_calibration: MeasurementArtifact,
    /// Applied frequency-response calibration identity.
    pub microphone_calibration: MeasurementArtifact,
    /// Microphone identity and orientation in the acquisition.
    pub microphone_and_orientation: String,
    /// Capture sample rate in hertz.
    pub sample_rate_hz: f64,
    /// Actual direct-sound window/processing recipe; only unsmoothed SPL is admitted.
    pub processing_recipe: String,
    /// Required convention `unsmoothed_absolute_rms_spl_db_re_20upa`.
    pub processing_convention: String,
    /// Usable declared acquisition band, independent of the nominal sweep band.
    pub valid_band_hz: [f64; 2],
    /// Coverage factor for expanded measurement uncertainty.
    pub uncertainty_coverage_factor: f64,
    /// Physical receiver radius, matching the prediction exactly.
    pub observation_distance_m: f64,
    /// Reporting radius after the declared distance correction.
    pub reported_distance_m: f64,
    /// Acoustic-axis height above cabinet bottom, in meters.
    pub axis_height_m: f64,
    /// Amplifier terminal voltage RMS, matching the source study.
    pub drive_voltage_vrms: f64,
    /// Actual switch positions, order-independent.
    pub switch_states: Vec<SwitchSetting>,
    /// Air density used for the acquisition conditions, in kg/m³.
    pub air_density_kg_per_m3: f64,
    /// Sound speed in m/s under acquisition conditions.
    pub sound_speed_m_per_s: f64,
    /// Product frame declaration; currently `x_right_y_up_z_forward` only.
    pub coordinate_frame: String,
    /// Unsmoothed derived response samples, retaining rejected acquisitions.
    pub samples: Vec<MeasurementSample>,
}

/// Frozen comparison criteria and the declared unit/session mapping.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementProtocol {
    /// User-declared protocol identity; no automatic preregistration claim.
    pub id: String,
    /// Exact prediction snapshot selected before assessment.
    pub prediction_input_sha256: String,
    /// Physical unit the prediction is intended to describe.
    pub unit_id: String,
    /// Sessions used for fitting; a held-out session must not appear here.
    pub fitting_session_ids: Vec<String>,
    /// Maximum permitted absolute residual in dB at accepted samples.
    pub maximum_absolute_residual_db: f64,
    /// Maximum admitted expanded acquisition uncertainty, in dB.
    pub maximum_expanded_uncertainty_db: f64,
    /// Minimum accepted per-sample signal-to-noise ratio, in dB.
    pub minimum_snr_db: f64,
    /// Minimum number of valid common samples required for an assessment.
    pub minimum_accepted_samples: usize,
}

/// A matched sample or a preserved reason the observation could not be compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementResidual {
    /// Original measurement row identity.
    pub measurement_index: usize,
    /// Frequency, in hertz.
    pub frequency_hz: f64,
    /// Prediction minus measurement, in dB, absent for a rejected row.
    pub residual_db: Option<f64>,
    /// Exact prediction magnitude, without fitted gain or smoothing.
    pub prediction_db: Option<f64>,
    /// Explicit rejection/mismatch reason.
    pub unavailable_reason: Option<String>,
}

/// Recomputed assessment, independent of overall physical/numerical qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementReport {
    /// Original rows, including unsupported frequencies and invalid acquisitions.
    pub residuals: Vec<MeasurementResidual>,
    /// Accepted common sample count.
    pub accepted_samples: usize,
    /// RMS of signed dB residuals, absent if no samples matched.
    pub rms_residual_db: Option<f64>,
    /// Worst absolute dB residual, absent if no samples matched.
    pub maximum_absolute_residual_db: Option<f64>,
    /// Enough accepted points and all absolute residuals meet declared limits.
    pub sampled_residual_criterion_met: bool,
    /// Synthetic, calibration, held-out agreement or failed sampled residual label.
    pub outcome: String,
    /// Explicit limitations of acquisition declarations and numerical qualification.
    pub scope: String,
}

/// Importable comparison request; native assessment computes its report without solving.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementRequest {
    /// Version one.
    pub schema_version: u32,
    /// Exact original saved prediction.
    pub prediction: RadiationReportBundle,
    /// Exact measurement JSON bytes as UTF-8.
    pub measurement_json: String,
    /// Declared matching and assessment protocol.
    pub measurement_protocol: MeasurementProtocol,
}
impl MeasurementRequest {
    /// Assesses the request using the shared comparison implementation.
    ///
    /// # Errors
    /// Rejects invalid versions, artifacts, metadata or criteria.
    pub fn assess(self) -> Result<MeasurementComparison, String> {
        if self.schema_version != 1 {
            return Err("Unsupported measurement request version".into());
        }
        MeasurementComparison::build(
            self.prediction,
            self.measurement_json,
            self.measurement_protocol,
        )
    }
}

/// Self-contained, replayable comparison request and its assessed original artifacts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementComparison {
    /// Current version, one.
    pub schema_version: u32,
    /// Exact original prediction bundle.
    pub prediction: RadiationReportBundle,
    /// Exact imported measurement JSON, including original whitespace.
    pub measurement_json: String,
    /// SHA-256 of the exact original measurement bytes.
    pub measurement_sha256: String,
    /// Criteria and identity mapping retained without implicit fitting.
    pub measurement_protocol: MeasurementProtocol,
    /// Derived assessment, replayed before use.
    pub measurement_report: MeasurementReport,
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn named(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 4096
}
fn artifact(a: &MeasurementArtifact) -> bool {
    named(&a.name) && a.sha256.len() == 64 && a.sha256.bytes().all(|b| b.is_ascii_hexdigit())
}
fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.
}

impl MeasurementComparison {
    /// Computes residuals without changing original scientific or acquisition data.
    ///
    /// # Errors
    /// Rejects changed sources, acquisition mismatches, invalid protocols and oversized data.
    pub fn build(
        prediction: RadiationReportBundle,
        measurement_json: String,
        measurement_protocol: MeasurementProtocol,
    ) -> Result<Self, String> {
        let measurement_sha256 = hash(measurement_json.as_bytes());
        let measurement_report = assess(&prediction, &measurement_json, &measurement_protocol)?;
        Ok(Self {
            schema_version: 1,
            prediction,
            measurement_json,
            measurement_sha256,
            measurement_protocol,
            measurement_report,
        })
    }

    /// Verifies original measurement bytes and recomputes every assessment value.
    ///
    /// # Errors
    /// Rejects tampering with data, sources, report or schema.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || self.measurement_sha256 != hash(self.measurement_json.as_bytes())
            || self.measurement_report
                != assess(
                    &self.prediction,
                    &self.measurement_json,
                    &self.measurement_protocol,
                )?
        {
            return Err("Measurement comparison identity or replayed report changed".into());
        }
        Ok(())
    }
}

fn assess(
    bundle: &RadiationReportBundle,
    raw: &str,
    p: &MeasurementProtocol,
) -> Result<MeasurementReport, String> {
    // Bound raw measurements separately from the existing 64 MiB evidence artifact envelope.
    if raw.len() > 4 * 1024 * 1024
        || bundle.input_snapshot_json.len() + bundle.result_json.len()
            > crate::evidence::MAX_EVIDENCE_ARTIFACT_BYTES
    {
        return Err("Measurement comparison exceeds its artifact budget".into());
    }
    bundle.validate()?;
    let m: MeasurementData = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    if m.schema_version != 1
        || !named(&m.unit_id)
        || !named(&m.session_id)
        || !named(&m.microphone_and_orientation)
        || !named(&m.processing_recipe)
        || m.processing_convention != "unsmoothed_absolute_rms_spl_db_re_20upa"
        || !artifact(&m.recording)
        || !artifact(&m.absolute_calibration)
        || !artifact(&m.microphone_calibration)
        || !positive(m.sample_rate_hz)
        || !positive(m.valid_band_hz[0])
        || m.valid_band_hz[1] < m.valid_band_hz[0]
        || !m.valid_band_hz[1].is_finite()
        || m.valid_band_hz[1] > m.sample_rate_hz / 2.
        || !positive(m.uncertainty_coverage_factor)
        || !positive(m.observation_distance_m)
        || !positive(m.reported_distance_m)
        || !m.axis_height_m.is_finite()
        || !positive(m.drive_voltage_vrms)
        || !positive(m.air_density_kg_per_m3)
        || !positive(m.sound_speed_m_per_s)
        || m.coordinate_frame != "x_right_y_up_z_forward"
        || m.samples.is_empty()
        || m.samples.len() > 4096
    {
        return Err("Invalid calibrated measurement metadata or sample budget".into());
    }
    if !named(&p.id)
        || p.prediction_input_sha256 != bundle.input_sha256
        || p.unit_id != m.unit_id
        || !positive(p.maximum_absolute_residual_db)
        || !positive(p.maximum_expanded_uncertainty_db)
        || !p.minimum_snr_db.is_finite()
        || p.minimum_snr_db < 0.
        || p.minimum_accepted_samples == 0
        || p.minimum_accepted_samples > 4096
        || p.fitting_session_ids.len() > 256
        || p.fitting_session_ids.iter().any(|s| !named(s))
    {
        return Err("Invalid comparison protocol or prediction/unit mapping".into());
    }
    if m.role == MeasurementRole::HeldOut && p.fitting_session_ids.contains(&m.session_id) {
        return Err("Held-out session appears in the declared fitting sessions".into());
    }
    let result: PassiveRadiationResult =
        serde_json::from_str(&bundle.result_json).map_err(|e| e.to_string())?;
    let doc = ProjectDocument::decode(&bundle.input_snapshot_json).map_err(|e| e.to_string())?;
    let source = doc
        .studies
        .iter()
        .find(|s| s.study.id == bundle.study_id)
        .and_then(|s| s.inputs.as_ref());
    let Some(StudyInputs::PassiveRadiation {
        system_study_id, ..
    }) = source
    else {
        return Err(
            "Measurement comparison requires a canonical passive radiation prediction".into(),
        );
    };
    let Some(StudyInputs::PassiveSystem { drive, .. }) = doc
        .studies
        .iter()
        .find(|s| s.study.id == *system_study_id)
        .and_then(|s| s.inputs.as_ref())
    else {
        return Err("Missing prediction drive study".into());
    };
    let switches = |s: &[SwitchSetting]| {
        let mut pairs: Vec<_> = s
            .iter()
            .map(|v| (v.control_id.clone(), v.position_id.clone()))
            .collect();
        pairs.sort();
        pairs
    };
    let a = switches(&m.switch_states);
    let b = switches(&result.network.switch_states);
    if a != b
        || a.windows(2).any(|s| s[0].0 == s[1].0)
        || m.drive_voltage_vrms != drive.voltage_vrms
        || m.observation_distance_m != result.observation_distance_m
        || m.reported_distance_m != result.reported_distance_m
        || m.axis_height_m != result.axis_height_m
        || m.air_density_kg_per_m3 != result.network.air_density_kg_per_m3
        || m.sound_speed_m_per_s != result.network.sound_speed_m_per_s
    {
        return Err("Acquisition drive, switches, receiver geometry or medium differ from the prediction; no implicit normalization or relocation".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut residuals = vec![];
    let mut squares = 0.;
    let mut maximum = 0_f64;
    let mut accepted = 0;
    for (index, s) in m.samples.iter().enumerate() {
        let plane = match s.plane {
            AngularPlane::Horizontal => 0,
            AngularPlane::Vertical => 1,
        };
        if !positive(s.frequency_hz)
            || s.frequency_hz > m.sample_rate_hz / 2.
            || s.angle_degrees >= 360
            || s.spl_db.is_some_and(|v| !v.is_finite() || v.abs() > 400.)
            || !s.expanded_uncertainty_db.is_finite()
            || s.expanded_uncertainty_db < 0.
            || !s.snr_db.is_finite()
            || s.invalid_reason.as_ref().is_some_and(|v| !named(v))
            || !seen.insert((s.frequency_hz.to_bits(), plane, s.angle_degrees))
        {
            return Err("Malformed or repeated measurement sample".into());
        }
        let f = result
            .frequencies_hz
            .iter()
            .position(|f| *f == s.frequency_hz);
        let reason = if let Some(reason) = &s.invalid_reason {
            Some(reason.clone())
        } else if s.spl_db.is_none() {
            Some("Acquisition SPL unavailable".into())
        } else if s.frequency_hz < m.valid_band_hz[0] || s.frequency_hz > m.valid_band_hz[1] {
            Some("Outside declared valid acquisition band".into())
        } else if s.expanded_uncertainty_db > p.maximum_expanded_uncertainty_db {
            Some("Acquisition uncertainty exceeds protocol".into())
        } else if s.snr_db < p.minimum_snr_db {
            Some("Signal-to-noise ratio below protocol".into())
        } else if f.is_none() {
            Some("No exact saved prediction frequency; interpolation disabled".into())
        } else if !s.angle_degrees.is_multiple_of(result.angle_step_degrees) {
            Some("No exact saved prediction angle; interpolation disabled".into())
        } else {
            None
        };
        let prediction_db = if reason.is_none() {
            let i = plane * 36 + usize::from(s.angle_degrees / result.angle_step_degrees);
            let v = result.pressure_rms_pa[f.ok_or("Missing matched frequency")?][i];
            let magnitude = v[0].hypot(v[1]);
            if magnitude > 0. {
                Some(20. * (magnitude / 20e-6).log10())
            } else {
                None
            }
        } else {
            None
        };
        let residual = prediction_db.zip(s.spl_db).map(|(a, b)| a - b);
        if let Some(v) = residual {
            accepted += 1;
            squares += v * v;
            maximum = maximum.max(v.abs());
        }
        residuals.push(MeasurementResidual {
            measurement_index: index,
            frequency_hz: s.frequency_hz,
            residual_db: residual,
            prediction_db,
            unavailable_reason: reason.or_else(|| {
                residual
                    .is_none()
                    .then(|| "Prediction has zero pressure; dB residual undefined".into())
            }),
        });
    }
    let met = accepted >= p.minimum_accepted_samples && maximum <= p.maximum_absolute_residual_db;
    let outcome = if m.origin == MeasurementOrigin::Synthetic {
        "Synthetic pipeline check; hardware agreement not tested"
    } else if m.role == MeasurementRole::Calibration {
        "Calibration-session residuals; held-out agreement not tested"
    } else if accepted < p.minimum_accepted_samples {
        "Inconclusive; insufficient accepted common samples"
    } else if met {
        "Held-out recorded samples meet declared residual criterion"
    } else {
        "Held-out recorded samples exceed declared residual criterion"
    };
    Ok(MeasurementReport {residuals,accepted_samples:accepted,rms_residual_db:(accepted>0).then(||(squares/accepted as f64).sqrt()),maximum_absolute_residual_db:(accepted>0).then_some(maximum),sampled_residual_criterion_met:met,outcome:outcome.into(),scope:"Exact-grid unsmoothed absolute RMS SPL only; no gain/delay fitting or interpolation. Instrument calibration, physical unit mapping, acquisition validity, session independence and protocol timing are user declarations; external artifact bytes are not authenticated here. Numerical/mesh/full-band qualification and overall hardware validation remain separate. Rejected/unmatched samples remain unavailable; passing accepted samples does not qualify omitted frequencies or angles.".into()})
}
