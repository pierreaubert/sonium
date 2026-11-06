//! Frozen native Studio Product BEM inputs and explicitly unit-labelled outputs.

// Rust guideline compliant 2026-10-09

use crate::studio_config::Config;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Leaves room for config/escaping within the existing canonical snapshot budget.
pub const MAX_MODEL_BYTES: usize = 32 * 1024 * 1024;

/// All Product BEM controls exposed by Studio v1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub model_path: String,
    pub frequency_start_hz: f64,
    pub frequency_end_hz: f64,
    pub frequency_points: usize,
    pub evaluation_distance_m: f64,
    pub field_map_frequency_hz: Option<f64>,
    pub field_map_extent_m: f64,
    pub field_map_resolution_m: f64,
    pub solver: Solver,
}

/// Explicit Studio solver overrides; unexposed native defaults stay native defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solver {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub hmatrix_threshold: usize,
    pub parallel_frequency_sweep: bool,
    pub max_frequency_lanes: Option<usize>,
}

/// Interpretation selected from the original resolved model filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    Json,
    Mlg,
}

/// Complete frozen local configuration and model; execution never reads these paths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub source_json: String,
    pub config_source_path: String,
    pub model_source_path: String,
    pub model_encoding: Encoding,
    pub model_source: String,
    pub model_sha256: String,
}

impl Request {
    /// Check source bindings and recover the unchanged effective Studio controls.
    ///
    /// # Errors
    /// Rejects changed/oversized sources, nonlocal/non-product studies and invalid controls.
    pub fn settings(&self) -> Result<Settings, String> {
        if self.schema_version != 1
            || self.model_source.is_empty()
            || self.model_source.len() > MAX_MODEL_BYTES
            || self.model_sha256 != format!("{:x}", Sha256::digest(self.model_source.as_bytes()))
            || [&self.config_source_path, &self.model_source_path]
                .iter()
                .any(|p| p.is_empty() || p.len() > 4096 || p.contains(['\0', '\n']))
            || (self.model_encoding == Encoding::Mlg)
                != self
                    .model_source_path
                    .to_ascii_lowercase()
                    .ends_with(".mlg")
        {
            return Err("Invalid frozen Studio model source, encoding or identity".into());
        }
        let config = Config::parse(&self.source_json)?;
        if config.effective["study"] != "product_bem" || config.effective["execution"] != "local" {
            return Err("Native Studio Product BEM requires explicit local product_bem intent; remote execution has no local fallback".into());
        }
        serde_json::from_value(config.effective["product_bem"].clone()).map_err(|e| e.to_string())
    }

    /// Canonical typed identity of the complete frozen request.
    pub fn sha256(&self) -> Result<String, String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}

/// Original separate field-map evaluation, including explicit excluded grid samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldMap {
    pub frequency_hz: f64,
    pub shape: [usize; 2],
    pub points_m: Vec<[f64; 3]>,
    /// None retains the original NaN exclusion mask; it is not zero SPL.
    pub spl_db: Vec<Option<f64>>,
    pub scope: String,
}

/// Unit-labelled native observables and complete resolved original model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub schema_version: u32,
    pub canonical_document_sha256: String,
    pub study_id: String,
    pub request_sha256: String,
    pub resolved_model_json: String,
    pub frequencies_hz: Vec<f64>,
    pub evaluation_points_m: Vec<[f64; 3]>,
    pub response_spl_db: Vec<f64>,
    pub phase_radians: Vec<f64>,
    pub complex_pressure_peak_pa: Vec<[f64; 2]>,
    pub driver_impedance_ohm: Vec<Vec<Option<[f64; 2]>>>,
    pub driver_velocity_peak_m_per_s: Vec<Vec<[f64; 2]>>,
    pub spinorama: Option<serde_json::Value>,
    pub spinorama_unavailable: Option<String>,
    pub field_map: Option<FieldMap>,
    pub native_provenance: serde_json::Value,
    pub scope: String,
}

impl Run {
    /// Check saved axes/arrays against their frozen request without rerunning physics.
    ///
    /// # Errors
    /// Rejects mixed requests, malformed arrays, invalid masks and nonfinite observations.
    pub fn validate(&self, request: &Request) -> Result<(), String> {
        let settings = request.settings()?;
        let n = settings.frequency_points;
        if self.schema_version != 1
            || self.study_id.is_empty()
            || self.canonical_document_sha256.len() != 64
            || !self
                .canonical_document_sha256
                .bytes()
                .all(|c| c.is_ascii_hexdigit())
            || self.scope.is_empty()
            || self.spinorama.is_some() == self.spinorama_unavailable.is_some()
            || self.request_sha256 != request.sha256()?
            || self.frequencies_hz.len() != n
            || self.evaluation_points_m.len() != 1
            || self
                .evaluation_points_m
                .iter()
                .flatten()
                .any(|x| !x.is_finite())
            || self.response_spl_db.len() != n
            || self.phase_radians.len() != n
            || self.complex_pressure_peak_pa.len() != n
            || self.driver_impedance_ohm.len() != n
            || self.driver_velocity_peak_m_per_s.len() != n
            || self
                .response_spl_db
                .iter()
                .chain(&self.phase_radians)
                .chain(self.complex_pressure_peak_pa.iter().flatten())
                .any(|x| !x.is_finite())
            || self
                .driver_impedance_ohm
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
            || self
                .driver_velocity_peak_m_per_s
                .iter()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err("Invalid or mixed native Studio BEM result".into());
        }
        let model: serde_json::Value =
            serde_json::from_str(&self.resolved_model_json).map_err(|e| e.to_string())?;
        let drivers = 2 + model["additional_drivers"].as_array().map_or(0, Vec::len);
        if self.driver_impedance_ohm.iter().any(|r| r.len() != drivers)
            || self
                .driver_velocity_peak_m_per_s
                .iter()
                .any(|r| r.len() != drivers)
        {
            return Err("Studio driver matrices do not match resolved model source order".into());
        }
        for (i, &f) in self.frequencies_hz.iter().enumerate() {
            let expected = if n == 1 {
                settings.frequency_start_hz
            } else {
                (settings.frequency_start_hz.ln()
                    + i as f64 / (n - 1) as f64
                        * (settings.frequency_end_hz.ln() - settings.frequency_start_hz.ln()))
                .exp()
            };
            let [re, im] = self.complex_pressure_peak_pa[i];
            let magnitude = re.hypot(im);
            // Match the native peak-pressure-to-RMS SPL convention and silence floor.
            let spl = if magnitude > 1e-20 {
                20. * (magnitude / std::f64::consts::SQRT_2 / 20e-6).log10()
            } else {
                -120.
            };
            let phase = im.atan2(re);
            if (spl - self.response_spl_db[i]).abs() > 1e-9
                || (phase - self.phase_radians[i]).abs() > 1e-12
            {
                return Err(
                    "Studio SPL or phase does not close against saved peak complex pressure".into(),
                );
            }
            if !f.is_finite() || (f - expected).abs() > 1e-12 * expected {
                return Err(
                    "Studio BEM result frequencies differ from the original controls".into(),
                );
            }
        }
        match (&self.field_map, settings.field_map_frequency_hz) {
            (None, None) => {}
            (Some(map), Some(f)) => {
                if map.frequency_hz != f
                    || map.scope.is_empty()
                    || map.shape.contains(&0)
                    || map.shape[0].checked_mul(map.shape[1]) != Some(map.points_m.len())
                    || map.spl_db.len() != map.points_m.len()
                    || map.points_m.iter().flatten().any(|x| !x.is_finite())
                    || map.spl_db.iter().flatten().any(|x| !x.is_finite())
                {
                    return Err("Invalid Studio field-map grid or mask".into());
                }
            }
            _ => return Err("Studio field map presence differs from original controls".into()),
        }
        Ok(())
    }
}

/// Convert one frozen local Studio study into an enabled standalone project.
///
/// # Errors
/// Rejects unsupported intent, invalid bindings or inconsistent canonical inputs.
pub fn document(request: Request) -> Result<crate::document::ProjectDocument, String> {
    request.settings()?;
    let mut document = crate::document::ProjectDocument::from_studio_json(&request.source_json)
        .map_err(|e| e.to_string())?;
    document.studies[0].study.enabled = true;
    document.studies[0].study.id = "studio-product-bem".into();
    document.studies[0].inputs = Some(crate::document::StudyInputs::StudioProductBem {
        request: Box::new(request),
    });
    document.imports[0].gaps=vec!["Local Product BEM assets frozen; whole-speaker/SSH remain retained-only. Original one-receiver sweep does not provide CTA-2034 qualification.".into()];
    document.validate().map_err(|e| e.to_string())?;
    Ok(document)
}

/// Validate a result against its complete canonical source and selected study.
///
/// # Errors
/// Rejects disabled studies, changed snapshots, mixed identities and malformed results.
pub fn bind(
    document: &crate::document::ProjectDocument,
    study_id: &str,
    value: serde_json::Value,
) -> Result<Run, String> {
    document.validate().map_err(|e| e.to_string())?;
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("Enabled Studio study missing")?;
    let Some(crate::document::StudyInputs::StudioProductBem { request }) = &study.inputs else {
        return Err("Selected study is not frozen Studio Product BEM".into());
    };
    let result: Run = serde_json::from_value(value).map_err(|e| e.to_string())?;
    result.validate(request)?;
    let hash = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
    );
    if result.study_id != study_id || result.canonical_document_sha256 != hash {
        return Err("Studio result belongs to different scientific inputs".into());
    }
    Ok(result)
}
