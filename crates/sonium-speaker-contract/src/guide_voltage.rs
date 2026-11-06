//! Fixed-terminal-voltage objectives over frozen acoustic guide geometry trials.
//!
//! Original prescribed-source reports remain separate. Product-side reconstruction
//! is required to verify driver loading; these portable types do not solve physics.

// Rust guideline compliant 2026-10-09

use crate::{
    guide_design::{SampledChoice, Scores},
    guide_directivity::GuideBeamwidth,
    guide_driver::DriverOrigin,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Same positive RMS terminal voltage and original driver network for every candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drive {
    pub driver_id: String,
    pub label: String,
    pub origin: DriverOrigin,
    pub driver_json: String,
    pub driver_raw_sha256: String,
    /// Real positive terminal phasor, bypassing any original external drive transfer.
    pub terminal_voltage_rms_v: f64,
}
impl Drive {
    /// Validate portable identity and input limits without qualifying the driver network.
    ///
    /// # Errors
    /// Rejects malformed identity/model/hash, nonpositive voltage or inputs above16 MiB.
    pub fn validate(&self) -> Result<(), String> {
        if self.driver_id.is_empty()
            || self.driver_id == "."
            || self.driver_id == ".."
            || !self
                .driver_id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
            || self.label.trim().is_empty()
            || self.driver_json.len() > 16 * 1024 * 1024
            || self.driver_raw_sha256
                != format!("{:x}", Sha256::digest(self.driver_json.as_bytes()))
            || !self.terminal_voltage_rms_v.is_finite()
            || self.terminal_voltage_rms_v <= 0.
            || !serde_json::from_str::<serde_json::Value>(&self.driver_json)
                .map_err(|e| e.to_string())?
                .is_object()
        {
            return Err("Fixed terminal voltage needs valid named original driver bytes/hash and a positive finite RMS voltage".into());
        }
        Ok(())
    }
}

/// Loaded network and radiation values; levels are asymptotic coefficients, not receiver SPL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub frequency_hz: f64,
    /// False for retained guard samples outside the scored band.
    pub in_objective_band: bool,
    pub terminal_voltage_rms_v: [f64; 2],
    pub current_rms_a: [f64; 2],
    pub velocity_rms_m_per_s: [f64; 2],
    pub input_impedance_ohm: [f64; 2],
    pub on_axis_coefficient_pa_m: [f64; 2],
    /// 20 log10(|p r|/(20 microPa m)); not finite-distance SPL.
    pub coefficient_level_db_re_20upa_m: Option<f64>,
    pub beamwidth: GuideBeamwidth,
    pub peak_relative_db: Option<f64>,
    pub extra_regions: Option<usize>,
    pub electrical_power_w: f64,
    pub guide_power_w: f64,
    pub voltage_relative_residual: f64,
    pub force_relative_residual: f64,
    pub full_power_relative_defect: f64,
}

/// One candidate loaded against its own acoustic input impedance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub study_id: String,
    pub mouth_radius_m: f64,
    pub samples: Vec<Sample>,
    pub scores: Scores,
}

/// Reconstructible fixed-voltage objective alongside the unchanged prescribed-source report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub effective_driver_json: String,
    pub effective_driver_sha256: String,
    pub original_drive_transfer_bypassed: bool,
    pub cases: Vec<Case>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_tolerance: Option<crate::guide_design_tolerance::Report>,
    pub scope: String,
}
impl Report {
    /// Produce a constraints-first sampled choice without declaring an accepted design.
    pub fn sampled_choice(&self) -> SampledChoice {
        if let Some(tolerance) = &self.radius_tolerance {
            return tolerance.sampled_choice();
        }
        let mut ids = vec![];
        let mut lowest: Option<(&str, f64)> = None;
        for case in &self.cases {
            if let Some(score) = case
                .scores
                .rms_width_error_degrees
                .filter(|v| v.is_finite() && *v >= 0.)
                && case.scores.sampled_constraints_met
                && case.scores.constraint_failures.is_empty()
                && !case.samples.is_empty()
            {
                ids.push(case.study_id.clone());
                if lowest.is_none_or(|(_, old)| score < old) {
                    lowest = Some((&case.study_id, score));
                }
            }
        }
        SampledChoice {eligible_study_ids:ids,lowest_width_error_study_id:lowest.map(|(id,_)|id.into()),scope:"Exploratory fixed-terminal-voltage sampled choice only; no accepted design. Driver data, planar-source approximation, mesh/frequency/angle/quadrature, full-3D finalist and physical agreement remain unqualified.".into()}
    }
}
