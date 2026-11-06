//! Frozen four-case sensitivity plans shared by native execution and replay.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    sensitivity::SensitivityPlan,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// An executable parameter from the current baseline, in canonical units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterChoice {
    /// Canonical JSON pointer; no hidden replacement geometry.
    pub path: String,
    /// Value in the frozen baseline.
    pub value: f64,
}

/// Complete immutable input for exactly four native sensitivity jobs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensitivityCampaignPlan {
    /// Current plan format version.
    pub schema_version: u32,
    /// Scientific baseline retained before any execution.
    pub baseline: ProjectDocument,
    /// Enabled canonical passive-radiation study.
    pub study_id: String,
    /// Design parameter and its two declared values.
    pub design_path: String,
    /// Design A/B values in canonical units.
    pub design_values: [f64; 2],
    /// Driver assumption parameter shared across designs.
    pub assumption_path: String,
    /// Two sampled assumptions, not probability bounds.
    pub assumption_values: [f64; 2],
    /// Target, weights and decision margin fixed before admission.
    pub assessment: SensitivityPlan,
}

fn scan(value: &Value, path: &str, design: bool, out: &mut Vec<ParameterChoice>) {
    if crate::sensitivity::allowed(path, design) {
        if let Some(value) = value.as_f64().filter(|v| v.is_finite() && *v > 0.) {
            out.push(ParameterChoice {
                path: path.into(),
                value,
            });
        }
        return;
    }
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                scan(v, &format!("{path}/{k}"), design, out)
            }
        }
        Value::Array(array) => {
            for (i, v) in array.iter().enumerate() {
                scan(v, &format!("{path}/{i}"), design, out)
            }
        }
        _ => {}
    }
}

/// Lists active circuit-law choices and driver assumptions without solving.
///
/// # Errors
/// Rejects invalid documents, noncanonical/nested campaigns or missing source studies.
pub fn parameter_choices(
    document: &ProjectDocument,
    study_id: &str,
) -> Result<(Vec<ParameterChoice>, Vec<ParameterChoice>), String> {
    document.validate().map_err(|e| e.to_string())?;
    let source = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .and_then(|s| s.inputs.as_ref());
    let Some(StudyInputs::PassiveRadiation {
        system_study_id,
        crossover_campaign: None,
        all_switch_states: false,
        ..
    }) = source
    else {
        return Err("Select an enabled canonical passive-radiation study without a nested optimisation/switch campaign".into());
    };
    let Some(StudyInputs::PassiveSystem {
        drive,
        switch_states,
        ..
    }) = document
        .studies
        .iter()
        .find(|s| s.study.id == *system_study_id)
        .and_then(|s| s.inputs.as_ref())
    else {
        return Err("Missing passive source study".into());
    };
    if drive.points > 512 {
        return Err("Sensitivity result viewer admits at most 512 saved frequencies".into());
    }
    let value = serde_json::to_value(document).map_err(|e| e.to_string())?;
    let mut designs = vec![];
    let mut assumptions = vec![];
    scan(&value, "", true, &mut designs);
    scan(&value, "", false, &mut assumptions);
    // Only branches selected in the baseline circuit can be design choices.
    designs.retain(|choice| {
        let parts: Vec<_> = choice.path.split('/').collect();
        if parts.get(3) != Some(&"controls") {
            return true;
        }
        let Some(control) = parts
            .get(4)
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|i| value["product"]["passive_circuit"]["controls"].get(i))
        else {
            return false;
        };
        let Some(position) = parts
            .get(6)
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|i| control["positions"].get(i))
        else {
            return false;
        };
        switch_states
            .iter()
            .any(|s| control["id"] == s.control_id && position["id"] == s.position_id)
    });
    // Prefer capacitance and mechanical damping for the initial native preview.
    designs.sort_by_key(|p| (!p.path.ends_with("/capacitance_f"), p.path.clone()));
    assumptions.sort_by_key(|p| (!p.path.ends_with("/rms_n_s_per_m"), p.path.clone()));
    if designs.is_empty() || assumptions.is_empty() {
        return Err("Baseline has no supported active circuit/driver parameter pair".into());
    }
    Ok((designs, assumptions))
}

impl SensitivityCampaignPlan {
    /// Prepares declared values from selected baseline parameters and display presets.
    ///
    /// # Errors
    /// Rejects unavailable choices, invalid target/ranges or invalid generated cases.
    pub fn prepare(
        baseline: ProjectDocument,
        study_id: String,
        selection: [usize; 2],
        factors: [[f64; 2]; 2],
        target_db: f64,
    ) -> Result<Self, String> {
        let (designs, assumptions) = parameter_choices(&baseline, &study_id)?;
        let design = designs
            .get(selection[0])
            .ok_or("Unavailable design parameter")?;
        let assumption = assumptions
            .get(selection[1])
            .ok_or("Unavailable driver assumption")?;
        let Some(StudyInputs::PassiveRadiation {
            system_study_id, ..
        }) = baseline
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Missing radiation study".into());
        };
        let Some(StudyInputs::PassiveSystem { drive, .. }) = baseline
            .studies
            .iter()
            .find(|s| s.study.id == *system_study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Missing source study".into());
        };
        let assessment = SensitivityPlan {
            design_path: design.path.clone(),
            assumption_path: assumption.path.clone(),
            target_db: vec![target_db; drive.points],
            frequency_weights: vec![1.; drive.points],
            decision_margin_db: 0.05,
        };
        let plan = Self {
            schema_version: 1,
            study_id,
            design_path: design.path.clone(),
            design_values: factors[0].map(|f| f * design.value),
            assumption_path: assumption.path.clone(),
            assumption_values: factors[1].map(|f| f * assumption.value),
            assessment,
            baseline,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Generates one exact factorial case; baseline inputs remain unchanged.
    ///
    /// # Errors
    /// Rejects out-of-range indices, missing parameter paths or invalid generated inputs.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        if index >= 4 {
            return Err("Sensitivity case index must be in 0..4".into());
        }
        let mut value = serde_json::to_value(&self.baseline).map_err(|e| e.to_string())?;
        *value
            .pointer_mut(&self.design_path)
            .ok_or("Missing campaign design path")? =
            serde_json::json!(self.design_values[index % 2]);
        *value
            .pointer_mut(&self.assumption_path)
            .ok_or("Missing campaign assumption path")? =
            serde_json::json!(self.assumption_values[index / 2]);
        value["name"] = serde_json::json!(format!(
            "{} · design {} / assumption {}",
            self.baseline.name,
            if index.is_multiple_of(2) { "A" } else { "B" },
            index / 2
        ));
        ProjectDocument::decode(&value.to_string()).map_err(|e| e.to_string())
    }

    /// Validates every case before the first job is admitted.
    ///
    /// # Errors
    /// Rejects unsupported controls, schema, target/weights or invalid case inputs.
    pub fn validate(&self) -> Result<(), String> {
        let (designs, assumptions) = parameter_choices(&self.baseline, &self.study_id)?;
        if self.schema_version != 1
            || !designs.iter().any(|p| p.path == self.design_path)
            || !assumptions.iter().any(|p| p.path == self.assumption_path)
            || self
                .design_values
                .iter()
                .chain(&self.assumption_values)
                .any(|v| !v.is_finite() || *v <= 0.)
            || self.design_values[0] == self.design_values[1]
            || self.assumption_values[0] == self.assumption_values[1]
            || self.assessment.design_path != self.design_path
            || self.assessment.assumption_path != self.assumption_path
        {
            return Err("Invalid sensitivity campaign controls or parameter values".into());
        }
        let Some(StudyInputs::PassiveRadiation {
            system_study_id, ..
        }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Missing radiation study".into());
        };
        let Some(StudyInputs::PassiveSystem { drive, .. }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == *system_study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Missing source study".into());
        };
        let p = &self.assessment;
        let sum: f64 = p.frequency_weights.iter().sum();
        if p.target_db.len() != drive.points
            || p.frequency_weights.len() != drive.points
            || p.target_db.iter().any(|v| !v.is_finite())
            || p.frequency_weights
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || !sum.is_finite()
            || sum <= 0.
            || !p.decision_margin_db.is_finite()
            || p.decision_margin_db < 0.
        {
            return Err("Campaign target, weights or decision margin are invalid".into());
        }
        for index in 0..4 {
            self.case_document(index)?;
        }
        Ok(())
    }

    /// Identifies the complete frozen plan, including baseline and scoring protocol.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.validate()?;
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}
