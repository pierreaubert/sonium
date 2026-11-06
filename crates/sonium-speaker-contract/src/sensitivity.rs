//! Controlled two-design, two-assumption comparisons with replayable observed rankings.
//!
//! Scenario ranges are not probability distributions or numerical error bounds.
//! The input archive retains every original artifact; all reports are replayed.

// Rust guideline compliant 2026-10-09

use crate::{document::ProjectDocument, evidence::EvidenceArchive};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const SCOPE: &str = "Observed ranking at two declared assumption values and saved frequencies only. Scenario envelopes are sampled ranges, not confidence intervals or bounds between samples. Decision margins do not bound numerical error. No robust-design, full-band, load-convergence or measured-hardware qualification.";

/// Target and controlled parameter identities for an ordered 2×2 experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensitivityPlan {
    /// Numeric circuit-law parameter changed between designs A and B.
    pub design_path: String,
    /// Numeric lumped-driver parameter changed between assumption scenarios.
    pub assumption_path: String,
    /// On-axis engineering target in reported dB re 20 micropascals.
    pub target_db: Vec<f64>,
    /// Nonnegative frequency weights on the exact saved grid.
    pub frequency_weights: Vec<f64>,
    /// Absolute score difference treated as an unresolved tie, in dB.
    pub decision_margin_db: f64,
}

/// Observed lower-error design under one assumption value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedPreference {
    /// Design A has lower weighted target error beyond the declared margin.
    A,
    /// Design B has lower weighted target error beyond the declared margin.
    B,
    /// The scores lie within the declared decision margin.
    Unresolved,
}

/// Scenario-specific scores under the same target and observation contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioScore {
    /// Driver assumption value in its canonical parameter units.
    pub assumption_value: f64,
    /// Weighted RMS on-axis target errors for designs A and B, in dB.
    pub design_error_rms_db: [f64; 2],
    /// Design B error minus design A error; negative favors B.
    pub b_minus_a_error_db: f64,
    /// Observed preference using the declared decision margin.
    pub observed_preference: ObservedPreference,
}

/// Sampled response range for one design across the two assumptions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioEnvelope {
    /// Smaller saved response at each frequency, in reported dB.
    pub minimum_db: Vec<f64>,
    /// Larger saved response at each frequency, in reported dB.
    pub maximum_db: Vec<f64>,
}

/// Recomputed scenario findings, explicitly separated from physical qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensitivityReport {
    /// Canonical parameter values for designs A and B.
    pub design_values: [f64; 2],
    /// Scores at the first and second assumption values.
    pub scenarios: [ScenarioScore; 2],
    /// Sampled response ranges for A and B, respectively.
    pub design_envelopes: [ScenarioEnvelope; 2],
    /// True only when strict observed preferences are opposite.
    pub observed_ranking_reversed: bool,
    /// True when either scenario lies within the declared decision margin.
    pub has_unresolved_preference: bool,
    /// Limits preventing interpretation as measured or robust-design evidence.
    pub scope: String,
}

/// Original four-case evidence plus a replayable controlled sensitivity assessment.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensitivityArchive {
    /// Sensitivity archive schema, currently one.
    pub schema_version: u32,
    /// Immutable originals ordered A/s0, B/s0, A/s1, B/s1.
    pub evidence: EvidenceArchive,
    /// Declared parameters, target, weights and decision margin.
    pub sensitivity_plan: SensitivityPlan,
    /// Derived scores and sampled response ranges.
    pub sensitivity_report: SensitivityReport,
}

pub(crate) fn allowed(path: &str, design: bool) -> bool {
    if design {
        path.starts_with("/product/passive_circuit/")
            && ["capacitance_f", "inductance_h", "resistance_ohm"]
                .iter()
                .any(|p| path.ends_with(&format!("/law/{p}")))
    } else {
        path.starts_with("/product/drivers/")
            && [
                "re_ohm",
                "le_h",
                "bl_t_m",
                "mms_kg",
                "cms_m_per_n",
                "rms_n_s_per_m",
            ]
            .iter()
            .any(|p| path.ends_with(&format!("/lumped/{p}")))
    }
}

fn documents(evidence: &EvidenceArchive) -> Result<Vec<Value>, String> {
    if evidence.cases.len() != 4 {
        return Err("Sensitivity needs exactly four cases ordered A/s0, B/s0, A/s1, B/s1".into());
    }
    evidence
        .cases
        .iter()
        .map(|c| {
            let document =
                ProjectDocument::decode(&c.input_snapshot_json).map_err(|e| e.to_string())?;
            serde_json::to_value(document).map_err(|e| e.to_string())
        })
        .collect()
}

fn preference(delta: f64, margin: f64) -> ObservedPreference {
    if delta > margin {
        ObservedPreference::A
    } else if delta < -margin {
        ObservedPreference::B
    } else {
        ObservedPreference::Unresolved
    }
}

fn score(curve: &[f64], target: &[f64], weights: &[f64], total: f64) -> Result<f64, String> {
    let mut norm = 0_f64;
    for ((value, target), weight) in curve.iter().zip(target).zip(weights) {
        norm = norm.hypot((value - target) * (weight / total).sqrt());
    }
    if norm.is_finite() {
        Ok(norm)
    } else {
        Err("Sensitivity target error exceeds finite numeric range".into())
    }
}

impl SensitivityPlan {
    /// Infers the two supported parameter paths and declares a flat target.
    ///
    /// # Errors
    /// Rejects missing/ambiguous circuit or driver changes, invalid targets,
    /// or nonfactorial cases when the resulting plan is evaluated.
    pub fn infer_flat(evidence: &EvidenceArchive, target_db: f64) -> Result<Self, String> {
        evidence.validate()?;
        documents(evidence)?;
        if !target_db.is_finite() {
            return Err("Sensitivity target must be finite".into());
        }
        let paths = |candidate: usize, design: bool| {
            evidence
                .report
                .baseline_comparisons
                .iter()
                .find(|c| c.candidate_case == candidate)
                .map(|c| {
                    c.changed_paths
                        .iter()
                        .filter(|p| allowed(p, design))
                        .cloned()
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };
        let design = paths(1, true);
        let assumption = paths(2, false);
        if design.len() != 1 || assumption.len() != 1 {
            return Err("Declare one numeric circuit-law change in case 2 and one lumped-driver assumption change in case 3".into());
        }
        Ok(Self {
            design_path: design[0].clone(),
            assumption_path: assumption[0].clone(),
            target_db: vec![target_db; evidence.report.frequencies_hz.len()],
            frequency_weights: vec![1.; evidence.report.frequencies_hz.len()],
            // A display decision margin, not a numerical uncertainty estimate.
            decision_margin_db: 0.05,
        })
    }
}

impl SensitivityArchive {
    /// Checks factorial controls and evaluates observed design preferences.
    ///
    /// # Errors
    /// Rejects incomplete/reordered/confounded cases, unsupported parameter
    /// paths, changed mesh/drive/receiver settings, or invalid scoring inputs.
    pub fn build(evidence: EvidenceArchive, plan: SensitivityPlan) -> Result<Self, String> {
        evidence.validate()?;
        let mut docs = documents(&evidence)?;
        if evidence
            .cases
            .windows(2)
            .any(|c| c[0].study_id != c[1].study_id)
        {
            return Err(
                "Sensitivity requires the same executed study identity in all four cases".into(),
            );
        }
        let mut solver_identity = None;
        for case in &evidence.cases {
            let raw: Value = serde_json::from_str(&case.result_json).map_err(|e| e.to_string())?;
            let provenance = &raw["solver_provenance"];
            if provenance["residual_gate"]["status"] != "passed" {
                return Err(
                    "Sensitivity requires passed saved residual gates for every case".into(),
                );
            }
            let identity = (
                provenance["backend"].clone(),
                provenance["precision"].clone(),
            );
            if identity.0.is_null()
                || identity.1.is_null()
                || solver_identity
                    .as_ref()
                    .is_some_and(|prior| prior != &identity)
            {
                return Err(
                    "Sensitivity requires matching declared solver backend and precision".into(),
                );
            }
            solver_identity = Some(identity);
        }
        let n = evidence.report.frequencies_hz.len();
        let total: f64 = plan.frequency_weights.iter().sum();
        if !allowed(&plan.design_path, true)
            || !allowed(&plan.assumption_path, false)
            || plan.target_db.len() != n
            || plan.target_db.iter().any(|v| !v.is_finite())
            || plan.frequency_weights.len() != n
            || plan
                .frequency_weights
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || !total.is_finite()
            || total <= 0.
            || !plan.decision_margin_db.is_finite()
            || plan.decision_margin_db < 0.
        {
            return Err("Sensitivity requires supported numeric paths, finite matching target/weights and a nonnegative decision margin".into());
        }
        let values = |path: &str| {
            docs.iter()
                .map(|d| {
                    d.pointer(path)
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite() && *v > 0.)
                        .ok_or_else(|| {
                            format!("Missing positive numeric sensitivity parameter {path}")
                        })
                })
                .collect::<Result<Vec<_>, String>>()
        };
        let design = values(&plan.design_path)?;
        let assumption = values(&plan.assumption_path)?;
        if design[0] != design[2]
            || design[1] != design[3]
            || design[0] == design[1]
            || assumption[0] != assumption[1]
            || assumption[2] != assumption[3]
            || assumption[0] == assumption[2]
        {
            return Err("Cases do not form A/s0, B/s0, A/s1, B/s1 with identical design values across scenarios".into());
        }
        for doc in &mut docs {
            if let Some(object) = doc.as_object_mut() {
                object.remove("name");
            }
            *doc.pointer_mut(&plan.design_path)
                .ok_or("missing design parameter")? = Value::Null;
            *doc.pointer_mut(&plan.assumption_path)
                .ok_or("missing assumption parameter")? = Value::Null;
        }
        if docs.windows(2).any(|d| d[0] != d[1]) {
            return Err("Confounded sensitivity experiment: inputs other than the declared design, assumption and project name changed".into());
        }
        let curves = &evidence.report.on_axis_curves_db;
        let scenario = |index: usize| -> Result<ScenarioScore, String> {
            let a = score(
                &curves[index],
                &plan.target_db,
                &plan.frequency_weights,
                total,
            )?;
            let b = score(
                &curves[index + 1],
                &plan.target_db,
                &plan.frequency_weights,
                total,
            )?;
            let delta = b - a;
            Ok(ScenarioScore {
                assumption_value: assumption[index],
                design_error_rms_db: [a, b],
                b_minus_a_error_db: delta,
                observed_preference: preference(delta, plan.decision_margin_db),
            })
        };
        let scenarios = [scenario(0)?, scenario(2)?];
        let envelope = |a: usize, b: usize| ScenarioEnvelope {
            minimum_db: curves[a]
                .iter()
                .zip(&curves[b])
                .map(|(a, b)| a.min(*b))
                .collect(),
            maximum_db: curves[a]
                .iter()
                .zip(&curves[b])
                .map(|(a, b)| a.max(*b))
                .collect(),
        };
        let reversed = matches!(
            (
                scenarios[0].observed_preference,
                scenarios[1].observed_preference
            ),
            (ObservedPreference::A, ObservedPreference::B)
                | (ObservedPreference::B, ObservedPreference::A)
        );
        let unresolved = scenarios
            .iter()
            .any(|s| s.observed_preference == ObservedPreference::Unresolved);
        let report = SensitivityReport {
            design_values: [design[0], design[1]],
            scenarios,
            design_envelopes: [envelope(0, 2), envelope(1, 3)],
            observed_ranking_reversed: reversed,
            has_unresolved_preference: unresolved,
            scope: SCOPE.into(),
        };
        Ok(Self {
            schema_version: 1,
            evidence,
            sensitivity_plan: plan,
            sensitivity_report: report,
        })
    }

    /// Replays original artifacts, controls, scores, ranges and ranking labels.
    ///
    /// # Errors
    /// Rejects changed artifacts, invalid controls, unsupported schema or report edits.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("Unsupported sensitivity archive version".into());
        }
        let rebuilt = Self::build(self.evidence.clone(), self.sensitivity_plan.clone())?;
        if rebuilt.sensitivity_report != self.sensitivity_report {
            return Err("Sensitivity scores, scenario ranges or observed ranking changed".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_error_has_an_analytic_reference_and_normalizes_weights() {
        assert_eq!(
            score(&[3., 4.], &[0., 0.], &[1., 1.], 2.).unwrap(),
            (12.5_f64).sqrt()
        );
        assert_eq!(
            score(&[3., 4.], &[0., 0.], &[10., 10.], 20.).unwrap(),
            (12.5_f64).sqrt()
        );
    }
    #[test]
    fn decision_margin_preserves_ties_and_sign() {
        assert_eq!(preference(0.05, 0.05), ObservedPreference::Unresolved);
        assert_eq!(preference(-0.05, 0.05), ObservedPreference::Unresolved);
        assert_eq!(preference(0.1, 0.05), ObservedPreference::A);
        assert_eq!(preference(-0.1, 0.05), ObservedPreference::B);
    }
}
