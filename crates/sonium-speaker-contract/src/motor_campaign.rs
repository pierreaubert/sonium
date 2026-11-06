//! Frozen motor refinement inputs and exact mesh/quadrature admission counts.
//!
//! Plans carry no results or acceptance labels. The native journal persists the
//! complete plan before admission; a hash alone does not prove predeclaration.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    motor_cohort::{Criteria, Plan, Variation},
    motor_field::GridEstimate,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Required discriminator prevents confusion with other untagged campaign plans.
pub const FORMAT: &str = "sonium-motor-campaign-v1";

/// Five exact cases: adopted, then four independently varied numerical controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotorCampaignPlan {
    /// Required motor campaign discriminator.
    pub format: String,
    /// Contract version, currently one.
    pub schema_version: u32,
    /// Complete original product and studies, retained without physical changes.
    pub baseline: ProjectDocument,
    /// Enabled selected motor study in every case's document.
    pub study_id: String,
    /// Frozen source, numerical companions and six scalar criteria.
    pub cohort: Plan,
}

impl MotorCampaignPlan {
    /// Freeze companions and criteria around the selected original motor study.
    ///
    /// # Errors
    /// Rejects disabled/nonmotor selections, invalid sources, confounded controls,
    /// unsupported versions and any case exceeding its unchanged declared limits.
    pub fn prepare(
        baseline: ProjectDocument,
        study_id: String,
        variations: [Variation; 4],
        criteria: Criteria,
    ) -> Result<Self, String> {
        let adopted = selected(&baseline, &study_id)?.clone();
        let motor = baseline
            .product
            .motors
            .iter()
            .find(|motor| motor.id == adopted.motor_id)
            .ok_or("Selected motor source missing")?
            .clone();
        let plan = Self {
            format: FORMAT.into(),
            schema_version: 1,
            baseline,
            study_id,
            cohort: Plan {
                motor,
                adopted,
                variations,
                criteria,
            },
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Check source binding, isolated controls, criteria and every case's admission.
    ///
    /// # Errors
    /// Rejects changed baseline/adopted sources, malformed plans and exceeded
    /// per-case limits. Limits are never raised or controls reduced implicitly.
    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT || self.schema_version != 1 {
            return Err("Unsupported motor campaign format/version".into());
        }
        self.baseline.validate().map_err(|e| e.to_string())?;
        let adopted = selected(&self.baseline, &self.study_id)?;
        if adopted != &self.cohort.adopted
            || self
                .baseline
                .product
                .motors
                .iter()
                .find(|motor| motor.id == adopted.motor_id)
                != Some(&self.cohort.motor)
        {
            return Err("Motor campaign source or adopted study differs from baseline".into());
        }
        for variation in &self.cohort.variations {
            variation
                .study
                .estimate(&self.cohort.motor)
                .map_err(|e| format!("Motor {:?} companion admission: {e}", variation.axis))?;
        }
        self.cohort.validate()
    }

    /// Return one exact document, preserving all other sources and studies.
    ///
    /// Case zero is the unchanged adopted document. Cases one through four vary
    /// the selected settings in the frozen companion order, retaining its ID.
    ///
    /// # Errors
    /// Rejects invalid plans, indices outside five cases or invalid derived input.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        self.validate()?;
        let study = if index == 0 {
            &self.cohort.adopted
        } else {
            &self
                .cohort
                .variations
                .get(index - 1)
                .ok_or("Motor case index outside 0..5")?
                .study
        };
        let mut document = self.baseline.clone();
        let selected = document
            .studies
            .iter_mut()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Selected motor study missing")?;
        selected.inputs = Some(StudyInputs::MotorField {
            study: study.clone(),
        });
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }

    /// Return exact fine/coarse work counts for each of the five numerical cases.
    ///
    /// Counts are per field state. One bias and two incremental states are
    /// required; nonlinear continuation/Newton work is additional. These counts
    /// do not predict memory, elapsed time, serialized bytes or physical accuracy.
    ///
    /// # Errors
    /// Rejects invalid plans or cases exceeding their declared admission limits.
    pub fn work(&self) -> Result<Vec<GridEstimate>, String> {
        self.validate()?;
        std::iter::once(&self.cohort.adopted)
            .chain(self.cohort.variations.iter().map(|v| &v.study))
            .map(|study| {
                study
                    .estimate(&self.cohort.motor)
                    .map_err(|e| e.to_string())
            })
            .collect()
    }

    /// Hash all frozen inputs, ordered controls and scalar criteria after validation.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.validate()?;
        let encoded = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        Ok(format!("{:x}", Sha256::digest(encoded)))
    }
}

fn selected<'a>(
    document: &'a ProjectDocument,
    id: &str,
) -> Result<&'a crate::motor_field::Study, String> {
    match document
        .studies
        .iter()
        .find(|s| s.study.id == id && s.study.enabled)
        .and_then(|s| s.inputs.as_ref())
    {
        Some(StudyInputs::MotorField { study }) => Ok(study),
        _ => Err("Select an enabled canonical motor field study".into()),
    }
}
