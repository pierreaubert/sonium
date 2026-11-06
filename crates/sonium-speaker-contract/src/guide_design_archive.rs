//! Portable frozen design trials with exact original input and result strings.

// Rust guideline compliant 2026-10-09

use crate::{
    guide::GuideRun,
    guide_design::{DesignPlan, DesignReport, assess},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One original completed trial; immutable job identity is provenance, not ordering.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignArtifact {
    pub job_id: String,
    pub result_sha256: String,
    pub result_json: String,
}

/// Reconstructible trial comparison without any live job-store dependency.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignArchive {
    pub schema_version: u32,
    pub plan: DesignPlan,
    pub input_snapshot_json: String,
    pub input_sha256: String,
    pub cases: Vec<DesignArtifact>,
    pub report: DesignReport,
    /// Product-verified loaded objectives; absent in legacy source-only archives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voltage: Option<crate::guide_voltage::Report>,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl DesignArchive {
    /// Builds a bounded archive after verifying every exact frozen artifact.
    ///
    /// Raw input is limited to 64 MiB and aggregate result strings to 128 MiB,
    /// matching existing component-report bounds. These are artifact-size limits,
    /// not peak-memory or solve-time limits. Case order follows the frozen plan.
    ///
    /// # Errors
    /// Rejects changed input/result bytes, duplicate IDs, missing/misordered cases,
    /// malformed results and incompatible frozen studies or target reports.
    pub fn build(
        plan: DesignPlan,
        input_snapshot_json: String,
        cases: Vec<DesignArtifact>,
    ) -> Result<Self, String> {
        if input_snapshot_json.len() > 64 * 1024 * 1024
            || cases.len() != plan.mouth_radii_m.len()
            || cases
                .iter()
                .map(|c| c.result_json.len())
                .try_fold(0usize, usize::checked_add)
                .is_none_or(|n| n > 128 * 1024 * 1024)
        {
            return Err(
                "Design archive exceeds bounded input/result capacity or has missing cases".into(),
            );
        }
        let expected =
            serde_json::to_string_pretty(&plan.document()?).map_err(|e| e.to_string())?;
        if expected != input_snapshot_json {
            return Err("Design input differs from the exact frozen snapshot".into());
        }
        let mut runs = vec![];
        for (i, artifact) in cases.iter().enumerate() {
            if artifact.job_id.is_empty()
                || artifact.job_id.len() > 256
                || !artifact
                    .job_id
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
                || cases[..i].iter().any(|c| c.job_id == artifact.job_id)
                || digest(artifact.result_json.as_bytes()) != artifact.result_sha256
            {
                return Err("Design artifact identity or original result hash changed".into());
            }
            let run: GuideRun =
                serde_json::from_str(&artifact.result_json).map_err(|e| e.to_string())?;
            if run.study_id != plan.case_study_id(i)? {
                return Err("Design cases are missing, duplicated or out of plan order".into());
            }
            runs.push(run);
        }
        let report = assess(&plan, &runs)?;
        let input_sha256 = digest(input_snapshot_json.as_bytes());
        Ok(Self {
            schema_version: 1,
            plan,
            input_snapshot_json,
            input_sha256,
            cases,
            report,
            voltage: None,
        })
    }

    /// Reconstructs scores and checks that the saved report remains exact.
    ///
    /// # Errors
    /// Rejects unsupported versions, altered scientific bytes/identities or scores.
    pub fn validate(&self) -> Result<(), String> {
        if self.plan.drive.is_some() || self.voltage.is_some() {
            return Err(
                "Fixed-voltage design archives require product-worker reconstruction".into(),
            );
        }
        self.validate_originals()
    }

    /// Reconstruct original acoustic artifacts and prescribed-source scores only.
    ///
    /// Product verification must additionally reconstruct any loaded voltage report.
    ///
    /// # Errors
    /// Rejects changed source identities, scope, original bytes or source scores.
    pub fn validate_originals(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("Unsupported design archive version".into());
        }
        let rebuilt = Self::build(
            self.plan.clone(),
            self.input_snapshot_json.clone(),
            self.cases.clone(),
        )?;
        if rebuilt.input_sha256 != self.input_sha256 || rebuilt.report != self.report {
            return Err(
                "Design archive report or input identity differs from original evidence".into(),
            );
        }
        Ok(())
    }
}
