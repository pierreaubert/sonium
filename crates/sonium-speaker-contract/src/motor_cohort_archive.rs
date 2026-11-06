//! Portable cohort manifests referencing exact original input/result objects.
//!
//! Readers provide object streams by digest; no external paths, service access,
//! solving or writing occurs here. Each original is verified and released before
//! the next member, keeping full-field retention separate from scalar display.
//! Version one preserves existing inline input/result limits. Version two adds
//! separately bounded metadata/original references and streams full field checks;
//! originals are never truncated or accumulated in a result JSON string.

// Rust guideline compliant 2026-10-09

use crate::{
    document::ProjectDocument,
    execution_evidence::{CampaignExecution, MAX_RECEIPT_BYTES, WorkerLimitReceipt},
    motor_archive::{bind_metadata, bind_result},
    motor_cohort::{Assessment, Plan, VerifiedMember, assess_verified},
    motor_field::ResultData,
    motor_field_artifact::{
        Artifact, MAX_FIELD_BYTES, MAX_MANIFEST_BYTES as MAX_RESULT_MANIFEST_BYTES,
    },
    report_bundle::{MAX_REPORT_INPUT_BYTES, MAX_REPORT_RESULT_BYTES},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Read;

/// Discriminator for manifests containing content-addressed motor cohort objects.
pub const FORMAT: &str = "sonium-motor-cohort-archive-v1";
/// Version two supports explicit external original fields alongside inline members.
pub const EXTERNAL_FORMAT: &str = "sonium-motor-cohort-archive-v2";
/// Version three retains frozen execution requests and exact worker receipts.
pub const EXECUTION_FORMAT: &str = "sonium-motor-cohort-archive-v3";
/// Maximum exact plan bytes; metadata is bounded separately from scientific data.
pub const MAX_PLAN_BYTES: usize = 2 * 1024 * 1024;
/// Maximum encoded manifest bytes, including escaped plan and object descriptors.
pub const MAX_MANIFEST_BYTES: usize = 8 * 1024 * 1024;

/// Digest and exact byte count of one complete original object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRef {
    /// Lowercase SHA-256 hex, never a filesystem path or URL.
    pub sha256: String,
    /// Exact original byte count, checked before and after reading.
    pub bytes: usize,
}

impl ArtifactRef {
    fn validate(&self, limit: usize) -> Result<(), String> {
        if self.bytes == 0
            || self.bytes > limit
            || self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err("Invalid or oversized motor cohort object reference".into());
        }
        Ok(())
    }
}

/// One exact submitted input and completed result, retained as separate objects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    /// Enabled motor study in this member's original submitted document.
    pub study_id: String,
    /// Exact input bytes, including whitespace and all physical sources.
    pub input: ArtifactRef,
    /// Exact inline result or bounded external result manifest bytes.
    pub result: ArtifactRef,
    /// Complete external original; absent only when result contains inline fields.
    /// Version one forbids this reference. Version two checks its exact binding
    /// to the external result manifest before opening the original stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<ArtifactRef>,
    /// Exact job identity and optional installed-limit receipt in version three.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<MemberExecution>,
}

/// Historical execution identity for one complete original result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberExecution {
    /// Original admitted job, derived from the frozen campaign identity.
    pub job_id: String,
    /// Exact original child receipt; required for a requested limit.
    /// An explicitly uncapped job has no measured installed-limit claim.
    pub receipt: Option<ArtifactRef>,
}

impl Member {
    /// Iterate every retained full object, including an external original.
    pub fn references(&self) -> impl Iterator<Item = &ArtifactRef> {
        std::iter::once(&self.input)
            .chain(std::iter::once(&self.result))
            .chain(self.field.iter())
            .chain(self.execution.iter().filter_map(|e| e.receipt.as_ref()))
    }
}

/// Untrusted portable cohort envelope, requiring verification and recomputation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Must equal [`FORMAT`] or [`EXTERNAL_FORMAT`] with its matching version.
    pub format: String,
    /// Envelope schema, one for inline v1 or two for mixed/external v2.
    pub schema_version: u32,
    /// Exact serialized plan bytes, retained without reformatting.
    pub plan_json: String,
    /// Digest of the exact plan string, distinct from its typed plan identity.
    pub plan_sha256: String,
    /// Original result at the one adopted setting.
    pub adopted: Member,
    /// Up to four original companion results; omitted members remain unassessed.
    pub companions: Vec<Member>,
    /// Frozen execution request; absent in legacy version-one/two packages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<CampaignExecution>,
}

/// Recomputed state after original object and physical/numerical binding checks.
#[derive(Debug)]
pub struct Validated {
    /// Validated physical source, adopted controls, variations and criteria.
    pub plan: Plan,
    /// Newly computed scalar rows, never imported acceptance labels.
    pub assessment: Assessment,
    /// Original requested/installed records verified against retained inputs.
    pub execution_receipts: Vec<WorkerLimitReceipt>,
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn decode_error(what: &str, error: serde_json::Error) -> String {
    format!(
        "Invalid motor cohort {what} at line {}, column {} ({:?})",
        error.line(),
        error.column(),
        error.classify()
    )
}

impl Manifest {
    /// Decode bounded metadata without opening any referenced object.
    ///
    /// # Errors
    /// Rejects oversized/malformed manifests and invalid plans or references.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err("Motor cohort manifest exceeds metadata byte limit".into());
        }
        let manifest: Self =
            serde_json::from_slice(bytes).map_err(|e| decode_error("manifest", e))?;
        manifest.validate_structure()?;
        Ok(manifest)
    }

    /// Validate metadata and plan before invoking an object provider.
    ///
    /// # Errors
    /// Rejects unsupported schemas, changed plan bytes, malformed references,
    /// invalid study identities, excessive member counts and invalid plans.
    pub fn validate_structure(&self) -> Result<Plan, String> {
        let legacy = self.format == FORMAT && self.schema_version == 1;
        let external = self.format == EXTERNAL_FORMAT && self.schema_version == 2;
        let execution = self.format == EXECUTION_FORMAT && self.schema_version == 3;
        if (!legacy && !external && !execution)
            || self.companions.len() > 4
            || self.plan_json.len() > MAX_PLAN_BYTES
            || self.plan_sha256 != hash(self.plan_json.as_bytes())
        {
            return Err("Invalid motor cohort envelope, plan identity or metadata size".into());
        }
        let plan: Plan =
            serde_json::from_str(&self.plan_json).map_err(|e| decode_error("plan", e))?;
        plan.validate()?;
        match (&self.execution, execution) {
            (Some(request), true) => request.validate()?,
            (None, false) => {}
            _ => return Err("Motor cohort version and frozen execution request disagree".into()),
        }
        let mut job_ids = std::collections::BTreeSet::new();
        for (index, member) in std::iter::once(&self.adopted)
            .chain(&self.companions)
            .enumerate()
        {
            if member.study_id.trim().is_empty() || member.study_id.len() > 256 {
                return Err("Invalid motor cohort member study identity".into());
            }
            member.input.validate(MAX_REPORT_INPUT_BYTES)?;
            if let Some(field) = &member.field {
                if legacy {
                    return Err("Version one motor cohorts cannot reference external fields".into());
                }
                member.result.validate(MAX_RESULT_MANIFEST_BYTES)?;
                field.validate(MAX_FIELD_BYTES as usize)?;
            } else {
                member.result.validate(MAX_REPORT_RESULT_BYTES)?;
            }
            match (&self.execution, &member.execution) {
                (Some(request), Some(case)) => {
                    let allowed = (if index == 0 { 0..1 } else { 1..5 })
                        .any(|i| case.job_id == format!("{}-case-{i}", request.campaign_id));
                    if !allowed
                        || !job_ids.insert(&case.job_id)
                        || case.receipt.is_some() != request.policy.limits.is_some()
                    {
                        return Err(
                            "Motor member execution identity or receipt requirement differs".into(),
                        );
                    }
                    if let Some(reference) = &case.receipt {
                        reference.validate(MAX_RECEIPT_BYTES)?;
                    }
                }
                (None, None) => {}
                _ => return Err("Motor member has missing or unexpected execution evidence".into()),
            }
        }
        Ok(plan)
    }

    /// Verify complete original streams and recompute every available scalar row.
    ///
    /// Run outside the UI event loop. The provider resolves only validated object
    /// digests and must retain the original objects for later export/inspection.
    /// At most the declared byte count plus one is read from a stream. Originals
    /// are processed sequentially; only private validated scalar capabilities
    /// survive between members. Missing declared objects are errors, whereas
    /// companions omitted from the manifest remain explicitly unassessed.
    ///
    /// # Errors
    /// Rejects invalid manifests, missing/truncated/oversized/corrupt objects,
    /// malformed originals, failed source/producer bindings, wrong adopted
    /// settings, duplicate or unplanned companions and invalid comparisons.
    pub fn validate_with<'a>(
        &self,
        mut open: impl FnMut(&ArtifactRef) -> Result<Box<dyn Read + 'a>, String>,
    ) -> Result<Validated, String> {
        let plan = self.validate_structure()?;
        let mut execution_receipts = Vec::new();
        let mut load = |member: &Member| -> Result<VerifiedMember, String> {
            let input = read_object(&member.input, &mut open)?;
            let text =
                std::str::from_utf8(&input).map_err(|_| "Motor cohort input is not UTF-8")?;
            let document = ProjectDocument::decode(text).map_err(|e| e.to_string())?;
            drop(input);
            if let (Some(request), Some(case)) = (&self.execution, &member.execution) {
                let index = (0..5)
                    .find(|i| case.job_id == format!("{}-case-{i}", request.campaign_id))
                    .ok_or("Motor execution case identity missing")?;
                let expected = if index == 0 {
                    &plan.adopted
                } else {
                    &plan.variations[index - 1].study
                };
                let actual = document
                    .studies
                    .iter()
                    .find(|s| s.study.id == member.study_id)
                    .and_then(|s| s.inputs.as_ref());
                if !matches!(actual, Some(crate::document::StudyInputs::MotorField { study }) if study == expected)
                {
                    return Err(
                        "Motor execution case differs from its declared scientific setting".into(),
                    );
                }
                // Restore only the selected adopted setting. Every other byte-
                // independent project value must reconstruct the original full
                // scientific campaign fingerprint, including unrelated studies.
                let mut baseline = document.clone();
                baseline
                    .studies
                    .iter_mut()
                    .find(|s| s.study.id == member.study_id)
                    .ok_or("Motor execution study missing")?
                    .inputs = Some(crate::document::StudyInputs::MotorField {
                    study: plan.adopted.clone(),
                });
                let full_plan = crate::motor_campaign::MotorCampaignPlan::prepare(
                    baseline,
                    member.study_id.clone(),
                    plan.variations.clone(),
                    plan.criteria.clone(),
                )?;
                if full_plan.fingerprint()? != request.plan_sha256 {
                    return Err(
                        "Motor execution request differs from the complete scientific campaign"
                            .into(),
                    );
                }
                if let Some(reference) = &case.receipt {
                    let raw = read_object(reference, &mut open)?;
                    let receipt: WorkerLimitReceipt = serde_json::from_slice(&raw)
                        .map_err(|e| decode_error("execution receipt", e))?;
                    receipt.validate_for(&case.job_id, &member.input.sha256, request.policy)?;
                    execution_receipts.push(receipt);
                }
            }
            let bytes = read_object(&member.result, &mut open)?;
            if let Some(field) = &member.field {
                let artifact = Artifact::decode(&bytes)?;
                drop(bytes);
                bind_metadata(&document, &member.study_id, &artifact.metadata)?;
                if artifact.field_bytes != field.bytes as u64
                    || artifact.metadata.field_sha256 != field.sha256
                {
                    return Err(
                        "External cohort original reference differs from its result manifest"
                            .into(),
                    );
                }
                VerifiedMember::from_artifact(&plan, &artifact, |_| open(field))
            } else {
                let result: ResultData =
                    serde_json::from_slice(&bytes).map_err(|e| decode_error("result", e))?;
                drop(bytes);
                bind_result(&document, &member.study_id, &result)?;
                VerifiedMember::from_result(&plan, &result)
            }
        };
        let adopted = load(&self.adopted)?;
        let companions = self
            .companions
            .iter()
            .map(&mut load)
            .collect::<Result<Vec<_>, _>>()?;
        let assessment = assess_verified(&plan, &adopted, &companions)?;
        Ok(Validated {
            plan,
            assessment,
            execution_receipts,
        })
    }
}

fn read_object<'a>(
    reference: &ArtifactRef,
    open: &mut impl FnMut(&ArtifactRef) -> Result<Box<dyn Read + 'a>, String>,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    open(reference)?
        .take(reference.bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Cannot read original motor cohort object")?;
    if bytes.len() != reference.bytes || hash(&bytes) != reference.sha256 {
        return Err("Original motor cohort object byte count or digest mismatch".into());
    }
    Ok(bytes)
}
