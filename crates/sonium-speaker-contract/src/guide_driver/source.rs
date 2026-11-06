//! Immutable shared guide evidence with a content address and checked bindings.

// Rust guideline compliant 2026-10-09

use crate::guide_report::GuideReportBundle;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::{ops::Deref, sync::Arc};

#[derive(Debug)]
struct Data {
    bundle: GuideReportBundle,
    sha256: String,
    bytes: usize,
}

/// Immutable acoustic source shared across projects, history and recovery.
///
/// Serialization retains the legacy inline bundle. Mutation requires constructing
/// a new source, which repeats bounded portable validation and computes its address.
/// Full cohort and physical reconstruction remain execution requirements.
#[derive(Debug, Clone)]
pub struct Source(Arc<Data>);

impl Source {
    /// Admit an immutable source without promoting its qualification status.
    ///
    /// # Errors
    /// Rejects invalid identities, display, byte limits or original basis bindings.
    pub fn new(bundle: GuideReportBundle) -> Result<Self, String> {
        validate(&bundle)?;
        let bytes = serde_json::to_vec(&bundle).map_err(|e| e.to_string())?;
        Ok(Self(Arc::new(Data {
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len(),
            bundle,
        })))
    }

    /// Content address of the complete serialized evidence, including original bytes.
    pub fn sha256(&self) -> &str {
        &self.0.sha256
    }

    /// Encoded evidence size used to bound shared asset collections.
    pub fn encoded_len(&self) -> usize {
        self.0.bytes
    }
}

impl Deref for Source {
    type Target = GuideReportBundle;
    fn deref(&self) -> &Self::Target {
        &self.0.bundle
    }
}
impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        self.sha256() == other.sha256()
    }
}
impl Serialize for Source {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.bundle.serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for Source {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(GuideReportBundle::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

fn validate(s: &GuideReportBundle) -> Result<(), String> {
    let valid_id = |s: &str| {
        !s.is_empty()
            && s != "."
            && s != ".."
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
    };
    let digest = |s: &str| format!("{:x}", Sha256::digest(s.as_bytes()));
    let total = s
        .related_results
        .iter()
        .try_fold(s.result_json.len(), |n, r| {
            n.checked_add(r.result_json.len())
        })
        .ok_or("Source byte count overflow")?;
    if !matches!(s.schema_version, 1 | 2)
        || s.display != crate::guide_report::GuideDisplay::default()
        || s.input_snapshot_json.len() > crate::report_bundle::MAX_REPORT_INPUT_BYTES
        || s.result_json.len() > 64 * 1024 * 1024
        || total > crate::report_bundle::MAX_REPORT_RESULT_BYTES
        || s.related_results.len() > crate::guide_report::MAX_RELATED_GUIDE_RESULTS
        || !valid_id(&s.job_id)
        || !valid_id(&s.study_id)
        || s.input_sha256 != digest(&s.input_snapshot_json)
        || s.result_sha256 != digest(&s.result_json)
        || s.related_results
            .iter()
            .any(|r| !valid_id(&r.job_id) || r.result_sha256 != digest(&r.result_json))
    {
        return Err("Invalid frozen guide source identity, display, hashes or byte budget".into());
    }
    let basis: crate::guide::GuideRun =
        serde_json::from_str(&s.result_json).map_err(|e| e.to_string())?;
    basis.validate()?;
    if basis.study_id != s.study_id
        || basis.input_snapshot_sha256 != s.input_sha256
        || basis.canonical_document_sha256 != s.canonical_document_sha256
    {
        return Err("Frozen guide basis and source identity disagree".into());
    }
    Ok(())
}
