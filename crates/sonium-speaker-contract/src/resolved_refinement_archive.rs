//! Portable original refinement events with recomputed, source-bound criteria.

// Rust guideline compliant 2026-10-09

use crate::resolved_convergence::{self, Assessment, Case, Controls, Point, Specification};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Bounded original diagnostic event stream, without discarding observations.
pub const MAX_EVENTS_BYTES: usize = 16 * 1024 * 1024;
/// A receipt contains scalar process metadata, never solver fields.
pub const MAX_RECEIPT_BYTES: usize = 64 * 1024;
/// JSON escaping budget remains below the common 64 MiB snapshot limit.
pub const MAX_ARCHIVE_BYTES: usize = 3 * MAX_EVENTS_BYTES + MAX_RECEIPT_BYTES;
/// Stable read-only diagnostic discriminator.
pub const FORMAT: &str = "sonium-resolved-refinement-v1";

fn digest(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

/// Exact original events and receipt; not a scientific project or execution request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    format: String,
    schema_version: u32,
    original_events_jsonl: String,
    events_sha256: String,
    original_receipt_json: String,
    receipt_sha256: String,
}

/// Validated original observations and freshly recomputed comparisons.
#[derive(Debug)]
pub struct Report {
    pub source_sha256: String,
    pub producer_sha256: String,
    pub source_snapshot: serde_json::Value,
    pub specification: Specification,
    pub cases: Vec<Case>,
    pub assessments: Vec<(String, Assessment)>,
    pub max_address_space_bytes: u64,
    pub peak_child_rss_kib: Option<u64>,
}

impl Archive {
    /// Bind complete original events to a successful unchanged-producer receipt.
    ///
    /// # Errors
    /// Rejects oversized, partial, failed, mixed or internally inconsistent runs.
    pub fn from_run(events: String, receipt: String) -> Result<Self, String> {
        let archive = Self {
            format: FORMAT.into(),
            schema_version: 1,
            events_sha256: digest(&events),
            receipt_sha256: digest(&receipt),
            original_events_jsonl: events,
            original_receipt_json: receipt,
        };
        archive.report()?;
        Ok(archive)
    }

    /// Decode a bounded archive, retaining exact original strings.
    ///
    /// # Errors
    /// Rejects malformed data, unsupported versions and changed original bindings.
    pub fn decode(source: &str) -> Result<Self, String> {
        if source.len() > MAX_ARCHIVE_BYTES {
            return Err("Refinement archive exceeds its byte bound".into());
        }
        let archive: Self = serde_json::from_str(source).map_err(|e| e.to_string())?;
        archive.report()?;
        Ok(archive)
    }

    /// Original event bytes, including every native point and declared assessment.
    pub fn events(&self) -> &str {
        &self.original_events_jsonl
    }
    /// Original process/resource receipt bytes.
    pub fn receipt(&self) -> &str {
        &self.original_receipt_json
    }
    /// Original event digest; this is not a producer-authentication signature.
    pub fn events_sha256(&self) -> &str {
        &self.events_sha256
    }

    /// Validate a complete event stream and recompute every declared ladder.
    ///
    /// No source paths are opened and no worker can start through this API.
    /// Reported producer identity and receipt consistency do not establish
    /// authenticity, a numerical error bound or measured hardware agreement.
    ///
    /// # Errors
    /// Rejects failed receipts, changed hashes, missing/extra/reordered cases or
    /// points, mixed producers/sources, changed controls and false assessments.
    pub fn report(&self) -> Result<Report, String> {
        if self.format != FORMAT
            || self.schema_version != 1
            || self.original_events_jsonl.len() > MAX_EVENTS_BYTES
            || self.original_receipt_json.len() > MAX_RECEIPT_BYTES
            || self.events_sha256 != digest(&self.original_events_jsonl)
            || self.receipt_sha256 != digest(&self.original_receipt_json)
        {
            return Err("Invalid or changed original refinement archive".into());
        }
        let receipt: serde_json::Value =
            serde_json::from_str(&self.original_receipt_json).map_err(|e| e.to_string())?;
        if receipt["returncode"].as_i64() != Some(0)
            || receipt["source_and_binary_unchanged"] != true
        {
            return Err("Refinement run did not finish with an unchanged producer".into());
        }
        let budget = receipt["max_address_space_bytes"]
            .as_u64()
            .filter(|v| *v > 0)
            .ok_or("Missing recorded resource policy")?;
        let mut lines = self.original_events_jsonl.lines();
        let header: serde_json::Value =
            serde_json::from_str(lines.next().ok_or("Refinement source header missing")?)
                .map_err(|e| e.to_string())?;
        if header["type"] != "source"
            || header["source"]["native_template"] != "ResolvedAcousticConfig::default"
        {
            return Err("Unsupported or absent resolved refinement source".into());
        }
        let snapshot = header["source"].clone();
        let source_sha256 = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&snapshot).map_err(|e| e.to_string())?)
        );
        let producer = header["producer_sha256"]
            .as_str()
            .ok_or("Inline refinement producer identity missing")?;
        if header["sha256"] != source_sha256 || receipt["binary_sha256"] != producer {
            return Err("Refinement source/producer binding differs".into());
        }
        let source = snapshot["specification_source_json"]
            .as_str()
            .ok_or("Original refinement intent missing")?;
        if source.len() > 1024 * 1024 || receipt["specification_sha256"] != digest(source) {
            return Err("Original refinement specification changed".into());
        }
        let specification: Specification =
            serde_json::from_str(source).map_err(|e| e.to_string())?;
        specification.validate()?;
        let mut active: Option<(Controls, Vec<Point>)> = None;
        let mut cases = Vec::new();
        let mut assessments = Vec::new();
        for line in lines {
            let event: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| format!("Incomplete/invalid refinement event: {e}"))?;
            match event["type"].as_str() {
                Some("case-start") => {
                    if active.is_some() || !assessments.is_empty() {
                        return Err("Overlapping or reordered refinement cases".into());
                    }
                    let controls: Controls = serde_json::from_value(event["controls"].clone())
                        .map_err(|e| e.to_string())?;
                    let expected = specification
                        .cases
                        .get(cases.len())
                        .ok_or("Unexpected extra refinement case")?;
                    if serde_json::to_value(&controls).map_err(|e| e.to_string())?
                        != serde_json::to_value(expected).map_err(|e| e.to_string())?
                    {
                        return Err("Refinement controls differ from original intent".into());
                    }
                    active = Some((controls, Vec::new()));
                }
                Some("point") => {
                    let (controls, points) = active
                        .as_mut()
                        .ok_or("Refinement point outside an active case")?;
                    if event["case_id"] != controls.id
                        || points.len() >= specification.frequencies_hz.len()
                    {
                        return Err("Unexpected refinement point identity/count".into());
                    }
                    let point: Point = serde_json::from_value(event["point"].clone())
                        .map_err(|e| e.to_string())?;
                    if point.frequency_hz != specification.frequencies_hz[points.len()] {
                        return Err("Refinement point grid differs".into());
                    }
                    points.push(point);
                }
                Some("case-completed") => {
                    let (controls, points) = active
                        .take()
                        .ok_or("Refinement completion without a case")?;
                    let case: Case =
                        serde_json::from_value(event["case"].clone()).map_err(|e| e.to_string())?;
                    case.validate()?;
                    if points.len() != specification.frequencies_hz.len()
                        || case.source_sha256 != source_sha256
                        || case.producer_sha256 != producer
                        || case.drive_velocity_rms_m_per_s
                            != specification.drive_velocity_rms_m_per_s
                        || serde_json::to_value(&case.controls).map_err(|e| e.to_string())?
                            != serde_json::to_value(&controls).map_err(|e| e.to_string())?
                        || serde_json::to_value(&case.points).map_err(|e| e.to_string())?
                            != serde_json::to_value(points).map_err(|e| e.to_string())?
                    {
                        return Err(
                            "Refinement completion differs from original point stream/source"
                                .into(),
                        );
                    }
                    cases.push(case);
                }
                Some("assessment") => {
                    if active.is_some() || cases.len() != specification.cases.len() {
                        return Err("Assessment before all original cases completed".into());
                    }
                    let ladder = specification
                        .ladders
                        .get(assessments.len())
                        .ok_or("Unexpected extra refinement assessment")?;
                    if event["ladder_id"] != ladder.id {
                        return Err("Refinement ladder order differs".into());
                    }
                    let selected = ladder
                        .case_ids
                        .iter()
                        .map(|id| {
                            cases
                                .iter()
                                .find(|case| case.controls.id == *id)
                                .cloned()
                                .ok_or("Original ladder case missing")
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let assessment = resolved_convergence::assess(
                        ladder.axis,
                        &selected,
                        specification.criteria.clone(),
                    )?;
                    if event["assessment"]
                        != serde_json::to_value(&assessment).map_err(|e| e.to_string())?
                    {
                        return Err(
                            "Saved refinement assessment differs from recomputed criteria".into(),
                        );
                    }
                    assessments.push((ladder.id.clone(), assessment));
                }
                _ => return Err("Failed or unsupported original refinement event".into()),
            }
        }
        if active.is_some()
            || cases.len() != specification.cases.len()
            || assessments.len() != specification.ladders.len()
        {
            return Err("Original refinement run is incomplete".into());
        }
        Ok(Report {
            source_sha256,
            producer_sha256: producer.into(),
            source_snapshot: snapshot,
            specification,
            cases,
            assessments,
            max_address_space_bytes: budget,
            peak_child_rss_kib: receipt["peak_child_rss_kib"].as_u64(),
        })
    }
}
