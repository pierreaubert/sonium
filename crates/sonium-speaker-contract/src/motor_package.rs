//! Seekable packages retain exact motor input, manifest and full original bytes.
//!
//! Layout: MAGIC, a four-byte little-endian header length, compact JSON header,
//! then exact input, result manifest and original field bytes without separators.
//! Each section has an independent length/hash. No paths or acceptance labels are
//! stored. Readers validate all sections, source/scalar binding and exact EOF.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    motor_field_artifact::{Artifact, MAX_FIELD_BYTES, MAX_MANIFEST_BYTES},
    report_bundle::MAX_REPORT_INPUT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};

/// Versioned file signature, separate from legacy JSON archives.
pub const MAGIC: &[u8] = b"SONIUM-MOTOR-PACKAGE-V1\n";
/// Identities and three section references fit within four KiB.
pub const MAX_HEADER_BYTES: usize = 4096;

/// Exact package section reference; never a filesystem path.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    /// Exact positive section length.
    pub bytes: u64,
    /// Lowercase SHA-256 of exact section bytes.
    pub sha256: String,
}

/// Bounded untrusted package header, requiring full read validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// Header version, currently one.
    pub schema_version: u32,
    /// Original job identity, not an author signature.
    pub job_id: String,
    /// Selected enabled motor study in the original snapshot.
    pub study_id: String,
    /// Exact submitted project JSON.
    pub input: Section,
    /// Exact external-field result manifest JSON.
    pub result: Section,
    /// Complete original scientific field extraction.
    pub field: Section,
}

/// Fully checked package metadata; original field bytes remain in caller storage.
#[derive(Debug)]
pub struct Opened {
    /// Original header identities and section references.
    pub header: Header,
    /// Decoded bound source document.
    pub document: ProjectDocument,
    /// Exact input bytes decoded as UTF-8, including original whitespace.
    pub input_json: String,
    /// Exact result manifest bytes decoded as UTF-8.
    pub result_json: String,
    /// Bound external-field manifest without an inline field string.
    pub artifact: Artifact,
    /// Original field start relative to the package file start.
    pub field_offset: u64,
    /// Exact complete package length.
    pub total_bytes: u64,
}

fn reference(bytes: &[u8]) -> Section {
    Section {
        bytes: bytes.len() as u64,
        sha256: format!("{:x}", Sha256::digest(bytes)),
    }
}
fn valid_reference(section: &Section, limit: u64) -> bool {
    section.bytes > 0
        && section.bytes <= limit
        && section.sha256.len() == 64
        && section
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn validate_header(header: &Header) -> Result<(), String> {
    if header.schema_version != 1
        || header.job_id.is_empty()
        || header.job_id.len() > 256
        || header.job_id == "."
        || header.job_id == ".."
        || !header
            .job_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        || header.study_id.is_empty()
        || header.study_id.len() > 256
        || !valid_reference(&header.input, MAX_REPORT_INPUT_BYTES as u64)
        || !valid_reference(&header.result, MAX_MANIFEST_BYTES as u64)
        || !valid_reference(&header.field, MAX_FIELD_BYTES)
    {
        return Err("Unsupported motor package identity or section budget".into());
    }
    Ok(())
}
fn bind(input: &str, result: &str, study_id: &str) -> Result<(ProjectDocument, Artifact), String> {
    let document = ProjectDocument::decode(input).map_err(|e| e.to_string())?;
    let artifact = Artifact::decode(result.as_bytes())?;
    let selected = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("Enabled packaged motor study missing")?;
    let Some(StudyInputs::MotorField { study }) = &selected.inputs else {
        return Err("Packaged study is not a motor field study".into());
    };
    let motor = document
        .product
        .motors
        .iter()
        .find(|m| m.id == study.motor_id)
        .ok_or("Packaged motor source missing")?;
    if *motor != artifact.metadata.motor || *study != artifact.metadata.study {
        return Err(
            "Packaged motor result belongs to different physical or numerical inputs".into(),
        );
    }
    Ok((document, artifact))
}

/// Encode a bounded prefix; append the exact input, result and field sections.
///
/// This checks selected source/metadata binding. Publishers must append complete
/// original bytes with matching digest and length, then validate before commit.
/// No complete field is accumulated here.
///
/// # Errors
/// Rejects malformed sources/manifests, unsupported sizes and invalid identities.
pub fn prefix(job_id: &str, study_id: &str, input: &str, result: &str) -> Result<Vec<u8>, String> {
    if input.len() > MAX_REPORT_INPUT_BYTES || result.len() > MAX_MANIFEST_BYTES {
        return Err("Motor package metadata exceeds section budgets".into());
    }
    let (_, artifact) = bind(input, result, study_id)?;
    let header = Header {
        schema_version: 1,
        job_id: job_id.into(),
        study_id: study_id.into(),
        input: reference(input.as_bytes()),
        result: reference(result.as_bytes()),
        field: Section {
            bytes: artifact.field_bytes,
            sha256: artifact.metadata.field_sha256,
        },
    };
    validate_header(&header)?;
    let encoded = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    if encoded.len() > MAX_HEADER_BYTES {
        return Err("Motor package header exceeds budget".into());
    }
    let mut prefix = MAGIC.to_vec();
    prefix.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
    prefix.extend(encoded);
    Ok(prefix)
}

fn section(reader: &mut impl Read, reference: &Section) -> Result<String, String> {
    let mut bytes = vec![0; reference.bytes as usize];
    reader
        .read_exact(&mut bytes)
        .map_err(|_| "Truncated motor package metadata")?;
    if format!("{:x}", Sha256::digest(&bytes)) != reference.sha256 {
        return Err("Motor package metadata digest changed".into());
    }
    String::from_utf8(bytes).map_err(|_| "Motor package metadata is not UTF-8".into())
}

/// Read and validate a complete seekable package without a field JSON buffer.
///
/// Input/result allocation is bounded independently; full field validation uses
/// the shared streaming source/scalar checker. Hashes establish integrity and
/// binding, never independent numerical, material or hardware qualification.
///
/// # Errors
/// Rejects bad signatures/headers, oversized or changed sections, mixed sources,
/// original-field failures, truncated data, trailing bytes and I/O failures.
pub fn open(reader: &mut (impl Read + Seek)) -> Result<Opened, String> {
    reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut magic = vec![0; MAGIC.len()];
    reader
        .read_exact(&mut magic)
        .map_err(|_| "Truncated motor package signature")?;
    if magic != MAGIC {
        return Err("Unsupported motor package signature".into());
    }
    let mut length = [0; 4];
    reader
        .read_exact(&mut length)
        .map_err(|_| "Truncated package header length")?;
    let length = u32::from_le_bytes(length) as usize;
    if length == 0 || length > MAX_HEADER_BYTES {
        return Err("Motor package header exceeds budget".into());
    }
    let mut bytes = vec![0; length];
    reader
        .read_exact(&mut bytes)
        .map_err(|_| "Truncated motor package header")?;
    let header: Header =
        serde_json::from_slice(&bytes).map_err(|_| "Malformed motor package header")?;
    validate_header(&header)?;
    let input_offset = (MAGIC.len() + 4 + length) as u64;
    let field_offset = input_offset + header.input.bytes + header.result.bytes;
    let total_bytes = field_offset + header.field.bytes;
    if reader.seek(SeekFrom::End(0)).map_err(|e| e.to_string())? != total_bytes {
        return Err("Motor package length differs from its complete section lengths".into());
    }
    reader
        .seek(SeekFrom::Start(input_offset))
        .map_err(|e| e.to_string())?;
    let input_json = section(reader, &header.input)?;
    let result_json = section(reader, &header.result)?;
    let (document, artifact) = bind(&input_json, &result_json, &header.study_id)?;
    if artifact.field_bytes != header.field.bytes
        || artifact.metadata.field_sha256 != header.field.sha256
    {
        return Err("Motor package field reference differs from its result manifest".into());
    }
    artifact.validate_with(|_| Ok(reader.take(header.field.bytes)))?;
    Ok(Opened {
        header,
        document,
        input_json,
        result_json,
        artifact,
        field_offset,
        total_bytes,
    })
}
