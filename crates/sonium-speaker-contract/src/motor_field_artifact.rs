//! Bounded external original-field transport, independent of legacy result limits.
//!
//! Metadata and full scientific bytes are separate. Object references are exact
//! hashes, never paths or URLs. This module performs no filesystem/worker access
//! and does not infer numerical, material or hardware qualification.

// Rust guideline compliant 2026-10-09

use crate::motor_field::Metadata;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

/// Discriminator for field-independent motor results with external originals.
pub const FORMAT: &str = "sonium-motor-field-artifact-v1";
/// Separate original-field budget; legacy128MiB result payload limits are unchanged.
///
/// Two GiB accommodates retained fine/domain cases while bounding declared I/O.
/// Hosts still need explicit solve/display admission and memory qualification.
pub const MAX_FIELD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Fixed display cache and bounded source metadata fit in four MiB.
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
/// Bound I/O buffering independently of full scientific-field size.
pub const IO_CHUNK_BYTES: usize = 64 * 1024;

/// Small untrusted result manifest referring to the complete original field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    /// Stable external-field format discriminator.
    pub format: String,
    /// Envelope version, currently1.
    pub schema_version: u32,
    /// Original result metadata; acceptance must be established by validation.
    pub metadata: Metadata,
    /// Exact field-object length; its identifier is metadata.field_sha256.
    pub field_bytes: u64,
}

impl Artifact {
    /// Construct a reference without importing an acceptance label.
    ///
    /// # Errors
    /// Rejects malformed metadata, unsupported sizes or an oversized manifest.
    pub fn new(metadata: Metadata, field_bytes: u64) -> Result<Self, String> {
        let value = Self {
            format: FORMAT.into(),
            schema_version: 1,
            metadata,
            field_bytes,
        };
        value.validate_header()?;
        if serde_json::to_vec(&value).map_err(|e| e.to_string())?.len() > MAX_MANIFEST_BYTES {
            return Err("Motor artifact manifest exceeds its metadata budget".into());
        }
        Ok(value)
    }

    /// Decode bounded metadata before invoking any field-object provider.
    ///
    /// # Errors
    /// Rejects oversized/malformed manifests, unknown fields and invalid references.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err("Motor artifact manifest exceeds its metadata budget".into());
        }
        let value: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        value.validate_header()?;
        Ok(value)
    }

    /// Validate metadata and a finite positive external-field byte budget.
    ///
    /// # Errors
    /// Rejects unsupported versions/sizes and source/mesh/cache metadata failures.
    pub fn validate_header(&self) -> Result<(), String> {
        if self.format != FORMAT
            || self.schema_version != 1
            || self.field_bytes == 0
            || self.field_bytes > MAX_FIELD_BYTES
        {
            return Err("Unsupported motor field artifact format or byte count".into());
        }
        self.metadata.validate_header().map_err(|e| e.to_string())
    }

    /// Verify complete original bytes and recompute source/scalar bindings.
    ///
    /// The provider receives only a validated lowercase SHA-256 object identifier.
    /// It may supply a local file or bounded transport stream. No path resolution,
    /// job service, solve or acceptance-label import occurs here.
    ///
    /// # Errors
    /// Rejects invalid metadata before opening a provider, then refuses missing,
    /// malformed, truncated, changed or source-inconsistent original fields.
    pub fn validate_with<R: Read>(
        &self,
        provider: impl FnOnce(&str) -> Result<R, String>,
    ) -> Result<(), String> {
        self.validate_header()?;
        self.metadata
            .validate_original(provider(&self.metadata.field_sha256)?, self.field_bytes)
            .map_err(|e| e.to_string())
    }
}

/// Bounded hashing output for complete original scientific fields.
#[derive(Debug)]
pub struct FieldWriter<W> {
    inner: W,
    digest: Sha256,
    bytes: u64,
}
impl<W: Write> FieldWriter<W> {
    /// Wrap caller-owned storage without allocating a complete field buffer.
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            digest: Sha256::new(),
            bytes: 0,
        }
    }

    /// Flush output and return its exact digest, length and caller storage.
    ///
    /// # Errors
    /// Returns a storage flush failure; callers must not publish partial output.
    pub fn finish(mut self) -> Result<(W, String, u64), std::io::Error> {
        self.inner.flush()?;
        Ok((
            self.inner,
            format!("{:x}", self.digest.finalize()),
            self.bytes,
        ))
    }
}
impl<W: Write> Write for FieldWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() as u64 > MAX_FIELD_BYTES.saturating_sub(self.bytes) {
            return Err(std::io::Error::other(
                "Original motor field exceeds its artifact budget",
            ));
        }
        let count = self.inner.write(bytes)?;
        self.digest.update(&bytes[..count]);
        self.bytes += count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

pub(crate) struct DigestReader<R> {
    reader: R,
    pub(crate) digest: Sha256,
    pub(crate) bytes: u64,
}
impl<R> DigestReader<R> {
    pub(crate) fn new(reader: R) -> Self {
        Self {
            reader,
            digest: Sha256::new(),
            bytes: 0,
        }
    }
}
impl<R: Read> Read for DigestReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let count = self.reader.read(bytes)?;
        self.digest.update(&bytes[..count]);
        self.bytes += count as u64;
        Ok(count)
    }
}
