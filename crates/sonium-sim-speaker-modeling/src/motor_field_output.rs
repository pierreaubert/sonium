//! Select actual encoded motor output without buffering oversized originals.

// Rust guideline compliant 2026-10-09

use crate::job_service::{JobRecord, JobStore, JobStoreError, ReadyArtifact};
use sonium_speaker_contract::{
    motor_field::ResultData,
    motor_field_artifact::{Artifact, IO_CHUNK_BYTES},
    report_bundle::MAX_REPORT_RESULT_BYTES,
};
use std::io::{Read, Write};

/// Prepared output owns its sealed original until cancellation or publication.
#[derive(Debug)]
pub struct PreparedOutput<'owner> {
    original: ReadyArtifact<'owner>,
    result: serde_json::Value,
    external: bool,
    inline_bytes: Option<u64>,
}
impl PreparedOutput<'_> {
    /// Report storage choice without importing scientific acceptance.
    pub fn is_external(&self) -> bool {
        self.external
    }

    /// Return measured legacy pretty-JSON size, absent for forced external mode.
    pub fn inline_bytes(&self) -> Option<u64> {
        self.inline_bytes
    }

    /// Publish with immutable execution identity and cancellation ordering.
    ///
    /// # Errors
    /// Rejects foreign/terminal jobs, changed input identity or publication errors.
    pub fn finish(self, store: &JobStore, id: &str) -> Result<JobRecord, JobStoreError> {
        if self.external {
            store.finish_artifact(id, self.original, &self.result)
        } else {
            store.finish_inline_artifact(id, self.original, &self.result)
        }
    }
}

/// Select storage from exact legacy pretty-JSON size after full original checks.
///
/// Call after binding execution to its immutable submitted document/study, as
/// [`super::execute_staged`] does. Complete originals remain sealed and external
/// during measurement. Small results reconstruct the compatible inline envelope;
/// oversized results retain compact metadata and the complete external original.
/// No result/recovery cap, scientific field or qualification criterion changes.
///
/// # Errors
/// Rejects changed metadata/original identity, scientific replay, malformed UTF-8,
/// read/encoding failures or an inconsistent final inline size.
pub fn prepare_output<'owner>(
    mut original: ReadyArtifact<'owner>,
    artifact: Artifact,
    force_external: bool,
) -> Result<PreparedOutput<'owner>, String> {
    if original.identity().sha256 != artifact.metadata.field_sha256
        || original.identity().bytes != artifact.field_bytes
    {
        return Err("Motor output does not match its sealed original identity".into());
    }
    artifact.validate_with(|_| original.reader().map_err(|e| e.to_string()))?;
    let inline_bytes = if force_external {
        None
    } else {
        let mut empty = serde_json::to_value(&artifact.metadata).map_err(|e| e.to_string())?;
        empty
            .as_object_mut()
            .ok_or("Motor metadata is not an object")?
            .insert("field_json".into(), "".into());
        let mut counter = Counter::default();
        serde_json::to_writer_pretty(&mut counter, &empty).map_err(|e| e.to_string())?;
        drop(empty);
        let content = escaped_bytes(
            original.reader().map_err(|e| e.to_string())?,
            artifact.field_bytes,
        )?;
        Some(
            counter
                .bytes
                .checked_add(content)
                .ok_or("Motor encoded size overflow")?,
        )
    };
    let external =
        force_external || inline_bytes.is_some_and(|n| n > MAX_REPORT_RESULT_BYTES as u64);
    let result = if external {
        serde_json::to_value(artifact).map_err(|e| e.to_string())?
    } else {
        let mut field = String::new();
        original
            .reader()
            .map_err(|e| e.to_string())?
            .take(artifact.field_bytes + 1)
            .read_to_string(&mut field)
            .map_err(|e| e.to_string())?;
        let result =
            ResultData::from_original(artifact.metadata, field).map_err(|e| e.to_string())?;
        let value = serde_json::to_value(result).map_err(|e| e.to_string())?;
        let mut counter = Counter::default();
        serde_json::to_writer_pretty(&mut counter, &value).map_err(|e| e.to_string())?;
        if Some(counter.bytes) != inline_bytes || counter.bytes > MAX_REPORT_RESULT_BYTES as u64 {
            return Err("Measured motor inline encoding differs from publication encoding".into());
        }
        value
    };
    Ok(PreparedOutput {
        original,
        result,
        external,
        inline_bytes,
    })
}

#[derive(Default)]
struct Counter {
    bytes: u64,
}
impl Write for Counter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.bytes = self
            .bytes
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("Encoded size overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn escaped_bytes(reader: impl Read, bytes: u64) -> Result<u64, String> {
    let mut reader = reader.take(bytes.checked_add(1).ok_or("Original byte count overflow")?);
    let mut buffer = [0; IO_CHUNK_BYTES];
    let (mut carry, mut consumed, mut escaped) = (0, 0u64, 0u64);
    loop {
        let count = reader
            .read(&mut buffer[carry..])
            .map_err(|e| e.to_string())?;
        if count == 0 {
            if carry != 0 {
                return Err("Incomplete UTF-8 in original field".into());
            }
            break;
        }
        consumed += count as u64;
        let used = carry + count;
        let valid = match std::str::from_utf8(&buffer[..used]) {
            Ok(_) => used,
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err("Invalid UTF-8 in original field".into()),
        };
        if valid > 0 {
            let text = std::str::from_utf8(&buffer[..valid]).map_err(|e| e.to_string())?;
            let mut counter = Counter::default();
            serde_json::to_writer(&mut counter, text).map_err(|e| e.to_string())?;
            // JSON strings are compositional across complete UTF-8 fragments;
            // remove each fragment's two quotes, retaining every escaped byte.
            escaped = escaped
                .checked_add(counter.bytes - 2)
                .ok_or("Escaped byte count overflow")?;
        }
        buffer.copy_within(valid..used, 0);
        carry = used - valid;
    }
    if consumed != bytes {
        return Err("Original byte count changed during encoding measurement".into());
    }
    Ok(escaped)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn escaped_measurement_matches_serde_across_unicode_control_and_short_read_boundaries() {
        struct Short<'a>(&'a [u8]);
        impl Read for Short<'_> {
            fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
                let count = bytes.len().min(1);
                self.0.read(&mut bytes[..count])
            }
        }
        let text = "θé🦀\n\r\t\0\u{8}\u{c}\u{1f}\"\\/ASCII".repeat(4000);
        let expected = serde_json::to_vec(&text).unwrap().len() as u64 - 2;
        assert_eq!(
            escaped_bytes(text.as_bytes(), text.len() as u64).unwrap(),
            expected
        );
        assert_eq!(
            escaped_bytes(Short(text.as_bytes()), text.len() as u64).unwrap(),
            expected
        );
        assert!(escaped_bytes(&[0xff][..], 1).is_err());
        assert!(escaped_bytes(&[0xf0, 0x9f][..], 2).is_err());
        assert!(escaped_bytes(text.as_bytes(), text.len() as u64 - 1).is_err());
    }
}
