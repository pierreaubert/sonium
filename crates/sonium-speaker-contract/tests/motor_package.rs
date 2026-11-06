//! Exact package sections, bounded headers, corruption and mixed-source rejection.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::motor_package::{self as package, Header, MAGIC, MAX_HEADER_BYTES};
use std::{
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
};

fn fixture() -> (String, String, Vec<u8>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-job-artifact-v1/jobs/external-motor");
    let input = std::fs::read_to_string(root.join("input.snapshot")).unwrap();
    let result = std::fs::read_to_string(root.join("result.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&result).unwrap();
    let field = std::fs::read(
        root.join("objects")
            .join(value["metadata"]["field_sha256"].as_str().unwrap()),
    )
    .unwrap();
    (input, result, field)
}
fn bytes() -> Vec<u8> {
    let (input, result, field) = fixture();
    let mut bytes = package::prefix("external-motor", "motor-bh", &input, &result).unwrap();
    bytes.extend(input.as_bytes());
    bytes.extend(result.as_bytes());
    bytes.extend(field);
    bytes
}
fn change_header(bytes: &[u8], change: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let start = MAGIC.len() + 4;
    let len = u32::from_le_bytes(bytes[MAGIC.len()..start].try_into().unwrap()) as usize;
    let mut value = serde_json::from_slice(&bytes[start..start + len]).unwrap();
    change(&mut value);
    let encoded = serde_json::to_vec(&value).unwrap();
    let mut changed = MAGIC.to_vec();
    changed.extend((encoded.len() as u32).to_le_bytes());
    changed.extend(encoded);
    changed.extend(&bytes[start + len..]);
    changed
}

#[test]
fn package_preserves_exact_input_manifest_and_original_without_inline_field() {
    let bytes = bytes();
    let opened = package::open(&mut Cursor::new(&bytes)).unwrap();
    let (input, result, field) = fixture();
    assert_eq!(opened.input_json, input);
    assert_eq!(opened.result_json, result);
    assert_eq!(opened.total_bytes, bytes.len() as u64);
    assert_eq!(&bytes[opened.field_offset as usize..], field);
    assert_eq!(
        opened.header.field.sha256,
        opened.artifact.metadata.field_sha256
    );
    let encoded = serde_json::to_vec(&opened.header).unwrap();
    assert!(encoded.len() < MAX_HEADER_BYTES);
    assert!(serde_json::from_slice::<Header>(&encoded).is_ok());
}

#[test]
fn truncated_trailing_and_each_changed_section_refuse_package() {
    let bytes = bytes();
    let opened = package::open(&mut Cursor::new(&bytes)).unwrap();
    for length in [0, MAGIC.len(), MAGIC.len() + 3, bytes.len() - 1] {
        assert!(package::open(&mut Cursor::new(&bytes[..length])).is_err());
    }
    let mut trailing = bytes.clone();
    trailing.push(b' ');
    assert!(package::open(&mut Cursor::new(trailing)).is_err());
    for offset in [
        opened.field_offset - opened.header.input.bytes - opened.header.result.bytes,
        opened.field_offset - opened.header.result.bytes,
        opened.field_offset,
    ] {
        let mut bad = bytes.clone();
        bad[offset as usize] = b' ';
        assert!(package::open(&mut Cursor::new(bad)).is_err());
    }
}

#[test]
fn bad_header_versions_sizes_hashes_and_injected_acceptance_are_refused() {
    let bytes = bytes();
    for case in 0..8 {
        let changed = change_header(&bytes, |v| match case {
            0 => v["input"]["bytes"] = (65u64 * 1024 * 1024).into(),
            1 => v["result"]["bytes"] = (5u64 * 1024 * 1024).into(),
            2 => v["field"]["bytes"] = (3u64 * 1024 * 1024 * 1024).into(),
            3 => v["field"]["sha256"] = "../outside".into(),
            4 => v["schema_version"] = 2.into(),
            5 => v["job_id"] = "../job".into(),
            6 => v["assessment"] = "passed".into(),
            _ => v["input"]["bytes"] = 0.into(),
        });
        assert!(package::open(&mut Cursor::new(changed)).is_err());
    }
    for len in [0u32, MAX_HEADER_BYTES as u32 + 1, u32::MAX] {
        let mut bad = MAGIC.to_vec();
        bad.extend(len.to_le_bytes());
        assert!(package::open(&mut Cursor::new(bad)).is_err());
    }
    let mut bad = bytes;
    bad[0] = b'X';
    assert!(package::open(&mut Cursor::new(bad)).is_err());
}

#[test]
fn changed_study_and_plausible_scalar_metadata_cannot_relabel_originals() {
    let (input, result, field) = fixture();
    assert!(package::prefix("id", "motor-linear", &input, &result).is_err());
    let mut value: serde_json::Value = serde_json::from_str(&result).unwrap();
    value["metadata"]["parameters"]["lorentz_force_factor_tm"][0] = (-100.0).into();
    let result = serde_json::to_string(&value).unwrap();
    let mut encoded = package::prefix("id", "motor-bh", &input, &result).unwrap();
    encoded.extend(input.as_bytes());
    encoded.extend(result.as_bytes());
    encoded.extend(field);
    assert!(package::open(&mut Cursor::new(encoded)).is_err());
}

struct Fragments(Cursor<Vec<u8>>);
impl Read for Fragments {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let len = bytes.len().min(29);
        self.0.read(&mut bytes[..len])
    }
}
impl Seek for Fragments {
    fn seek(&mut self, seek: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(seek)
    }
}
#[test]
fn short_reads_and_nonzero_initial_position_preserve_exact_sections() {
    let mut reader = Fragments(Cursor::new(bytes()));
    reader.0.set_position(17);
    let opened = package::open(&mut reader).unwrap();
    assert_eq!(opened.header.job_id, "external-motor");
    assert_eq!(opened.artifact.field_bytes, fixture().2.len() as u64);
}
