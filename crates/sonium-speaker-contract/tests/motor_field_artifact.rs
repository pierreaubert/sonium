//! External originals preserve source/scalar binding without an inline JSON field.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    motor_field::ResultData,
    motor_field_artifact::{
        Artifact, FieldWriter, IO_CHUNK_BYTES, MAX_FIELD_BYTES, MAX_MANIFEST_BYTES,
    },
};
use std::{
    cell::Cell,
    io::{Read, Write},
    path::Path,
};

fn original() -> ResultData {
    serde_json::from_slice(&std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-bh/result.json")).unwrap()).unwrap()
}
fn manifest(result: &ResultData) -> Artifact {
    Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap()
}

#[test]
fn external_manifest_preserves_every_metadata_field_and_original_binding() {
    let result = original();
    let artifact = manifest(&result);
    let bytes = serde_json::to_vec(&artifact).unwrap();
    assert!(bytes.len() < MAX_MANIFEST_BYTES);
    assert!(
        !serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["metadata"]
            .as_object()
            .unwrap()
            .contains_key("field_json")
    );
    let decoded = Artifact::decode(&bytes).unwrap();
    decoded
        .validate_with(|id| {
            assert_eq!(id, result.field_sha256);
            Ok(result.field_json.as_bytes())
        })
        .unwrap();
    let joined = ResultData::from_original(decoded.metadata, result.field_json.clone()).unwrap();
    assert_eq!(joined, result);
    assert_eq!(
        serde_json::to_vec(&joined).unwrap(),
        serde_json::to_vec(&result).unwrap()
    );
}

struct Fragmented<R> {
    inner: R,
    consumed: usize,
}
impl<R: Read> Read for Fragmented<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        assert!(bytes.len() <= IO_CHUNK_BYTES);
        // Force real short reads rather than relying on slice-reader behavior.
        let len = bytes.len().min(31);
        let count = self.inner.read(&mut bytes[..len])?;
        self.consumed += count;
        Ok(count)
    }
}
#[test]
fn original_streams_are_short_read_safe_and_length_limited_even_when_infinite() {
    let result = original();
    let artifact = manifest(&result);
    let mut reader = Fragmented {
        inner: result.field_json.as_bytes(),
        consumed: 0,
    };
    artifact.validate_with(|_| Ok(&mut reader)).unwrap();
    assert_eq!(reader.consumed, result.field_json.len());
    let mut infinite = Fragmented {
        inner: result.field_json.as_bytes().chain(std::io::repeat(b' ')),
        consumed: 0,
    };
    assert!(artifact.validate_with(|_| Ok(&mut infinite)).is_err());
    assert_eq!(infinite.consumed, result.field_json.len() + 1);
    assert!(
        artifact
            .validate_with(|_| Ok(&result.field_json.as_bytes()[..result.field_json.len() - 1]))
            .is_err()
    );
}

#[test]
fn unsafe_references_and_bad_header_diagnostics_fail_before_provider_opening() {
    let result = original();
    let artifact = manifest(&result);
    for change in 0..7 {
        let mut bad = artifact.clone();
        match change {
            0 => bad.field_bytes = MAX_FIELD_BYTES + 1,
            1 => bad.field_bytes = 0,
            2 => bad.metadata.field_sha256 = "../outside".into(),
            3 => bad.schema_version = 2,
            4 => bad.metadata.source_sha256 = "0".repeat(64),
            5 => bad.metadata.algebraic_checks.true_relative_residuals[0] = 1e-3,
            _ => bad.metadata.parameters.lorentz_force_factor_tm[0] = f64::NAN,
        }
        let called = Cell::new(false);
        assert!(
            bad.validate_with(|_| {
                called.set(true);
                Ok(result.field_json.as_bytes())
            })
            .is_err()
        );
        assert!(!called.get());
    }
    let mut injected = serde_json::to_value(artifact).unwrap();
    injected["assessment"] = serde_json::json!({"status":"met"});
    assert!(Artifact::decode(&serde_json::to_vec(&injected).unwrap()).is_err());
    assert!(Artifact::decode(&vec![b' '; MAX_MANIFEST_BYTES + 1]).is_err());
}

#[test]
fn original_digest_and_each_reported_scalar_remain_bound_in_streamed_form() {
    let result = original();
    let artifact = manifest(&result);
    let mut changed = result.field_json.as_bytes().to_vec();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    assert!(artifact.validate_with(|_| Ok(changed.as_slice())).is_err());
    for i in 0..6 {
        let mut bad = artifact.clone();
        if i < 2 {
            bad.metadata.parameters.lorentz_force_factor_tm[i] += 0.01;
        } else {
            bad.metadata.parameters.differential_inductance_h[(i - 2) / 2][(i - 2) % 2] += 0.01;
        }
        assert!(
            bad.validate_with(|_| Ok(result.field_json.as_bytes()))
                .is_err()
        );
    }
    // Whitespace is retained exactly and must have its own length/digest.
    let mut extended = result.field_json.clone();
    extended.push_str("\n \t");
    let mut spaced = artifact;
    spaced.field_bytes = extended.len() as u64;
    spaced.metadata.field_sha256 = format!("{:x}", Sha256::digest(extended.as_bytes()));
    if let Some(cache) = &mut spaced.metadata.field_view {
        cache.original_field_sha256 = spaced.metadata.field_sha256.clone();
    }
    spaced.validate_with(|_| Ok(extended.as_bytes())).unwrap();
}

#[derive(Debug, Default)]
struct ShortWriter(Vec<u8>);
impl Write for ShortWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = bytes.len().min(7);
        self.0.extend_from_slice(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
#[test]
fn streamed_output_hashes_only_actual_short_writes_and_propagates_storage_failures() {
    let bytes = b"complete scientific bytes including whitespace\n";
    let mut output = FieldWriter::new(ShortWriter::default());
    output.write_all(bytes).unwrap();
    let (storage, digest, count) = output.finish().unwrap();
    assert_eq!(storage.0, bytes);
    assert_eq!(count, bytes.len() as u64);
    assert_eq!(digest, format!("{:x}", Sha256::digest(bytes)));
    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("storage unavailable"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("flush failed"))
        }
    }
    let mut failed = FieldWriter::new(Broken);
    assert!(failed.write_all(bytes).is_err());
    assert!(failed.finish().is_err());
}

#[test]
fn retained_large_original_transfer_uses_bounded_buffers_and_keeps_all_bytes() {
    // Optional retained scientific case, not padded/synthetic data. Normal CI
    // exercises stream semantics above without duplicating a179MB disk object.
    let Some(destination) = std::env::var_os("SONIUM_LARGE_MOTOR_TRANSFER_CAPTURE") else {
        return;
    };
    let destination = std::path::PathBuf::from(destination);
    std::fs::create_dir(&destination).unwrap();
    let original = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/dual-gap-field-v4/motor-domain.json");
    assert_eq!(std::fs::metadata(&original).unwrap().len(), 178852614);
    let target = destination.join("original-field.json");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)
        .unwrap();
    let mut output = FieldWriter::new(std::io::BufWriter::with_capacity(IO_CHUNK_BYTES, file));
    let mut input =
        std::io::BufReader::with_capacity(IO_CHUNK_BYTES, std::fs::File::open(&original).unwrap());
    let copied = std::io::copy(&mut input, &mut output).unwrap();
    let (mut file, digest, bytes) = output.finish().unwrap();
    file.flush().unwrap();
    file.get_ref().sync_all().unwrap();
    assert_eq!(copied, bytes);
    assert_eq!(bytes, 178852614);
    let mut check = Sha256::new();
    let mut reader = std::fs::File::open(&target).unwrap();
    let mut buffer = [0u8; IO_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buffer).unwrap();
        if n == 0 {
            break;
        }
        check.update(&buffer[..n]);
    }
    assert_eq!(format!("{:x}", check.finalize()), digest);
    let receipt = serde_json::json!({"original":original,"original_sha256":digest,"bytes":bytes,"io_buffer_bytes":IO_CHUNK_BYTES,
        "scope":"Exact retained179MB linear scientific-field byte transfer. Raw legacy linear extraction has a different schema; this does not claim new canonical streamed-header validation or native rendering for it."});
    std::fs::write(
        destination.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}
