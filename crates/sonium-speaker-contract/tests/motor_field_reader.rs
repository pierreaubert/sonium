//! External field display parity and changed-reader/cache rejection.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    motor_field::ResultData, motor_field_artifact::Artifact, motor_field_view as view,
};
use std::io::{Cursor, Read, Seek, SeekFrom};

fn fixture() -> ResultData {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-bh/result.json",
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn retained_external_worker_job_file_reconstructs_the_canonical_original_view() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation");
    let job = root.join("motor-job-artifact-v1/jobs/external-motor");
    let artifact = Artifact::decode(&std::fs::read(job.join("result.json")).unwrap()).unwrap();
    let inline: ResultData = serde_json::from_slice(
        &std::fs::read(root.join("motor-cohort-worker-v1/0.result.json")).unwrap(),
    )
    .unwrap();
    let actual = view::from_artifact(&artifact, |id| {
        std::fs::File::open(job.join("objects").join(id)).map_err(|e| e.to_string())
    })
    .unwrap();
    assert_eq!(actual, view::from_result(&inline).unwrap());
    assert_eq!(actual.original_field_sha256, inline.field_sha256);
}

#[test]
fn external_reconstruction_matches_inline_and_checks_saved_cache() {
    let result = fixture();
    let expected = view::from_result(&result).unwrap();
    let mut artifact = Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap();
    for cache in [None, Some(expected.clone())] {
        artifact.metadata.field_view = cache;
        let mut reader = Cursor::new(result.field_json.as_bytes());
        reader.set_position(19);
        let actual = view::from_artifact(&artifact, |id| {
            assert_eq!(id, result.field_sha256);
            Ok(reader)
        })
        .unwrap();
        assert_eq!(actual, expected);
    }
    artifact.metadata.field_view.as_mut().unwrap().fields[2].flux[103] += 1.;
    assert!(
        view::from_artifact(&artifact, |_| Ok(Cursor::new(result.field_json.as_bytes())))
            .unwrap_err()
            .contains("cache")
    );
}

struct ChangedReader {
    inner: Cursor<Vec<u8>>,
    rewinds: usize,
}
impl Read for ChangedReader {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        // Exercise short reads in both binding and nodal-array passes.
        let count = bytes.len().min(37);
        self.inner.read(&mut bytes[..count])
    }
}
impl Seek for ChangedReader {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        if position == SeekFrom::Start(0) {
            self.rewinds += 1;
            if self.rewinds == 2 {
                // Valid JSON with changed exact original bytes.
                self.inner.get_mut().push(b' ');
            }
        }
        self.inner.seek(position)
    }
}

#[test]
fn original_changed_between_binding_and_array_passes_cannot_supply_a_view() {
    let result = fixture();
    let artifact = Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap();
    let reader = ChangedReader {
        inner: Cursor::new(result.field_json.into_bytes()),
        rewinds: 0,
    };
    assert!(
        view::from_artifact(&artifact, |_| Ok(reader))
            .unwrap_err()
            .contains("changed during display")
    );
}

#[test]
fn invalid_headers_originals_and_seek_failures_refuse_display() {
    let result = fixture();
    let mut artifact = Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap();
    artifact.metadata.field_sha256 = "../outside".into();
    assert!(
        view::from_artifact::<Cursor<&[u8]>>(&artifact, |_| panic!(
            "invalid header opened provider"
        ))
        .is_err()
    );
    artifact.metadata.field_sha256 = result.field_sha256;
    for bytes in [
        &result.field_json.as_bytes()[..result.field_json.len() - 1],
        b"{}".as_slice(),
    ] {
        assert!(view::from_artifact(&artifact, |_| Ok(Cursor::new(bytes))).is_err());
    }
    struct NoSeek;
    impl Read for NoSeek {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("failed rewind must not read")
        }
    }
    impl Seek for NoSeek {
        fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
            Err(std::io::Error::other("storage cannot rewind"))
        }
    }
    assert!(
        view::from_artifact(&artifact, |_| Ok(NoSeek))
            .unwrap_err()
            .contains("cannot rewind")
    );
}
