//! Object generation, member integrity and offset invariants for indexed native reads.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::studio_whole::{File as Member, Run, object::VerifiedObject};
use std::{
    fs::File,
    io::{Seek, SeekFrom, Write},
    sync::Arc,
};
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn fixture() -> (tempfile::TempDir, std::path::PathBuf, Arc<Run>, Vec<u8>) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("object");
    let bytes = b"selected-original-unrelated-original".to_vec();
    std::fs::write(&path, &bytes).unwrap();
    let files = vec![
        Member {
            name: "a.vtu".into(),
            offset: 0,
            bytes: 17,
            sha256: hash(&bytes[..17]),
        },
        Member {
            name: "b.json".into(),
            offset: 17,
            bytes: (bytes.len() - 17) as u64,
            sha256: hash(&bytes[17..]),
        },
    ];
    let run = Arc::new(Run {
        format: "storage-only test fixture".into(),
        schema_version: 1,
        canonical_document_sha256: String::new(),
        study_id: String::new(),
        request_sha256: String::new(),
        report_json: String::new(),
        object_sha256: hash(&bytes),
        object_bytes: bytes.len() as u64,
        files,
        scope: "Storage invariants only; no scientific input binding claimed".into(),
    });
    (directory, path, run, bytes)
}
#[test]
fn verifies_all_bytes_before_indexed_access_and_enforces_limits_and_layout() {
    let (_dir, path, run, bytes) = fixture();
    let mut file = File::open(&path).unwrap();
    let verified = VerifiedObject::open(run.clone(), &mut file).unwrap();
    assert_eq!(verified.read(&file, "a.vtu", 17).unwrap(), bytes[..17]);
    assert_eq!(verified.read(&file, "b.json", 100).unwrap(), bytes[17..]);
    assert!(verified.read(&file, "a.vtu", 16).is_err());
    assert!(verified.read(&file, "unknown", 100).is_err());
    let mut bad = (*run).clone();
    bad.files[1].offset += 1;
    assert!(
        VerifiedObject::open(Arc::new(bad), &mut file)
            .unwrap_err()
            .contains("layout")
    );
    let mut bad = bytes;
    bad[20] = b'X';
    std::fs::write(&path, bad).unwrap();
    assert!(VerifiedObject::open(run, &mut file).is_err());
}
#[test]
fn requested_and_unrelated_writes_truncation_and_growth_invalidate_an_open_generation() {
    for change in [0, 20, 100, 101] {
        let (_dir, path, run, bytes) = fixture();
        let mut file = File::open(&path).unwrap();
        let verified = VerifiedObject::open(run.clone(), &mut file).unwrap();
        let mut writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        if change < 100 {
            writer.seek(SeekFrom::Start(change)).unwrap();
            writer.write_all(b"X").unwrap();
        } else {
            writer
                .set_len(if change == 100 {
                    1
                } else {
                    bytes.len() as u64 + 1
                })
                .unwrap();
        }
        assert!(verified.read(&file, "a.vtu", 100).is_err());
        assert!(
            run.copy_file(File::open(&path).unwrap(), Some("a.vtu"), Vec::new())
                .is_err()
        );
    }
}
#[test]
fn byte_identical_replacement_is_a_different_generation() {
    let (dir, path, run, bytes) = fixture();
    let mut file = File::open(&path).unwrap();
    let verified = VerifiedObject::open(run, &mut file).unwrap();
    let replacement = dir.path().join("replacement");
    std::fs::write(&replacement, &bytes).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_times(
            std::fs::FileTimes::new().set_modified(file.metadata().unwrap().modified().unwrap()),
        )
        .unwrap();
    let other = File::open(replacement).unwrap();
    #[cfg(unix)]
    assert!(verified.read(&other, "a.vtu", 100).is_err());
    #[cfg(not(unix))]
    assert_eq!(verified.read(&other, "a.vtu", 100).unwrap(), bytes[..17]);
    assert_eq!(verified.read(&file, "a.vtu", 100).unwrap(), bytes[..17]);
}
#[test]
#[cfg(unix)]
fn restored_modified_time_cannot_hide_an_unrelated_write_and_restore_requires_reopening() {
    let (_dir, path, run, bytes) = fixture();
    let mut file = File::open(&path).unwrap();
    let modified = file.metadata().unwrap().modified().unwrap();
    let verified = VerifiedObject::open(run.clone(), &mut file).unwrap();
    let mut writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    writer.seek(SeekFrom::Start(20)).unwrap();
    writer.write_all(b"X").unwrap();
    writer
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    assert!(verified.read(&file, "a.vtu", 100).is_err());
    writer.seek(SeekFrom::Start(0)).unwrap();
    writer.write_all(&bytes).unwrap();
    writer
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    assert!(verified.read(&file, "a.vtu", 100).is_err());
    let reopened = VerifiedObject::open(run, &mut file).unwrap();
    assert_eq!(reopened.read(&file, "a.vtu", 100).unwrap(), bytes[..17]);
}
#[test]
#[cfg(unix)]
fn positional_reads_share_a_handle_without_moving_its_cursor() {
    let (_dir, path, run, bytes) = fixture();
    let mut file = File::open(path).unwrap();
    let verified = Arc::new(VerifiedObject::open(run, &mut file).unwrap());
    file.seek(SeekFrom::Start(2)).unwrap();
    let file = Arc::new(file);
    let threads = (0..8)
        .map(|i| {
            let verified = verified.clone();
            let file = file.clone();
            let bytes = bytes.clone();
            std::thread::spawn(move || {
                let (name, expected) = if i % 2 == 0 {
                    ("a.vtu", &bytes[..17])
                } else {
                    ("b.json", &bytes[17..])
                };
                for _ in 0..20 {
                    assert_eq!(verified.read(&file, name, 100).unwrap(), expected);
                }
            })
        })
        .collect::<Vec<_>>();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!((&*file).stream_position().unwrap(), 2);
}

#[test]
fn forced_full_verification_preserves_integrity_without_kernel_watches() {
    let (_dir, path, run, bytes) = fixture();
    let mut file = File::open(&path).unwrap();
    let verified = VerifiedObject::open_full(run, &mut file).unwrap();
    assert_eq!(verified.preview_policy(), "complete_object_per_read");
    assert_eq!(verified.read(&file, "a.vtu", 100).unwrap(), bytes[..17]);
    let mut writer = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    writer.seek(SeekFrom::Start(20)).unwrap();
    writer.write_all(b"X").unwrap();
    assert!(verified.read(&file, "a.vtu", 100).is_err());
}
