//! External/mixed cohorts retain full originals and recompute every scalar row.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    motor_cohort::Status,
    motor_cohort_archive::{ArtifactRef, EXTERNAL_FORMAT, FORMAT, Manifest},
    motor_field::ResultData,
    motor_field_artifact::{Artifact, MAX_FIELD_BYTES, MAX_MANIFEST_BYTES},
};
use std::{
    collections::BTreeMap,
    io::{Cursor, Read},
    path::Path,
};

type Objects = BTreeMap<String, Vec<u8>>;
fn insert(objects: &mut Objects, bytes: Vec<u8>) -> ArtifactRef {
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let reference = ArtifactRef {
        sha256: sha256.clone(),
        bytes: bytes.len(),
    };
    objects.insert(sha256, bytes);
    reference
}
fn fixture(count: usize) -> (Manifest, Objects) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-archive-v1");
    let mut manifest = Manifest::decode(&std::fs::read(root.join("cohort.json")).unwrap()).unwrap();
    let mut objects: Objects = std::fs::read_dir(root.join("objects"))
        .unwrap()
        .map(|p| {
            let p = p.unwrap();
            (
                p.file_name().to_str().unwrap().to_owned(),
                std::fs::read(p.path()).unwrap(),
            )
        })
        .collect();
    manifest.format = EXTERNAL_FORMAT.into();
    manifest.schema_version = 2;
    for member in std::iter::once(&mut manifest.adopted)
        .chain(&mut manifest.companions)
        .take(count)
    {
        let old = objects.remove(&member.result.sha256).unwrap();
        let result: ResultData = serde_json::from_slice(&old).unwrap();
        let artifact = Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap();
        member.field = Some(insert(&mut objects, result.field_json.into_bytes()));
        member.result = insert(&mut objects, serde_json::to_vec(&artifact).unwrap());
    }
    (manifest, objects)
}
fn replay(
    manifest: &Manifest,
    objects: &Objects,
) -> Result<sonium_speaker_contract::motor_cohort_archive::Validated, String> {
    manifest.validate_with(|r| {
        objects
            .get(&r.sha256)
            .map(|b| Box::new(Cursor::new(b)) as Box<dyn Read>)
            .ok_or_else(|| "Missing full original".into())
    })
}
fn assessment() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-worker-v1/assessment.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn external_and_mixed_archives_preserve_all_failed_rows_and_original_references() {
    for count in [1, 3, 5] {
        let (manifest, objects) = fixture(count);
        assert_eq!(objects.len(), 10 + count);
        assert_eq!(
            std::iter::once(&manifest.adopted)
                .chain(&manifest.companions)
                .map(|m| m.references().count())
                .sum::<usize>(),
            10 + count
        );
        let decoded = Manifest::decode(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        let actual = replay(&decoded, &objects).unwrap();
        assert_eq!(actual.assessment.status, Status::Failed);
        assert_eq!(
            serde_json::to_value(actual.assessment).unwrap(),
            assessment()
        );
    }
}

#[test]
fn external_headers_reject_version_confusion_budgets_and_unsafe_refs_before_provider() {
    let (manifest, _) = fixture(5);
    for case in 0..7 {
        let mut bad = manifest.clone();
        match case {
            0 => {
                bad.format = FORMAT.into();
                bad.schema_version = 1;
            }
            1 => bad.schema_version = 1,
            2 => bad.adopted.field.as_mut().unwrap().bytes = MAX_FIELD_BYTES as usize + 1,
            3 => bad.adopted.result.bytes = MAX_MANIFEST_BYTES + 1,
            4 => bad.adopted.field.as_mut().unwrap().sha256 = "../outside".into(),
            5 => bad.adopted.field.as_mut().unwrap().bytes = 0,
            _ => bad.schema_version = 3,
        }
        assert!(
            bad.validate_with(|_| panic!("Invalid header opened object provider"))
                .is_err()
        );
    }
    let mut injection = serde_json::to_value(manifest).unwrap();
    injection["assessment"] = "met".into();
    assert!(Manifest::decode(&serde_json::to_vec(&injection).unwrap()).is_err());
}

#[test]
fn missing_corrupt_truncated_and_misbound_full_fields_cannot_supply_scalar_evidence() {
    let (manifest, objects) = fixture(5);
    let field = manifest.adopted.field.as_ref().unwrap();
    let mut missing = objects.clone();
    missing.remove(&field.sha256);
    assert!(replay(&manifest, &missing).is_err());
    let mut corrupt = objects.clone();
    corrupt.get_mut(&field.sha256).unwrap()[0] = b' ';
    assert!(replay(&manifest, &corrupt).is_err());
    let mut short = objects.clone();
    short.get_mut(&field.sha256).unwrap().pop();
    assert!(replay(&manifest, &short).is_err());
    let mut changed = manifest.clone();
    changed.adopted.field = changed.companions[0].field.clone();
    let mut original_opened = false;
    assert!(
        changed
            .validate_with(|r| {
                if r == changed.adopted.field.as_ref().unwrap() {
                    original_opened = true;
                }
                Ok(Box::new(Cursor::new(objects.get(&r.sha256).unwrap())) as Box<dyn Read>)
            })
            .is_err()
    );
    assert!(!original_opened);
    let mut no_descriptor = manifest;
    no_descriptor.adopted.field = None;
    assert!(replay(&no_descriptor, &objects).is_err());
}

#[test]
fn partial_external_evidence_is_unassessed_and_unverified_scalar_relabeling_refuses() {
    let (mut manifest, mut objects) = fixture(5);
    manifest.companions.clear();
    assert_eq!(
        replay(&manifest, &objects).unwrap().assessment.status,
        Status::Unassessed
    );
    let mut artifact: Artifact =
        serde_json::from_slice(&objects[&manifest.adopted.result.sha256]).unwrap();
    artifact.metadata.parameters.lorentz_force_factor_tm[0] = -100.;
    manifest.adopted.result = insert(&mut objects, serde_json::to_vec(&artifact).unwrap());
    assert!(replay(&manifest, &objects).is_err());
}

#[test]
fn infinite_original_streams_are_bounded_by_full_field_length_plus_one() {
    let (manifest, objects) = fixture(5);
    let field = manifest.adopted.field.as_ref().unwrap();
    use std::{cell::Cell, rc::Rc};
    let consumed = Rc::new(Cell::new(0));
    struct Count<R> {
        inner: R,
        consumed: Rc<Cell<usize>>,
    }
    impl<R: Read> Read for Count<R> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            assert!(bytes.len() <= 65536);
            let count = self.inner.read(bytes)?;
            self.consumed.set(self.consumed.get() + count);
            Ok(count)
        }
    }
    assert!(
        manifest
            .validate_with(|r| {
                if r == field {
                    Ok(Box::new(Count {
                        inner: Cursor::new(&objects[&field.sha256]).chain(std::io::repeat(b' ')),
                        consumed: Rc::clone(&consumed),
                    }) as Box<dyn Read>)
                } else {
                    Ok(Box::new(Cursor::new(&objects[&r.sha256])) as Box<dyn Read>)
                }
            })
            .is_err()
    );
    assert_eq!(consumed.get(), field.bytes + 1);
}

#[test]
fn legacy_members_keep_their_v1_wire_shape_and_original_assessment() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-archive-v1");
    let bytes = std::fs::read(root.join("cohort.json")).unwrap();
    let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let manifest = Manifest::decode(&bytes).unwrap();
    assert_eq!(serde_json::to_value(&manifest).unwrap(), original);
    assert!(
        std::iter::once(&manifest.adopted)
            .chain(&manifest.companions)
            .all(|m| m.field.is_none())
    );
    let verified = manifest
        .validate_with(|r| {
            std::fs::File::open(root.join("objects").join(&r.sha256))
                .map(|f| Box::new(f) as Box<dyn Read>)
                .map_err(|e| e.to_string())
        })
        .unwrap();
    assert_eq!(
        serde_json::to_value(verified.assessment).unwrap(),
        assessment()
    );
}
