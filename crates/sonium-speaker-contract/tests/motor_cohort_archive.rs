//! Complete cohort archive replay, source mixing and bounded provider reads.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    motor_cohort::Status,
    motor_cohort_archive::{ArtifactRef, FORMAT, Manifest, Member},
    report_bundle::MAX_REPORT_RESULT_BYTES,
};
use std::{
    cell::Cell,
    collections::BTreeMap,
    io::{Cursor, Read},
    rc::Rc,
};

type Objects = BTreeMap<String, Vec<u8>>;

fn execution_fixture() -> (Manifest, Objects) {
    use sonium_speaker_contract::{
        execution_evidence::{CampaignExecution, ExecutionPolicy},
        job::ExecutionLimits,
        motor_cohort_archive::{EXECUTION_FORMAT, MemberExecution},
    };
    let (mut manifest, mut objects) = fixture();
    let baseline = sonium_speaker_contract::document::ProjectDocument::decode(
        std::str::from_utf8(&objects[&manifest.adopted.input.sha256]).unwrap(),
    )
    .unwrap();
    let cohort = manifest.validate_structure().unwrap();
    let fingerprint = sonium_speaker_contract::motor_campaign::MotorCampaignPlan::prepare(
        baseline,
        manifest.adopted.study_id.clone(),
        cohort.variations,
        cohort.criteria,
    )
    .unwrap()
    .fingerprint()
    .unwrap();
    let request = CampaignExecution::new(
        "execution-fixture".into(),
        fingerprint,
        ExecutionPolicy {
            limits: Some(ExecutionLimits {
                max_address_space_bytes: 1024 * 1024 * 1024,
            }),
        },
    )
    .unwrap();
    for (i, member) in std::iter::once(&mut manifest.adopted)
        .chain(&mut manifest.companions)
        .enumerate()
    {
        let job_id = format!("execution-fixture-case-{i}");
        // Synthetic transport fixture, not an observed kernel record.
        let bytes = serde_json::to_vec(&serde_json::json!({
            "format":"sonium-worker-execution-limits-v1","schema_version":1,
            "job_id":job_id,"input_hash":member.input.sha256,"worker_pid":123,
            "requested":request.policy.limits.unwrap(),
            "installed":{"address_space_soft_bytes":536870912,"address_space_hard_bytes":536870912,
                "core_file_bytes":0,"virtual_bytes_at_start":11411456}
        }))
        .unwrap();
        let receipt = ArtifactRef {
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len(),
        };
        objects.insert(receipt.sha256.clone(), bytes);
        member.execution = Some(MemberExecution {
            job_id,
            receipt: Some(receipt),
        });
    }
    manifest.format = EXECUTION_FORMAT.into();
    manifest.schema_version = 3;
    manifest.execution = Some(request);
    (manifest, objects)
}

#[test]
fn execution_receipts_replay_with_originals_and_partial_evidence_stays_unassessed() {
    let (manifest, objects) = execution_fixture();
    let decoded = Manifest::decode(&serde_json::to_vec(&manifest).unwrap()).unwrap();
    let verified = replay(&decoded, &objects).unwrap();
    assert_eq!(verified.execution_receipts.len(), 5);
    assert_eq!(verified.assessment.status, Status::Failed);
    let mut partial = decoded;
    partial.companions.remove(0);
    let verified = replay(&partial, &objects).unwrap();
    assert_eq!(verified.assessment.status, Status::Unassessed);
    assert_eq!(verified.execution_receipts.len(), 4);
    let mut uncapped = manifest;
    uncapped.execution = Some(
        sonium_speaker_contract::execution_evidence::CampaignExecution::new(
            "execution-fixture".into(),
            uncapped.execution.as_ref().unwrap().plan_sha256.clone(),
            sonium_speaker_contract::execution_evidence::ExecutionPolicy { limits: None },
        )
        .unwrap(),
    );
    for member in std::iter::once(&mut uncapped.adopted).chain(&mut uncapped.companions) {
        member.execution.as_mut().unwrap().receipt = None;
    }
    assert!(
        replay(&uncapped, &objects)
            .unwrap()
            .execution_receipts
            .is_empty()
    );
}

#[test]
fn missing_corrupt_rehashed_wrong_case_or_over_limit_receipts_are_refused() {
    let (manifest, objects) = execution_fixture();
    let reference = manifest
        .adopted
        .execution
        .as_ref()
        .unwrap()
        .receipt
        .as_ref()
        .unwrap();
    let mut missing = objects.clone();
    missing.remove(&reference.sha256);
    assert!(replay(&manifest, &missing).is_err());
    for field in [
        "job_id",
        "input_hash",
        "requested",
        "installed",
        "worker_pid",
    ] {
        let mut changed = manifest.clone();
        let mut objects = objects.clone();
        let mut receipt: serde_json::Value =
            serde_json::from_slice(&objects[&reference.sha256]).unwrap();
        match field {
            "job_id" => receipt[field] = "execution-fixture-case-1".into(),
            "input_hash" => receipt[field] = "0".repeat(64).into(),
            "requested" => {
                receipt[field]["max_address_space_bytes"] = (2_u64 * 1024 * 1024 * 1024).into()
            }
            "installed" => {
                receipt[field]["address_space_hard_bytes"] = (2_u64 * 1024 * 1024 * 1024).into()
            }
            "worker_pid" => receipt[field] = 0.into(),
            _ => unreachable!(),
        }
        let bytes = serde_json::to_vec(&receipt).unwrap();
        let updated = ArtifactRef {
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len(),
        };
        objects.insert(updated.sha256.clone(), bytes);
        changed.adopted.execution.as_mut().unwrap().receipt = Some(updated);
        assert!(replay(&changed, &objects).is_err(), "{field}");
    }
    let mut changed = manifest.clone();
    changed.adopted.execution.as_mut().unwrap().receipt = None;
    assert!(changed.validate_structure().is_err());
    changed = manifest.clone();
    changed.schema_version = 2;
    changed.format = sonium_speaker_contract::motor_cohort_archive::EXTERNAL_FORMAT.into();
    assert!(changed.validate_structure().is_err());
    changed = manifest;
    changed.companions[1].execution = changed.companions[0].execution.clone();
    assert!(changed.validate_structure().is_err());
}

#[test]
fn rehashed_input_and_receipt_cannot_change_the_complete_frozen_project() {
    let (mut manifest, mut objects) = execution_fixture();
    let mut input: serde_json::Value =
        serde_json::from_slice(&objects[&manifest.adopted.input.sha256]).unwrap();
    input["name"] = "Different complete project with the same physical motor".into();
    let bytes = serde_json::to_vec(&input).unwrap();
    let reference = ArtifactRef {
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        bytes: bytes.len(),
    };
    objects.insert(reference.sha256.clone(), bytes);
    manifest.adopted.input = reference;
    let case = manifest.adopted.execution.as_mut().unwrap();
    let mut receipt: serde_json::Value =
        serde_json::from_slice(&objects[&case.receipt.as_ref().unwrap().sha256]).unwrap();
    receipt["input_hash"] = manifest.adopted.input.sha256.clone().into();
    let bytes = serde_json::to_vec(&receipt).unwrap();
    let reference = ArtifactRef {
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        bytes: bytes.len(),
    };
    objects.insert(reference.sha256.clone(), bytes);
    case.receipt = Some(reference);
    assert!(
        replay(&manifest, &objects)
            .unwrap_err()
            .contains("complete scientific campaign")
    );
}

fn fixture() -> (Manifest, Objects) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-worker-v1");
    let mut objects = Objects::new();
    let mut members: Vec<_> = (0..5)
        .map(|i| {
            let mut reference = |suffix: &str| {
                let bytes = std::fs::read(root.join(format!("{i}.{suffix}.json"))).unwrap();
                let sha256 = format!("{:x}", Sha256::digest(&bytes));
                let r = ArtifactRef {
                    sha256: sha256.clone(),
                    bytes: bytes.len(),
                };
                objects.insert(sha256, bytes);
                r
            };
            Member {
                study_id: "motor-bh".into(),
                input: reference("input"),
                result: reference("result"),
                field: None,
                execution: None,
            }
        })
        .collect();
    let plan_json = std::fs::read_to_string(root.join("plan.json")).unwrap();
    let plan_sha256 = format!("{:x}", Sha256::digest(plan_json.as_bytes()));
    (
        Manifest {
            format: FORMAT.into(),
            schema_version: 1,
            plan_json,
            plan_sha256,
            adopted: members.remove(0),
            companions: members,
            execution: None,
        },
        objects,
    )
}

fn replay(
    manifest: &Manifest,
    objects: &Objects,
) -> Result<sonium_speaker_contract::motor_cohort_archive::Validated, String> {
    manifest.validate_with(|reference| {
        objects
            .get(&reference.sha256)
            .map(|b| Box::new(Cursor::new(b.clone())) as Box<dyn Read>)
            .ok_or_else(|| "Original object missing".into())
    })
}

#[test]
fn original_full_objects_recompute_failed_rows_after_manifest_roundtrip() {
    let (manifest, objects) = fixture();
    let bytes = serde_json::to_vec_pretty(&manifest).unwrap();
    let decoded = Manifest::decode(&bytes).unwrap();
    let verified = replay(&decoded, &objects).unwrap();
    assert_eq!(verified.assessment.status, Status::Failed);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/motor-cohort-worker-v1/assessment.json");
    let original: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(&verified.assessment).unwrap(),
        original
    );
    assert!(bytes.len() < 65536); // Full fields remain in the exact objects.
    assert!(objects.values().map(Vec::len).sum::<usize>() > 10_000_000);
    let mut partial = manifest.clone();
    partial.companions.remove(0); // Remove the observed failing spatial comparison.
    let report = replay(&partial, &objects).unwrap().assessment;
    assert_eq!(report.status, Status::Unassessed);
    assert!(report.comparisons[0].changes.is_none());
}

#[test]
fn corrupt_missing_mixed_and_duplicate_originals_cannot_supply_acceptance() {
    let (manifest, mut objects) = fixture();
    let mut altered = manifest.clone();
    altered.adopted.result = manifest.companions[0].result.clone();
    assert!(replay(&altered, &objects).is_err()); // Hash-correct result, wrong input.
    altered = manifest.clone();
    altered.adopted = manifest.companions[0].clone();
    assert!(replay(&altered, &objects).is_err()); // Wrong adopted numerical setting.
    altered = manifest.clone();
    altered.companions = vec![manifest.companions[0].clone(); 2];
    assert!(replay(&altered, &objects).is_err());
    let key = manifest.companions[1].result.sha256.clone();
    let original = objects.remove(&key).unwrap();
    assert!(replay(&manifest, &objects).is_err());
    let mut corrupt = original.clone();
    corrupt[0] ^= 1;
    objects.insert(key.clone(), corrupt);
    assert!(replay(&manifest, &objects).is_err());
    objects.insert(key, original);
    let mut json = serde_json::to_value(&manifest).unwrap();
    json["assessment"] = serde_json::json!({"status":"met"});
    assert!(Manifest::decode(&serde_json::to_vec(&json).unwrap()).is_err());
}

struct Endless {
    bytes_read: Rc<Cell<usize>>,
}
impl Read for Endless {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        bytes.fill(b' ');
        self.bytes_read.set(self.bytes_read.get() + bytes.len());
        Ok(bytes.len())
    }
}

#[test]
fn invalid_metadata_never_opens_objects_and_long_streams_stop_after_declared_plus_one() {
    let (manifest, _) = fixture();
    for case in ["size", "path", "plan", "schema", "count"] {
        let mut invalid = manifest.clone();
        match case {
            "size" => invalid.adopted.result.bytes = MAX_REPORT_RESULT_BYTES + 1,
            "path" => invalid.adopted.input.sha256 = "../objects/secret".into(),
            "plan" => invalid.plan_json.push(' '),
            "schema" => invalid.schema_version = 2,
            _ => invalid.companions.push(invalid.companions[0].clone()),
        }
        let mut opens = 0;
        assert!(
            invalid
                .validate_with(|_| {
                    opens += 1;
                    Err("Must not open".into())
                })
                .is_err()
        );
        assert_eq!(opens, 0, "{case}");
    }
    let mut short = manifest;
    short.adopted.input.bytes = 1;
    let read = Rc::new(Cell::new(0));
    assert!(
        short
            .validate_with(|_| Ok(Box::new(Endless {
                bytes_read: read.clone()
            })))
            .is_err()
    );
    assert_eq!(read.get(), 2);
}

struct Tracked {
    cursor: Cursor<Vec<u8>>,
    active: Rc<Cell<usize>>,
}
impl Read for Tracked {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.cursor.read(bytes)
    }
}
impl Drop for Tracked {
    fn drop(&mut self) {
        self.active.set(self.active.get() - 1);
    }
}

#[test]
fn readers_close_between_objects_and_on_failed_verification() {
    let (manifest, objects) = fixture();
    for corrupt in [false, true] {
        let active = Rc::new(Cell::new(0));
        let peak = Cell::new(0);
        let result = manifest.validate_with(|reference| {
            active.set(active.get() + 1);
            peak.set(peak.get().max(active.get()));
            let mut bytes = objects[&reference.sha256].clone();
            if corrupt {
                bytes.push(b' ');
            }
            Ok(Box::new(Tracked {
                cursor: Cursor::new(bytes),
                active: active.clone(),
            }))
        });
        assert_eq!(result.is_err(), corrupt);
        assert_eq!(peak.get(), 1);
        assert_eq!(active.get(), 0);
    }
}
