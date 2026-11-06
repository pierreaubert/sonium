//! External-object lifecycle, execution identity and cancellation linearization.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::job_service::{ExecutionLease, JobState, JobStore, ReadyArtifact};
use std::path::Path;

fn running(store: &JobStore, id: &str) {
    store
        .submit(
            id,
            "artifact-test",
            "motor-bh",
            b"immutable scientific input",
        )
        .unwrap();
    assert!(store.start_queued(id).unwrap());
}
fn ready<'a>(
    store: &JobStore,
    owner: &'a ExecutionLease,
    id: &str,
    bytes: &[u8],
) -> ReadyArtifact<'a> {
    let mut stage = store.stage_artifact(owner, id).unwrap();
    stage.writer().write_all(bytes).unwrap();
    stage
        .seal(&format!("{:x}", Sha256::digest(bytes)), bytes.len() as u64)
        .unwrap()
}
fn empty_staging(root: &Path, id: &str) {
    let path = root.join(id).join(".artifact-staging");
    assert!(std::fs::read_dir(path).unwrap().next().is_none());
}

#[test]
fn sealed_private_data_publishes_exact_object_then_terminal_manifest_and_is_immutable() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "original");
    let data = b"all original bytes\n";
    let stage = ready(&store, &owner, "original", data);
    let identity = stage.identity().clone();
    assert!(!folder.path().join("original/objects").exists());
    assert!(!folder.path().join("original/result.json").exists());
    let payload = serde_json::json!({"original":identity,"diagnostic_only":false});
    let done = store.finish_artifact("original", stage, &payload).unwrap();
    assert_eq!(done.state, JobState::Completed);
    let path = folder
        .path()
        .join("original/objects")
        .join(&identity.sha256);
    assert_eq!(std::fs::read(&path).unwrap(), data);
    let result = std::fs::read(folder.path().join("original/result.json")).unwrap();
    assert_eq!(result, serde_json::to_vec(&payload).unwrap());
    assert_eq!(store.request_cancel("original").unwrap(), done);
    assert!(store.stage_artifact(&owner, "original").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), data);
    assert_eq!(
        std::fs::read(folder.path().join("original/result.json")).unwrap(),
        result
    );
    empty_staging(folder.path(), "original");
}

#[test]
fn cancellation_during_writable_staging_discards_original_and_oversized_metadata() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "cancelled");
    let mut stage = store.stage_artifact(&owner, "cancelled").unwrap();
    stage.writer().write_all(b"first").unwrap();
    assert_eq!(
        store.request_cancel("cancelled").unwrap().state,
        JobState::Cancelling
    );
    stage.writer().write_all(b"second").unwrap();
    let data = b"firstsecond";
    let sealed = stage
        .seal(&format!("{:x}", Sha256::digest(data)), data.len() as u64)
        .unwrap();
    // Cancellation wins even when the executor's manifest itself is invalid.
    let huge = serde_json::json!({"untrusted":"x".repeat(4*1024*1024+1)});
    assert_eq!(
        store
            .finish_artifact("cancelled", sealed, &huge)
            .unwrap()
            .state,
        JobState::Cancelled
    );
    let result: serde_json::Value = serde_json::from_slice(
        &std::fs::read(folder.path().join("cancelled/result.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        result,
        serde_json::json!({"cancelled":true,"diagnostic_only":true})
    );
    assert!(!folder.path().join("cancelled/objects").exists());
    empty_staging(folder.path(), "cancelled");
}

#[test]
fn abandoned_corrupt_and_over_budget_stages_are_removed_without_publication() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "bad");
    for (hash, count) in [
        ("0".repeat(64), 3),
        ("../escape".into(), 3),
        ("0".repeat(64), 2 * 1024 * 1024 * 1024 + 1),
    ] {
        let mut stage = store.stage_artifact(&owner, "bad").unwrap();
        stage.writer().write_all(b"abc").unwrap();
        assert!(stage.seal(&hash, count).is_err());
        empty_staging(folder.path(), "bad");
    }
    drop(ready(
        &store,
        &owner,
        "bad",
        b"retained only until publication",
    ));
    empty_staging(folder.path(), "bad");
    assert!(!folder.path().join("bad/result.json").exists());
    let sealed = ready(&store, &owner, "bad", b"valid bytes");
    let huge = serde_json::json!({"untrusted":"x".repeat(4*1024*1024+1)});
    assert!(store.finish_artifact("bad", sealed, &huge).is_err());
    empty_staging(folder.path(), "bad");
    assert!(!folder.path().join("bad/objects").exists());
    assert_eq!(store.load("bad").unwrap().state, JobState::Running);
}

#[test]
fn foreign_execution_owners_and_wrong_job_publication_are_refused() {
    let folder = tempfile::tempdir().unwrap();
    let foreign = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let other = JobStore::open(foreign.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    let stranger = other.execution_lease().unwrap();
    running(&store, "one");
    running(&store, "two");
    running(&other, "one");
    assert!(store.stage_artifact(&stranger, "one").is_err());
    assert!(store.stage_artifact(&owner, "../outside").is_err());
    let stage = ready(&store, &owner, "one", b"source object");
    assert!(
        store
            .finish_artifact("two", stage, &serde_json::json!({}))
            .is_err()
    );
    let stage = ready(&store, &owner, "one", b"source object");
    assert!(
        other
            .finish_artifact("one", stage, &serde_json::json!({}))
            .is_err()
    );
    empty_staging(folder.path(), "one");
    for id in ["one", "two"] {
        assert!(!folder.path().join(id).join("result.json").exists());
    }
}

#[test]
fn existing_objects_and_result_collisions_never_overwrite_bytes_or_complete() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    for id in ["object-collision", "result-collision"] {
        running(&store, id);
        let stage = ready(&store, &owner, id, b"complete original");
        let hash = stage.identity().sha256.clone();
        let job = folder.path().join(id);
        if id == "object-collision" {
            std::fs::create_dir(job.join("objects")).unwrap();
            std::fs::write(job.join("objects").join(&hash), b"existing bytes").unwrap();
        } else {
            std::fs::create_dir(job.join("result.json")).unwrap();
        }
        assert!(
            store
                .finish_artifact(id, stage, &serde_json::json!({"field":hash}))
                .is_err()
        );
        assert_eq!(store.load(id).unwrap().state, JobState::Running);
        empty_staging(folder.path(), id);
        if id == "object-collision" {
            assert_eq!(
                std::fs::read(job.join("objects").join(hash)).unwrap(),
                b"existing bytes"
            );
        } else {
            assert!(!job.join("objects").exists());
            assert!(job.join("result.json").is_dir());
        }
    }
}

#[cfg(unix)]
#[test]
fn symlinked_artifact_directories_are_refused_without_outside_writes() {
    let folder = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "links");
    let staging = folder.path().join("links/.artifact-staging");
    std::os::unix::fs::symlink(outside.path(), &staging).unwrap();
    assert!(store.stage_artifact(&owner, "links").is_err());
    std::fs::remove_file(staging).unwrap();
    let stage = ready(&store, &owner, "links", b"complete original");
    std::os::unix::fs::symlink(outside.path(), folder.path().join("links/objects")).unwrap();
    assert!(
        store
            .finish_artifact("links", stage, &serde_json::json!({}))
            .is_err()
    );
    assert!(std::fs::read_dir(outside.path()).unwrap().next().is_none());
    empty_staging(folder.path(), "links");
}

#[test]
fn terminal_status_failure_rolls_back_the_new_manifest_and_original_object() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "status-failure");
    let stage = ready(&store, &owner, "status-failure", b"complete original");
    let job = folder.path().join("status-failure");
    let status = std::fs::read(job.join("status.json")).unwrap();
    // Deterministic fault at the existing status writer, after the object and
    // new result manifest have been published under the metadata transaction.
    std::fs::create_dir(job.join("status.json.tmp")).unwrap();
    assert!(
        store
            .finish_artifact(
                "status-failure",
                stage,
                &serde_json::json!({"verified":true})
            )
            .is_err()
    );
    assert_eq!(std::fs::read(job.join("status.json")).unwrap(), status);
    assert!(!job.join("result.json").exists());
    assert!(!job.join("objects").exists());
    assert!(job.join("status.json.tmp").is_dir());
    empty_staging(folder.path(), "status-failure");
}

#[test]
fn sealed_inline_publication_rewinds_and_preserves_exact_legacy_encoding_without_object() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "inline");
    let bytes = b"complete original";
    let mut sealed = ready(&store, &owner, "inline", bytes);
    for _ in 0..2 {
        let mut copy = Vec::new();
        sealed.reader().unwrap().read_to_end(&mut copy).unwrap();
        assert_eq!(copy, bytes);
    }
    let result = serde_json::json!({"field_json":String::from_utf8(bytes.to_vec()).unwrap()});
    let done = store
        .finish_inline_artifact("inline", sealed, &result)
        .unwrap();
    assert_eq!(done.state, JobState::Completed);
    let encoded = std::fs::read(folder.path().join("inline/result.json")).unwrap();
    assert_eq!(encoded, serde_json::to_vec_pretty(&result).unwrap());
    assert!(!folder.path().join("inline/objects").exists());
    empty_staging(folder.path(), "inline");
    assert_eq!(store.request_cancel("inline").unwrap(), done);
    assert_eq!(
        std::fs::read(folder.path().join("inline/result.json")).unwrap(),
        encoded
    );
}

#[test]
fn inline_budget_failure_and_prior_cancellation_drop_private_originals_without_completion() {
    use sonium_speaker_contract::report_bundle::MAX_REPORT_RESULT_BYTES;
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    let oversized = serde_json::json!({"field_json":"x".repeat(MAX_REPORT_RESULT_BYTES)});
    for cancel in [false, true] {
        let id = if cancel {
            "cancel-inline"
        } else {
            "oversize-inline"
        };
        running(&store, id);
        let original = ready(&store, &owner, id, b"full original");
        if cancel {
            store.request_cancel(id).unwrap();
        }
        let outcome = store.finish_inline_artifact(id, original, &oversized);
        if cancel {
            assert_eq!(outcome.unwrap().state, JobState::Cancelled);
            let marker: serde_json::Value = serde_json::from_slice(
                &std::fs::read(folder.path().join(id).join("result.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                marker,
                serde_json::json!({"cancelled":true,"diagnostic_only":true})
            );
        } else {
            assert!(outcome.is_err());
            assert_eq!(store.load(id).unwrap().state, JobState::Running);
            assert!(!folder.path().join(id).join("result.json").exists());
        }
        assert!(!folder.path().join(id).join("objects").exists());
        empty_staging(folder.path(), id);
    }
}

#[test]
fn inline_finish_refuses_foreign_identity_and_rolls_back_after_terminal_status_failure() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "first");
    running(&store, "other");
    let value = serde_json::json!({"original":"data"});
    assert!(
        store
            .finish_inline_artifact("other", ready(&store, &owner, "first", b"data"), &value)
            .is_err()
    );
    assert!(!folder.path().join("other/result.json").exists());
    empty_staging(folder.path(), "first");
    let foreign = tempfile::tempdir().unwrap();
    let other = JobStore::open(foreign.path()).unwrap();
    assert!(
        other
            .finish_inline_artifact("first", ready(&store, &owner, "first", b"data"), &value)
            .is_err()
    );
    let original = ready(&store, &owner, "first", b"data");
    std::fs::create_dir(folder.path().join("first/status.json.tmp")).unwrap();
    assert!(
        store
            .finish_inline_artifact("first", original, &value)
            .is_err()
    );
    assert!(!folder.path().join("first/result.json").exists());
    assert_eq!(store.load("first").unwrap().state, JobState::Running);
    empty_staging(folder.path(), "first");
}

#[test]
fn retained_failed_stage_publishes_originals_without_completion() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "failed-stage");
    let stage = ready(
        &store,
        &owner,
        "failed-stage",
        b"completed spatial originals",
    );
    let identity = stage.identity().clone();
    let payload = serde_json::json!({"diagnostic_only":true,"error":"later scalar refusal","original":identity});
    let record = store
        .finish_failed_artifact("failed-stage", stage, &payload)
        .unwrap();
    assert_eq!(record.state, JobState::Failed);
    assert_eq!(
        std::fs::read(
            folder
                .path()
                .join("failed-stage/objects")
                .join(identity.sha256)
        )
        .unwrap(),
        b"completed spatial originals"
    );
    assert_eq!(
        std::fs::read(folder.path().join("failed-stage/result.json")).unwrap(),
        serde_json::to_vec(&payload).unwrap()
    );
    assert_eq!(
        store.request_cancel("failed-stage").unwrap().state,
        JobState::Failed
    );
    empty_staging(folder.path(), "failed-stage");
}

#[test]
fn cancelled_failed_stage_discards_its_object_and_preserves_cancelled_state() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "cancel-stage");
    let stage = ready(&store, &owner, "cancel-stage", b"completed stage");
    store.request_cancel("cancel-stage").unwrap();
    let payload = serde_json::json!({"diagnostic_only":true,"error":"later refusal"});
    assert_eq!(
        store
            .finish_failed_artifact("cancel-stage", stage, &payload)
            .unwrap()
            .state,
        JobState::Cancelled
    );
    assert!(!folder.path().join("cancel-stage/objects").exists());
    let result: serde_json::Value = serde_json::from_slice(
        &std::fs::read(folder.path().join("cancel-stage/result.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        result,
        serde_json::json!({"diagnostic_only":true,"cancelled":true})
    );
    empty_staging(folder.path(), "cancel-stage");
}

#[test]
fn failed_stage_refuses_promotion_foreign_job_and_oversized_metadata() {
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "stage-a");
    running(&store, "stage-b");
    for payload in [
        serde_json::json!({"diagnostic_only":false,"error":"refusal"}),
        serde_json::json!({"diagnostic_only":true,"error":" "}),
        serde_json::json!({"diagnostic_only":true,"error":"refusal","oversize":"x".repeat(4*1024*1024)}),
    ] {
        assert!(
            store
                .finish_failed_artifact(
                    "stage-a",
                    ready(&store, &owner, "stage-a", b"stage"),
                    &payload
                )
                .is_err()
        );
        assert_eq!(store.load("stage-a").unwrap().state, JobState::Running);
        assert!(!folder.path().join("stage-a/result.json").exists());
        assert!(!folder.path().join("stage-a/objects").exists());
        empty_staging(folder.path(), "stage-a");
    }
    let payload = serde_json::json!({"diagnostic_only":true,"error":"refusal"});
    assert!(
        store
            .finish_failed_artifact(
                "stage-b",
                ready(&store, &owner, "stage-a", b"stage"),
                &payload
            )
            .is_err()
    );
    assert!(!folder.path().join("stage-b/result.json").exists());
    empty_staging(folder.path(), "stage-a");
}
