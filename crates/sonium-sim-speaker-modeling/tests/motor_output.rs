//! Automatic storage choices preserve complete originals and lifecycle semantics.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::{
    job_service::{JobState, JobStore},
    motor_field::prepare_output,
};
use sonium_speaker_contract::{
    motor_field::ResultData,
    motor_field_artifact::{Artifact, FieldWriter},
    report_bundle::MAX_REPORT_RESULT_BYTES,
};
use std::{
    io::{Read, Write},
    path::Path,
};

fn fixture() -> ResultData {
    serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../reference/speaker/validation/motor-cohort-worker-v1/0.result.json"),
        )
        .unwrap(),
    )
    .unwrap()
}
fn running(store: &JobStore, id: &str) {
    let input = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../reference/speaker/validation/motor-cohort-worker-v1/0.input.json"),
    )
    .unwrap();
    let document = sonium_speaker_contract::document::ProjectDocument::decode(
        std::str::from_utf8(&input).unwrap(),
    )
    .unwrap();
    store
        .submit(id, &document.name, "motor-bh", &input)
        .unwrap();
    assert!(store.start_queued(id).unwrap());
}

#[test]
fn actual_small_original_selects_exact_legacy_envelope_and_forced_external_remains_explicit() {
    let result = fixture();
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    for external in [false, true] {
        let id = if external { "forced" } else { "automatic" };
        running(&store, id);
        let mut stage = store.stage_artifact(&owner, id).unwrap();
        stage
            .writer()
            .write_all(result.field_json.as_bytes())
            .unwrap();
        let ready = stage
            .seal(&result.field_sha256, result.field_json.len() as u64)
            .unwrap();
        let artifact = Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap();
        let prepared = prepare_output(ready, artifact, external).unwrap();
        assert_eq!(prepared.is_external(), external);
        if !external {
            assert_eq!(
                prepared.inline_bytes(),
                Some(
                    serde_json::to_vec_pretty(&serde_json::to_value(&result).unwrap())
                        .unwrap()
                        .len() as u64
                )
            );
        }
        assert_eq!(
            prepared.finish(&store, id).unwrap().state,
            JobState::Completed
        );
        let bytes = std::fs::read(folder.path().join(id).join("result.json")).unwrap();
        if !external {
            assert_eq!(
                bytes,
                serde_json::to_vec_pretty(&serde_json::to_value(&result).unwrap()).unwrap()
            );
        } else {
            assert_eq!(
                Artifact::decode(&bytes).unwrap().metadata,
                result.metadata()
            );
        }
        assert_eq!(folder.path().join(id).join("objects").exists(), external);
        assert!(
            std::fs::read_dir(folder.path().join(id).join(".artifact-staging"))
                .unwrap()
                .next()
                .is_none()
        );
    }
}

#[test]
fn over_budget_synthetic_whitespace_transport_selects_external_without_inline_field_allocation() {
    let result = fixture();
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    let id = "synthetic-over-budget";
    running(&store, id);
    let mut stage = store.stage_artifact(&owner, id).unwrap();
    let mut writer = FieldWriter::new(stage.writer());
    writer.write_all(result.field_json.as_bytes()).unwrap();
    // Deliberate transport padding after valid JSON, not a larger mesh/FEM solve.
    let padding = [b' '; 65536];
    for _ in 0..MAX_REPORT_RESULT_BYTES / padding.len() {
        writer.write_all(&padding).unwrap();
    }
    let (_, hash, count) = writer.finish().unwrap();
    let mut metadata = result.metadata();
    metadata.field_sha256 = hash.clone();
    metadata.field_view.as_mut().unwrap().original_field_sha256 = hash.clone();
    let artifact = Artifact::new(metadata, count).unwrap();
    let ready = stage.seal(&hash, count).unwrap();
    let prepared = prepare_output(ready, artifact, false).unwrap();
    assert!(prepared.is_external());
    assert!(prepared.inline_bytes().unwrap() > MAX_REPORT_RESULT_BYTES as u64);
    assert_eq!(
        prepared.finish(&store, id).unwrap().state,
        JobState::Completed
    );
    let job = folder.path().join(id);
    let artifact = Artifact::decode(&std::fs::read(job.join("result.json")).unwrap()).unwrap();
    artifact
        .validate_with(|h| {
            std::fs::File::open(job.join("objects").join(h)).map_err(|e| e.to_string())
        })
        .unwrap();
    let mut original = std::fs::File::open(job.join("objects").join(&hash)).unwrap();
    let mut prefix = vec![0; result.field_json.len()];
    original.read_exact(&mut prefix).unwrap();
    assert_eq!(prefix, result.field_json.as_bytes());
    let mut retained = 0;
    let mut chunk = [0; 65536];
    loop {
        let n = original.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        assert!(chunk[..n].iter().all(|b| *b == b' '));
        retained += n;
    }
    assert_eq!(retained, MAX_REPORT_RESULT_BYTES);
}

#[test]
fn automatic_preparation_retains_execution_ownership_until_cancellation_commits() {
    let result = fixture();
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    running(&store, "cancel");
    let mut stage = store.stage_artifact(&owner, "cancel").unwrap();
    stage
        .writer()
        .write_all(result.field_json.as_bytes())
        .unwrap();
    let ready = stage
        .seal(&result.field_sha256, result.field_json.len() as u64)
        .unwrap();
    let prepared = prepare_output(
        ready,
        Artifact::new(result.metadata(), result.field_json.len() as u64).unwrap(),
        false,
    )
    .unwrap();
    store.request_cancel("cancel").unwrap();
    assert_eq!(
        prepared.finish(&store, "cancel").unwrap().state,
        JobState::Cancelled
    );
    assert!(!folder.path().join("cancel/objects").exists());
    assert!(
        std::fs::read_dir(folder.path().join("cancel/.artifact-staging"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn actual_supervised_motor_uses_automatic_small_result_and_stops_cleanly() {
    use sonium_sim_speaker_modeling::job_supervisor::{
        LocalSupervisor, SupervisorConfig, request_service_stop, service_status,
    };
    use std::{
        path::PathBuf,
        time::{Duration, Instant},
    };
    let temp = tempfile::tempdir().unwrap();
    let capture = std::env::var_os("SONIUM_AUTO_MOTOR_CAPTURE").map(PathBuf::from);
    let parent = if let Some(path) = &capture {
        assert!(path.is_absolute() && !path.exists());
        std::fs::create_dir(path).unwrap();
        path.clone()
    } else {
        temp.path().to_owned()
    };
    let root = parent.join("jobs");
    let store = JobStore::open(&root).unwrap();
    let input = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../reference/speaker/validation/motor-job-artifact-v1/project.json"),
    )
    .unwrap();
    let document = sonium_speaker_contract::document::ProjectDocument::decode(
        std::str::from_utf8(&input).unwrap(),
    )
    .unwrap();
    let id = "supervised-auto-motor";
    store
        .submit(id, &document.name, "motor-bh", &input)
        .unwrap();
    let config = SupervisorConfig {
        modeling_worker: PathBuf::from(env!("CARGO_BIN_EXE_workbench-worker")),
        product_worker: parent.join("unused-product-worker"),
        idle_timeout: None,
    };
    let mut supervisor = LocalSupervisor::start(store.clone(), config).unwrap();
    let began = Instant::now();
    loop {
        supervisor.tick().unwrap();
        let record = store.load(id).unwrap();
        if record.state.is_terminal() {
            assert_eq!(record.state, JobState::Completed);
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(30),
            "Actual supervised motor did not finish"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    request_service_stop(&store).unwrap();
    while supervisor.tick().unwrap().running {
        assert!(
            began.elapsed() < Duration::from_secs(30),
            "Actual supervisor did not stop"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(supervisor);
    assert!(!service_status(&store).unwrap().running);
    let job = root.join(id);
    let encoded = std::fs::read(job.join("result.json")).unwrap();
    let result: ResultData = serde_json::from_slice(&encoded).unwrap();
    result.validate_binding().unwrap();
    assert_eq!(
        encoded,
        serde_json::to_vec_pretty(&serde_json::to_value(&result).unwrap()).unwrap()
    );
    assert_eq!(result.field_json, fixture().field_json);
    assert!(!job.join("objects").exists());
    assert!(
        std::fs::read_dir(job.join(".artifact-staging"))
            .unwrap()
            .next()
            .is_none()
    );
    let record = store.load(id).unwrap();
    assert_eq!(store.request_cancel(id).unwrap(), record);
    if capture.is_some() {
        let receipt = serde_json::json!({"job_id":id,"actual_supervised_default_policy":true,"selected":"legacy_inline",
            "encoded_result_bytes":encoded.len(),"original_field_bytes":result.field_json.len(),
            "original_field_sha256":result.field_sha256,"private_staging_empty":true,"unused_external_object_published":false,
            "service_stopped":true,"large_canonical_fem_solve":false});
        std::fs::write(
            parent.join("receipt.json"),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();
    }
}
