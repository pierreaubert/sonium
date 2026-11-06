//! Canonical motor adapter, exact original fields and source-bound worker results.

// Rust guideline compliant 2026-10-09
#[path = "../examples/support/motor_field.rs"]
mod source;
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::motor_field::execute;
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::motor_field as wire;

fn original_document() -> ProjectDocument {
    let mut doc = source::document().unwrap();
    let input: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/motor-field-input.json")).unwrap();
    let mut g = input["geometry"].clone();
    let outer_radius_m = g
        .as_object_mut()
        .unwrap()
        .remove("outer_radius_m")
        .unwrap()
        .as_f64()
        .unwrap();
    let axial_domain_m =
        serde_json::from_value(g.as_object_mut().unwrap().remove("axial_domain_m").unwrap())
            .unwrap();
    doc.product.motors[0].geometry = serde_json::from_value(g).unwrap();
    doc.product.motors[0].materials = serde_json::from_value(input["materials"].clone()).unwrap();
    let Some(StudyInputs::MotorField { study }) = &mut doc.studies[1].inputs else {
        panic!()
    };
    study.domain = wire::Domain {
        outer_radius_m,
        axial_domain_m,
    };
    study.resolution = serde_json::from_value(input["resolution"].clone()).unwrap();
    study.config = serde_json::from_value(input["config"].clone()).unwrap();
    doc.validate().unwrap();
    doc
}
#[test]
fn one_physical_motor_supports_explicit_constitutive_comparison_and_exact_grid_review() {
    let doc = source::document().unwrap();
    let linear = execute(&doc, "motor-linear").unwrap();
    let bh = execute(&doc, "motor-bh").unwrap();
    linear.validate_binding().unwrap();
    bh.validate_binding().unwrap();
    assert_eq!(linear.motor, bh.motor);
    assert_ne!(linear.source_sha256, bh.source_sha256);
    assert_eq!(linear.mesh_nodes, bh.mesh_nodes);
    assert_ne!(linear.parameters, bh.parameters);
    for result in [&linear, &bh] {
        assert!(result.field_view_error.is_none());
        let sampled = result
            .field_view
            .as_ref()
            .expect("worker prepares original field samples");
        assert_eq!(sampled.original_field_sha256, result.field_sha256);
        assert_eq!(
            &sonium_speaker_contract::motor_field_view::from_result(result).unwrap(),
            sampled
        );
        let estimate = result.study.estimate(&result.motor).unwrap();
        assert_eq!(estimate.nodes, result.mesh_nodes);
        let raw: serde_json::Value = serde_json::from_str(&result.field_json).unwrap();
        assert_eq!(
            raw["positions_rz_m"].as_array().unwrap().len(),
            estimate.nodes
        );
        assert_eq!(
            raw["triangles"].as_array().unwrap().len(),
            estimate.triangles
        );
        assert!(raw.get("initialization").is_some());
        assert_eq!(
            raw["initialization"]["positions_rz_m"]
                .as_array()
                .unwrap()
                .len(),
            estimate.initialization.unwrap().nodes
        );
    }
    let raw: serde_json::Value = serde_json::from_str(&linear.field_json).unwrap();
    assert!(raw["materials"].as_array().unwrap().is_empty());
    assert!(!linear.motor.materials.is_empty());
}
#[test]
fn lowering_reproduces_every_original_coarse_field_value_without_fitting() {
    let doc = original_document();
    let result = execute(&doc, "motor-bh").unwrap();
    let actual: serde_json::Value = serde_json::from_str(&result.field_json).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/motor-field-original.json")).unwrap();
    assert_eq!(actual, reference["field"]);
    assert_eq!(result.mesh_nodes, 759);
}
#[test]
fn original_byte_changes_forged_domain_scalar_summary_and_stale_source_are_refused() {
    let doc = original_document();
    let original = execute(&doc, "motor-bh").unwrap();
    let mut changed = original.clone();
    changed.field_json.push(' ');
    assert!(changed.validate_binding().is_err());
    let mut changed = original.clone();
    changed.parameters.lorentz_force_factor_tm[0] *= 1.01;
    assert!(changed.validate_binding().is_err());
    let mut changed = original.clone();
    changed.study.bias_current_a[0] = 0.5;
    assert!(changed.validate_binding().is_err());
    let mut changed = original.clone();
    let mut raw: serde_json::Value = serde_json::from_str(&changed.field_json).unwrap();
    raw["geometry"]["outer_radius_m"] = serde_json::json!(0.13);
    changed.field_json = serde_json::to_string(&raw).unwrap();
    changed.field_sha256 = format!("{:x}", Sha256::digest(changed.field_json.as_bytes()));
    assert!(changed.validate_binding().is_err());
    let mut disabled = doc;
    disabled.studies[1].study.enabled = false;
    assert!(execute(&disabled, "motor-bh").is_err());
}

#[test]
fn durable_modeling_worker_runs_canonical_motor_and_reuses_the_exact_completed_job() {
    use sonium_sim_speaker_modeling::job_service::{JobRecord, JobState, JobStore};
    use std::process::Command;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("jobs");
    let project = directory.path().join("project.json");
    let doc = original_document();
    let bytes = serde_json::to_vec_pretty(&doc).unwrap();
    std::fs::write(&project, &bytes).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_workbench-worker"));
    command
        .arg("--jobs-root")
        .arg(&root)
        .args(["run", "--project"])
        .arg(&project)
        .args(["--study", "motor-bh", "--job-id", "motor-field-test"]);
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let record: JobRecord = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(record.state, JobState::Completed);
    assert_eq!(record.input_hash, format!("{:x}", Sha256::digest(&bytes)));
    let original = std::fs::read(root.join("motor-field-test/result.json")).unwrap();
    let result: wire::ResultData = serde_json::from_slice(&original).unwrap();
    result.validate_binding().unwrap();
    assert_eq!(result.motor, doc.product.motors[0]);
    assert_eq!(result.actual_backend, "cpu");
    assert_eq!(result.precision, "f64");
    assert_eq!(result.mesh_nodes, 759);
    let repeated = command.output().unwrap();
    assert!(repeated.status.success());
    let repeated: JobRecord = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(repeated, record);
    assert_eq!(
        std::fs::read(root.join("motor-field-test/result.json")).unwrap(),
        original
    );
    assert_eq!(
        JobStore::open(root)
            .unwrap()
            .load("motor-field-test")
            .unwrap()
            .state,
        JobState::Completed
    );
}

#[test]
fn extension_annotation_survives_execution_without_changing_original_field_physics() {
    let annotated = source::document().unwrap();
    assert!(
        annotated.product.motors[0]
            .materials
            .iter()
            .all(|m| m.assumed_extension_from_b_t == Some(2.2))
    );
    let mut unknown = annotated.clone();
    for material in &mut unknown.product.motors[0].materials {
        material.assumed_extension_from_b_t = None;
    }
    let declared = execute(&annotated, "motor-bh").unwrap();
    let legacy = execute(&unknown, "motor-bh").unwrap();
    declared.validate_binding().unwrap();
    legacy.validate_binding().unwrap();
    assert_ne!(declared.source_sha256, legacy.source_sha256);
    assert_eq!(declared.motor, annotated.product.motors[0]);
    assert_eq!(declared.field_json, legacy.field_json);
    assert_eq!(declared.field_sha256, legacy.field_sha256);
    assert_eq!(declared.parameters, legacy.parameters);
    let raw: serde_json::Value = serde_json::from_str(&declared.field_json).unwrap();
    assert!(
        raw["materials"]
            .as_array()
            .unwrap()
            .iter()
            .all(|m| m.get("assumed_extension_from_b_t").is_none())
    );
}

#[test]
fn streamed_original_production_preserves_exact_fields_metadata_and_legacy_results() {
    let doc = original_document();
    let baseline = execute(&doc, "motor-bh").unwrap();
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let mut external = sonium_sim_speaker_modeling::motor_field::execute_to_writer(
        &doc,
        "motor-bh",
        file.as_file_mut(),
    )
    .unwrap();
    file.as_file().sync_all().unwrap();
    external
        .validate_with(|_| std::fs::File::open(file.path()).map_err(|e| e.to_string()))
        .unwrap();
    assert_eq!(
        std::fs::read(file.path()).unwrap(),
        baseline.field_json.as_bytes()
    );
    assert_eq!(external.field_bytes, baseline.field_json.len() as u64);
    assert_eq!(external.metadata.field_sha256, baseline.field_sha256);
    // Elapsed time is measured independently for each actual extraction.
    assert!(external.metadata.elapsed_s.is_finite() && external.metadata.elapsed_s >= 0.);
    external.metadata.elapsed_s = baseline.elapsed_s;
    assert_eq!(external.metadata, baseline.metadata());
    assert_eq!(
        wire::ResultData::from_original(external.metadata, baseline.field_json.clone()).unwrap(),
        baseline
    );
}

#[test]
fn actual_worker_external_field_job_preserves_originals_and_reconnects_without_rewriting() {
    use sonium_sim_speaker_modeling::job_service::{JobState, JobStore};
    use sonium_speaker_contract::motor_field_artifact::{Artifact, MAX_MANIFEST_BYTES};
    use std::process::Command;
    let temporary = tempfile::tempdir().unwrap();
    let capture = if let Some(path) = std::env::var_os("SONIUM_EXTERNAL_MOTOR_JOB_CAPTURE") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir(&path).unwrap();
        path
    } else {
        temporary.path().to_owned()
    };
    let document = source::document().unwrap();
    let input = serde_json::to_vec_pretty(&document).unwrap();
    let path = capture.join("project.json");
    std::fs::write(&path, &input).unwrap();
    let root = capture.join("jobs");
    let mut command = Command::new(env!("CARGO_BIN_EXE_workbench-worker"));
    command
        .arg("--jobs-root")
        .arg(&root)
        .args(["run", "--project"])
        .arg(&path)
        .args([
            "--study",
            "motor-bh",
            "--job-id",
            "external-motor",
            "--external-field",
        ]);
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    std::fs::write(capture.join("worker.stdout"), &result.stdout).unwrap();
    std::fs::write(capture.join("worker.stderr"), &result.stderr).unwrap();
    let record: sonium_sim_speaker_modeling::job_service::JobRecord =
        serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(record.state, JobState::Completed);
    assert_eq!(record.input_hash, format!("{:x}", Sha256::digest(&input)));
    let job = root.join("external-motor");
    let saved = std::fs::read(job.join("result.json")).unwrap();
    assert!(saved.len() < MAX_MANIFEST_BYTES);
    let artifact = Artifact::decode(&saved).unwrap();
    artifact
        .validate_with(|id| {
            std::fs::File::open(job.join("objects").join(id)).map_err(|e| e.to_string())
        })
        .unwrap();
    let original = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/canonical-motor-worker-v1/bh.original-field.json",
    ))
    .unwrap();
    let object = job.join("objects").join(&artifact.metadata.field_sha256);
    assert_eq!(std::fs::read(&object).unwrap(), original);
    let repeated = command.output().unwrap();
    assert!(repeated.status.success());
    assert_eq!(
        serde_json::from_slice::<sonium_sim_speaker_modeling::job_service::JobRecord>(
            &repeated.stdout
        )
        .unwrap(),
        record
    );
    assert_eq!(std::fs::read(job.join("result.json")).unwrap(), saved);
    let store = JobStore::open(&root).unwrap();
    assert_eq!(store.request_cancel("external-motor").unwrap(), record);
    assert_eq!(std::fs::read(&object).unwrap(), original);
    assert!(
        std::fs::read_dir(job.join(".artifact-staging"))
            .unwrap()
            .next()
            .is_none()
    );
    let receipt = serde_json::json!({"input_sha256":record.input_hash,"field_sha256":artifact.metadata.field_sha256,
        "field_bytes":artifact.field_bytes,"manifest_bytes":saved.len(),"reconnect_unchanged":true,"completed_cancel_preserved":true,
        "scope":"Actual direct modeling worker external-field job and storage lifecycle. No supervised/native external-field consumer or large canonical solve qualification."});
    std::fs::write(
        capture.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}

#[test]
fn staged_motor_job_refuses_wrong_source_then_cancellation_discards_actual_originals() {
    use sonium_sim_speaker_modeling::{
        job_service::{JobState, JobStore},
        motor_field::execute_staged,
    };
    let folder = tempfile::tempdir().unwrap();
    let store = JobStore::open(folder.path()).unwrap();
    let owner = store.execution_lease().unwrap();
    let document = source::document().unwrap();
    let input = serde_json::to_vec_pretty(&document).unwrap();
    store.submit("motor", "p", "motor-bh", &input).unwrap();
    store.start_queued("motor").unwrap();
    let mut wrong = document.clone();
    wrong.name.push_str(" changed");
    assert!(execute_staged(&store, &owner, "motor", &wrong, "motor-bh").is_err());
    assert!(!folder.path().join("motor/.artifact-staging").exists());
    assert!(execute_staged(&store, &owner, "motor", &document, "motor-linear").is_err());
    let (ready, artifact) = execute_staged(&store, &owner, "motor", &document, "motor-bh").unwrap();
    store.request_cancel("motor").unwrap();
    assert_eq!(
        store
            .finish_artifact("motor", ready, &serde_json::to_value(artifact).unwrap())
            .unwrap()
            .state,
        JobState::Cancelled
    );
    assert!(!folder.path().join("motor/objects").exists());
    assert!(
        std::fs::read_dir(folder.path().join("motor/.artifact-staging"))
            .unwrap()
            .next()
            .is_none()
    );
    let result: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.path().join("motor/result.json")).unwrap())
            .unwrap();
    assert_eq!(result["diagnostic_only"], true);
    assert_eq!(result["cancelled"], true);
}
