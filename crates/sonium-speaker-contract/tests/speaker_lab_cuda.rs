//! Capability-gated Speaker Lab CUDA admission at the contract layer.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::ProjectDocument,
    job::{WorkerCapabilities, WorkerKind},
};

fn source(backend: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../apps/speaker-demo/validation/linear-project.json");
    let raw = std::fs::read_to_string(path).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    value["backend"] = serde_json::json!(backend);
    value.to_string()
}

#[test]
fn cuda_routes_to_product_but_admission_requires_cuda_capability() {
    let document = ProjectDocument::decode(&source("cuda")).unwrap();
    assert_eq!(
        document.execution_worker("speaker-lab-ab").unwrap(),
        WorkerKind::Product
    );
    assert!(document.requires_cuda("speaker-lab-ab").unwrap());

    let cpu_only = WorkerCapabilities::native(WorkerKind::Product);
    let error = document
        .check_capabilities("speaker-lab-ab", &cpu_only)
        .unwrap_err();
    assert!(error.message.contains("without fallback"), "{error}");

    let mut cuda_capable = cpu_only.clone();
    cuda_capable.supports_cuda = true;
    assert_eq!(
        document
            .check_capabilities("speaker-lab-ab", &cuda_capable)
            .unwrap(),
        WorkerKind::Product
    );

    // A CUDA flag on the wrong worker role never admits the study.
    let mut wrong_role = WorkerCapabilities::native(WorkerKind::Modeling);
    wrong_role.supports_cuda = true;
    assert!(
        document
            .check_capabilities("speaker-lab-ab", &wrong_role)
            .is_err()
    );
}

#[test]
fn cpu_speaker_lab_needs_no_cuda_capability() {
    let document = ProjectDocument::decode(&source("cpu")).unwrap();
    assert!(!document.requires_cuda("speaker-lab-ab").unwrap());
    let cpu_only = WorkerCapabilities::native(WorkerKind::Product);
    assert_eq!(
        document
            .check_capabilities("speaker-lab-ab", &cpu_only)
            .unwrap(),
        WorkerKind::Product
    );
}

#[test]
fn capabilities_without_supports_cuda_field_default_to_false() {
    let capabilities: WorkerCapabilities = serde_json::from_str(
        r#"{"protocol_version":2,"worker":"product","supports_supervision":false,"supports_cancellation":true}"#,
    )
    .unwrap();
    assert!(!capabilities.supports_cuda);
    assert_eq!(capabilities.worker, WorkerKind::Product);
}
