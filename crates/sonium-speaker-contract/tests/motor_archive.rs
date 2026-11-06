//! Exact motor archive integrity and source-binding checks.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::motor_archive::{Archive, FORMAT};

fn fixture() -> Archive {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/canonical-motor-worker-v1");
    let input = std::fs::read_to_string(root.join("component.json")).unwrap();
    let raw = std::fs::read_to_string(root.join("jobs/field-bh/result.json")).unwrap();
    Archive {
        format: FORMAT.into(),
        schema_version: 1,
        job_id: "original-job".into(),
        study_id: "motor-bh".into(),
        input_sha256: format!("{:x}", Sha256::digest(input.as_bytes())),
        result_sha256: format!("{:x}", Sha256::digest(raw.as_bytes())),
        input_snapshot_json: input,
        result_json: raw,
    }
}

#[test]
fn archive_roundtrip_preserves_original_whitespace_fields_and_source() {
    let mut archive = fixture();
    archive.input_snapshot_json.push_str("\n \t\n");
    archive.input_sha256 = format!(
        "{:x}",
        Sha256::digest(archive.input_snapshot_json.as_bytes())
    );
    archive.result_json.push_str("\n \n");
    archive.result_sha256 = format!("{:x}", Sha256::digest(archive.result_json.as_bytes()));
    let (document, result) = archive.validate().unwrap();
    assert_eq!(document.product.motors[0], result.motor);
    let encoded = serde_json::to_vec_pretty(&archive).unwrap();
    let decoded: Archive = serde_json::from_slice(&encoded).unwrap();
    let (reopened, reopened_result) = decoded.validate().unwrap();
    assert_eq!(document, reopened);
    assert_eq!(result, reopened_result);
    assert_eq!(decoded.input_snapshot_json, archive.input_snapshot_json);
    assert_eq!(decoded.result_json, archive.result_json);
    assert!(result.field_json.contains("initialization"));
}

#[test]
fn archive_refuses_changed_bytes_wrong_identity_and_rehashed_mixed_study() {
    let mut archive = fixture();
    archive.result_json.push(' ');
    assert!(archive.validate().unwrap_err().contains("digest"));
    let mut archive = fixture();
    archive.study_id = "motor-linear".into();
    assert!(archive.validate().is_err());
    let mut archive = fixture();
    archive.job_id = "../job".into();
    assert!(archive.validate().is_err());
    let mut archive = fixture();
    archive.schema_version = 2;
    assert!(archive.validate().is_err());
    let mut archive = fixture();
    let mut input: serde_json::Value = serde_json::from_str(&archive.input_snapshot_json).unwrap();
    input["product"]["motors"][0]["provenance"] = "Changed material provenance".into();
    archive.input_snapshot_json = serde_json::to_string(&input).unwrap();
    archive.input_sha256 = format!(
        "{:x}",
        Sha256::digest(archive.input_snapshot_json.as_bytes())
    );
    assert!(archive.validate().is_err());
    let mut archive = fixture();
    let mut result: serde_json::Value = serde_json::from_str(&archive.result_json).unwrap();
    result["parameters"]["lorentz_force_factor_tm"][0] = 0.1.into();
    archive.result_json = serde_json::to_string(&result).unwrap();
    archive.result_sha256 = format!("{:x}", Sha256::digest(archive.result_json.as_bytes()));
    assert!(archive.validate().is_err());
}

#[test]
fn archive_refuses_unknown_schema_fields_and_disabled_source_study() {
    let archive = fixture();
    let mut value = serde_json::to_value(&archive).unwrap();
    value["qualified"] = true.into();
    assert!(serde_json::from_value::<Archive>(value).is_err());
    let mut archive = fixture();
    let mut document: serde_json::Value =
        serde_json::from_str(&archive.input_snapshot_json).unwrap();
    document["studies"][1]["study"]["enabled"] = false.into();
    archive.input_snapshot_json = serde_json::to_string(&document).unwrap();
    archive.input_sha256 = format!(
        "{:x}",
        Sha256::digest(archive.input_snapshot_json.as_bytes())
    );
    assert!(archive.validate().unwrap_err().contains("Enabled"));
}
