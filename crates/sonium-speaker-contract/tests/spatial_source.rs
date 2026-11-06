//! Canonical degree/force controls preserve legacy bytes and bind explicit intent.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    spatial_source::Policy,
    studio_whole::{Request, controls::Controls},
};
use std::collections::BTreeMap;

fn request() -> Request {
    Request {schema_version:1,config_source_path:"/retained/studio.json".into(),
        source_json:r#"{"schema_version":1,"name":"explicit spatial source","study":"whole_speaker","execution":"local","whole_speaker":{"spatial_reference":true}}"#.into(),assets:BTreeMap::new()}
}

#[test]
fn omitted_policy_preserves_legacy_effective_controls_and_original_bytes() {
    let request = request();
    let controls = request.controls().unwrap();
    assert_eq!(controls.spatial_source, Policy::LegacyP1);
    let parsed =
        sonium_speaker_contract::studio_config::Config::parse(&request.source_json).unwrap();
    assert!(
        parsed.effective["whole_speaker"]
            .get("spatial_source")
            .is_none()
    );
    assert!(
        serde_json::to_value(&controls)
            .unwrap()
            .get("spatial_source")
            .is_none()
    );
    assert!(
        serde_json::to_value(request.settings().unwrap())
            .unwrap()
            .get("spatial_source")
            .is_none()
    );
    assert_eq!(
        request
            .with_controls(&controls, &request.source_json)
            .unwrap(),
        request
    );
    let old = serde_json::to_value(&controls).unwrap();
    let decoded: Controls = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), old);
}

#[test]
fn degree_and_force_policy_survive_request_document_round_trip_and_return_to_legacy() {
    let original = request();
    let original_hash = original.sha256().unwrap();
    for policy in [Policy::ConsistentP1, Policy::ConsistentP2] {
        let mut controls = original.controls().unwrap();
        controls.spatial_source = policy;
        let edited = original
            .with_controls(&controls, &original.source_json)
            .unwrap();
        assert_eq!(edited.settings().unwrap().spatial_source, policy);
        assert_ne!(edited.sha256().unwrap(), original_hash);
        let doc = sonium_speaker_contract::studio_whole::document(edited.clone()).unwrap();
        let encoded = serde_json::to_string(&doc).unwrap();
        let decoded = sonium_speaker_contract::document::ProjectDocument::decode(&encoded).unwrap();
        assert_eq!(doc, decoded);
        assert_eq!(
            policy.degree(),
            if policy == Policy::ConsistentP2 { 2 } else { 1 }
        );
        let restored = edited
            .with_controls(&original.controls().unwrap(), &original.source_json)
            .unwrap();
        assert_eq!(restored, original);
        assert_eq!(restored.sha256().unwrap(), original_hash);
    }
}

#[test]
fn unknown_policy_and_consistent_source_without_companion_are_refused() {
    let original = request();
    let mut controls = original.controls().unwrap();
    controls.spatial_reference = false;
    controls.spatial_source = Policy::ConsistentP2;
    assert!(
        original
            .with_controls(&controls, &original.source_json)
            .is_err()
    );
    for policy in [
        serde_json::json!("consistent_p3"),
        serde_json::json!(null),
        serde_json::json!(2),
        serde_json::json!({"degree":2}),
    ] {
        let mut value: serde_json::Value = serde_json::from_str(&original.source_json).unwrap();
        value["whole_speaker"]["spatial_source"] = policy;
        let mut invalid = original.clone();
        invalid.source_json = serde_json::to_string(&value).unwrap();
        assert!(invalid.settings().is_err());
    }
}

#[test]
fn legacy_spatial_report_omits_new_ownership_and_bounds_when_reserialized() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/interface-projection-qa-v1/package");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("whole-speaker-report.json")).unwrap())
            .unwrap();
    let report: sonium_speaker_contract::spatial_reference::Report =
        serde_json::from_value(raw["spatial_reference"].clone()).unwrap();
    assert!(report.source.is_none());
    assert!(report.points.iter().all(|p| p.continuous_peak.is_none()));
    assert_eq!(
        serde_json::to_value(report).unwrap(),
        raw["spatial_reference"]
    );
}
