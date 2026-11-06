//! Original worker results retain every byte and declared project setting.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{document::StudyInputs, driver_lab_archive::DriverLabArchive};

fn baseline() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/migration/driver-lab-original-baseline")
}

#[test]
fn nine_original_results_preserve_all_fields_and_derive_only_declared_settings() {
    let mut count = 0;
    for entry in std::fs::read_dir(baseline()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if !name.ends_with("-result.json") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let expected: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let archive = DriverLabArchive::from_original(raw.clone()).unwrap();
        assert_eq!(archive.original_result_json, raw);
        assert_eq!(
            serde_json::to_value(archive.result().unwrap()).unwrap(),
            expected
        );
        let project =
            std::fs::read_to_string(baseline().join(name.replace("-result.json", "-project.json")))
                .unwrap();
        let original_project = sonium_speaker_contract::driver_lab::read(&project).unwrap();
        let document = archive.document().unwrap();
        let Some(StudyInputs::DriverLab { project }) = &document.studies[0].inputs else {
            panic!("driver settings missing");
        };
        assert_eq!(project, &original_project);
        assert!(
            document.product.drivers.is_empty()
                && document.product.chambers.is_empty()
                && document.product.ports.is_empty()
        );
        assert_eq!(document.imports.last().unwrap().original_json, raw);
        let reopened: DriverLabArchive =
            serde_json::from_str(&serde_json::to_string(&archive).unwrap()).unwrap();
        assert_eq!(reopened.original_result_json, raw);
        reopened.result().unwrap();
        count += 1;
    }
    assert_eq!(count, 9);
}

#[test]
fn changed_archive_identity_and_invalid_declared_or_display_data_are_rejected() {
    let raw = std::fs::read_to_string(baseline().join("driver-result.json")).unwrap();
    let archive = DriverLabArchive::from_original(raw.clone()).unwrap();
    let duplicate = raw.replacen(
        "\"schema_version\":1",
        "\"schema_version\":1,\"schema_version\":1",
        1,
    );
    assert!(
        duplicate != raw,
        "duplicate-field fixture must change the source"
    );
    assert!(DriverLabArchive::from_original(duplicate).is_err());
    let mut changed = archive.clone();
    changed.result_sha256 = "a".repeat(64);
    assert!(changed.result().is_err());
    let mut changed = archive.clone();
    changed.schema_version = 2;
    assert!(changed.result().is_err());
    let mut changed = archive;
    changed.original_result_json.push('\n');
    assert!(changed.result().is_err());
    for mutation in ["unknown", "project", "curve", "mesh"] {
        let mut value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        match mutation {
            "unknown" => value["unsupported_physics"] = true.into(),
            "project" => {
                value["project"]["parameters"]
                    .as_object_mut()
                    .unwrap()
                    .remove("bl");
            }
            "curve" => value["curves"][0]["x"][1] = value["curves"][0]["x"][0].clone(),
            _ => value["surfaces"][0]["mesh"]["triangles"][0][0] = 9999999.into(),
        }
        assert!(
            DriverLabArchive::from_original(serde_json::to_string(&value).unwrap()).is_err(),
            "{mutation}"
        );
    }
}
