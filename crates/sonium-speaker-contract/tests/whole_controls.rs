//! Whole-speaker control edits retain origin evidence and reject unrelated changes.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::StudyInputs,
    studio_whole::{self, Request},
};

fn request() -> Request {
    Request {
        schema_version: 1,
        source_json: "{\"schema_version\":1,\"name\":\"Control edits\",\"study\":\"whole_speaker\",\"execution\":\"local\",\"whole_speaker\":{\"quick\":true},\"product_bem\":{\"frequency_points\":17}}\n".into(),
        config_source_path: "/original/studio.json".into(),
        assets: Default::default(),
    }
}

#[test]
fn edits_retain_omissions_inactive_settings_and_exact_original_on_revert() {
    let original = request();
    let controls = original.controls().unwrap();
    assert_eq!(
        original
            .with_controls(&controls, &original.source_json)
            .unwrap(),
        original
    );
    let mut changed = controls.clone();
    changed.frequencies_hz = vec![90., 180., 300.];
    changed.voltage_rms_v = 2.;
    changed.spatial_reference = true;
    let edited = original
        .with_controls(&changed, &original.source_json)
        .unwrap();
    let value: serde_json::Value = serde_json::from_str(&edited.source_json).unwrap();
    assert!(value["whole_speaker"].get("with_sector_3d").is_none());
    assert_eq!(value["product_bem"]["frequency_points"], 17);
    assert_eq!(edited.assets, original.assets);
    assert_eq!(edited.config_source_path, original.config_source_path);
    assert_ne!(edited.sha256().unwrap(), original.sha256().unwrap());
    assert_eq!(edited.controls().unwrap(), changed);
    assert_eq!(
        edited
            .with_controls(&controls, &original.source_json)
            .unwrap(),
        original
    );
    let mut document = studio_whole::document(original.clone()).unwrap();
    document.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited),
    });
    document.validate().unwrap();
    assert_eq!(document.imports[0].original_json, original.source_json);
}

#[test]
fn invalid_edits_are_atomic_and_nonfinite_optional_limits_cannot_be_disabled() {
    let request = request();
    let saved = request.clone();
    for change in 0..8 {
        let mut controls = request.controls().unwrap();
        match change {
            0 => controls.voltage_rms_v = -1.,
            1 => controls.frequencies_hz = vec![100., 90.],
            2 => controls.frequencies_hz.clear(),
            3 => controls.frequencies_hz = vec![100., 100.],
            4 => controls.minimum_impedance_ohm = Some(f64::NAN),
            5 => controls.maximum_excursion_m = Some(f64::INFINITY),
            6 => controls.maximum_excursion_m = Some(-0.01),
            _ => controls.frequencies_hz = vec![f64::NAN],
        }
        assert!(
            request
                .with_controls(&controls, &request.source_json)
                .is_err(),
            "{change}"
        );
        assert_eq!(request, saved);
    }
}

#[test]
fn unchanged_auxiliary_asset_bytes_remain_frozen_across_edits() {
    use sha2::{Digest, Sha256};
    let mut request = request();
    let mut source: serde_json::Value = serde_json::from_str(&request.source_json).unwrap();
    source["whole_speaker"]["port_noise_input_path"] = "/original/port.json".into();
    request.source_json = serde_json::to_string(&source).unwrap();
    request.assets.insert(
        "port_noise_input_path".into(),
        studio_whole::Asset {
            source_path: "/original/port.json".into(),
            source_json: "{}\n".into(),
            sha256: format!("{:x}", Sha256::digest(b"{}\n")),
        },
    );
    let mut controls = request.controls().unwrap();
    controls.voltage_rms_v = 1.7;
    let edited = request
        .with_controls(&controls, &request.source_json)
        .unwrap();
    assert_eq!(edited.assets, request.assets);
    assert_eq!(
        edited.settings().unwrap().port_noise_input_path,
        request.settings().unwrap().port_noise_input_path
    );
}

#[test]
fn edited_document_refuses_changes_outside_controls_and_missing_origin_evidence() {
    let request = request();
    let mut controls = request.controls().unwrap();
    controls.voltage_rms_v = 1.7;
    let edited = request
        .with_controls(&controls, &request.source_json)
        .unwrap();
    let mut document = studio_whole::document(request).unwrap();
    document.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited.clone()),
    });
    document.validate().unwrap();
    for pointer in [
        "/name",
        "/workspace_dir",
        "/product_bem/frequency_points",
        "/whole_speaker/large_signal",
    ] {
        let mut changed = edited.clone();
        let mut source: serde_json::Value = serde_json::from_str(&changed.source_json).unwrap();
        match pointer {
            "/name" => source["name"] = "changed".into(),
            "/workspace_dir" => source["workspace_dir"] = "changed".into(),
            "/product_bem/frequency_points" => {
                source["product_bem"]["frequency_points"] = 18.into()
            }
            _ => source["whole_speaker"]["large_signal"] = serde_json::json!({"frequency_hz":100.}),
        }
        changed.source_json = serde_json::to_string_pretty(&source).unwrap();
        let mut candidate = document.clone();
        candidate.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
            request: Box::new(changed),
        });
        assert!(candidate.validate().is_err(), "{pointer}");
    }
    document.imports.clear();
    assert!(document.validate().is_err());
}

#[test]
fn origin_validation_is_independent_of_json_key_order_and_whitespace() {
    fn reversed(value: &serde_json::Value) -> String {
        match value {
            serde_json::Value::Object(map) => format!(
                "{{{}}}",
                map.iter()
                    .rev()
                    .map(|(k, v)| format!(
                        "{} : {}",
                        serde_json::to_string(k).unwrap(),
                        reversed(v)
                    ))
                    .collect::<Vec<_>>()
                    .join(",\n")
            ),
            serde_json::Value::Array(items) => format!(
                "[{}]",
                items.iter().map(reversed).collect::<Vec<_>>().join(",")
            ),
            _ => value.to_string(),
        }
    }
    let original = request();
    let mut controls = original.controls().unwrap();
    controls.voltage_rms_v = 1.7;
    let mut edited = original
        .with_controls(&controls, &original.source_json)
        .unwrap();
    let value = serde_json::from_str(&edited.source_json).unwrap();
    edited.source_json = reversed(&value);
    let mut document = studio_whole::document(original.clone()).unwrap();
    document.studies[0].inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited.clone()),
    });
    document.validate().unwrap();
    assert_eq!(document.imports[0].original_json, original.source_json);
    assert_eq!(
        edited
            .with_controls(&controls, &original.source_json)
            .unwrap()
            .controls()
            .unwrap(),
        controls
    );
}

#[test]
fn completed_infeasible_native_cases_retain_originals_and_cannot_relabel_the_limits() {
    use sha2::{Digest, Sha256};
    use sonium_speaker_contract::document::ProjectDocument;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/whole-controls-qa-v1/native/jobs");
    let mut cases = 0;
    for item in std::fs::read_dir(root).unwrap() {
        let path = item.unwrap().path();
        if !path.is_dir()
            || !path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("run-")
        {
            continue;
        }
        let status: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("status.json")).unwrap()).unwrap();
        assert_eq!(status["state"], "completed");
        let document =
            ProjectDocument::decode(&std::fs::read_to_string(path.join("input.snapshot")).unwrap())
                .unwrap();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("result.json")).unwrap()).unwrap();
        let mut run = studio_whole::bind(&document, "studio-whole-speaker", raw).unwrap();
        let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
            panic!("whole request required")
        };
        let mut report = run.validate(request).unwrap();
        assert_eq!(report["operating_constraints"]["feasible"], false);
        assert!(
            report["operating_constraints"]["margins"][0]
                .as_f64()
                .unwrap()
                < -2.
        );
        assert_eq!(
            request.controls().unwrap().frequencies_hz,
            [100., 180., 250.]
        );
        run.copy_file(
            std::fs::File::open(path.join("objects").join(&run.object_sha256)).unwrap(),
            Some("frequency-response.csv"),
            std::io::sink(),
        )
        .unwrap();
        report["operating_constraints"]["feasible"] = true.into();
        let previous = run.report_json.len() as u64;
        run.report_json = serde_json::to_string_pretty(&report).unwrap();
        let member = run
            .files
            .iter_mut()
            .find(|f| f.name == "whole-speaker-report.json")
            .unwrap();
        member.bytes = run.report_json.len() as u64;
        member.sha256 = format!("{:x}", Sha256::digest(run.report_json.as_bytes()));
        run.object_bytes = run.object_bytes - previous + member.bytes;
        assert!(run.validate(request).unwrap_err().contains("limits"));
        cases += 1;
    }
    assert_eq!(cases, 2);
}
