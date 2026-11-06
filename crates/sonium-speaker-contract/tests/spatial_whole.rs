//! Captured whole-speaker spatial companion provenance and semantic refusal checks.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::{self, Run},
};
use std::path::PathBuf;

fn fixture() -> (ProjectDocument, Run, PathBuf) {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/spatial-vector-qa-v1/runtime/jobs/spatial-whole",
    );
    let document = ProjectDocument::decode(
        &std::fs::read_to_string(directory.join("input.snapshot")).unwrap(),
    )
    .unwrap();
    let run: Run =
        serde_json::from_slice(&std::fs::read(directory.join("result.json")).unwrap()).unwrap();
    (document, run, directory)
}
fn request(document: &ProjectDocument) -> &studio_whole::Request {
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("Frozen whole-speaker request missing")
    };
    request
}
fn changed(mut run: Run, edit: impl FnOnce(&mut serde_json::Value)) -> Run {
    let mut report: serde_json::Value = serde_json::from_str(&run.report_json).unwrap();
    edit(&mut report);
    run.report_json = serde_json::to_string(&report).unwrap();
    let mut offset = 0;
    for file in &mut run.files {
        if file.name == "whole-speaker-report.json" {
            file.bytes = run.report_json.len() as u64;
            file.sha256 = format!("{:x}", Sha256::digest(run.report_json.as_bytes()));
        }
        file.offset = offset;
        offset += file.bytes;
    }
    run.object_bytes = offset;
    run
}
#[test]
fn actual_owned_spatial_companion_binds_and_original_field_collections_decode() {
    let (document, run, directory) = fixture();
    assert!(request(&document).settings().unwrap().spatial_reference);
    let report = run.validate(request(&document)).unwrap();
    assert_eq!(report["schema_version"], 5);
    assert_eq!(report["spatial_reference"]["schema_version"], 2);
    assert_eq!(
        report["spatial_reference"]["points"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    studio_whole::bind(
        &document,
        &run.study_id,
        serde_json::to_value(&run).unwrap(),
    )
    .unwrap();
    let object = std::fs::read(directory.join("objects").join(&run.object_sha256)).unwrap();
    let read = |name: &str, limit: usize| {
        let mut bytes = Vec::new();
        run.copy_file(std::io::Cursor::new(&object), Some(name), &mut bytes)?;
        if bytes.len() > limit {
            return Err("Field budget".into());
        }
        Ok(bytes)
    };
    let catalog = sonium_speaker_contract::studio_field::catalog(&run, read).unwrap();
    for name in [
        "spatial-p1-solid.pvd",
        "spatial-p1-acoustic.pvd",
        "spatial-face-mean-solid.pvd",
        "spatial-face-mean-acoustic.pvd",
    ] {
        let entry = catalog.iter().find(|e| e.name == name).unwrap().clone();
        let series = sonium_speaker_contract::studio_field::Series::load(entry, read).unwrap();
        assert_eq!(series.frames.len(), 2);
        assert!(
            series.frames.iter().all(|frame| frame.axisymmetric),
            "Spatial reference lost its axisymmetric coordinate/vector mapping"
        );
        assert_eq!(series.frames[0].reference.frequency_hz, Some(100.));
        assert_eq!(series.frames[1].reference.frequency_hz, Some(250.));
    }
}
#[test]
fn resealed_metadata_cannot_promote_replace_or_hide_reference_or_original_failures() {
    let (document, run, _) = fixture();
    let request = request(&document);
    let edits: Vec<fn(&mut serde_json::Value)> = vec![
        |r| r["spatial_reference"]["qualification"] = "validated".into(),
        |r| r["spatial_reference"]["points"][0]["original_block_residuals"][0] = 0.1.into(),
        |r| r["spatial_reference"]["points"][0]["acoustic_work_w"][0] = 1.0.into(),
        |r| r["spatial_reference"]["points"][0]["motion"] = "face_average".into(),
        |r| r["spatial_reference"]["points"][0]["equations_file"] = "frequency-response.csv".into(),
        |r| {
            r.as_object_mut()
                .unwrap()
                .remove("spatial_reference")
                .map(|_| ())
                .unwrap()
        },
        |r| r["schema_version"] = 4.into(),
        |r| r["resolved_discretization"]["radial_pml_metric"] = "unstretched".into(),
        |r| {
            let old = r["frequency_points"][0]["radiation"]["within_tolerance"]
                .as_bool()
                .unwrap();
            r["frequency_points"][0]["radiation"]["within_tolerance"] = (!old).into();
        },
        |r| {
            let old = r["spatial_reference"]["points"][0]["radiation"]["within_tolerance"]
                .as_bool()
                .unwrap();
            r["spatial_reference"]["points"][0]["radiation"]["within_tolerance"] = (!old).into();
        },
    ];
    for edit in edits {
        let bad = changed(run.clone(), edit);
        let error = bad.validate(request).unwrap_err();
        assert!(
            !error.contains("absent or changed in its artifact object"),
            "Semantic test stopped at the outer report digest: {error}"
        );
    }
    let mut disabled = request.clone();
    let mut original: serde_json::Value = serde_json::from_str(&disabled.source_json).unwrap();
    original["whole_speaker"]["spatial_reference"] = false.into();
    disabled.source_json = serde_json::to_string(&original).unwrap();
    let mut rebound = run;
    rebound.request_sha256 = disabled.sha256().unwrap();
    assert!(
        rebound
            .validate(&disabled)
            .unwrap_err()
            .contains("Spatial reference intent")
    );
}
