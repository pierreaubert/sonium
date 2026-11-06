//! Real whole-speaker artifact binding, original-byte integrity and import invariants.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::{self, Run},
};

fn fixture() -> (ProjectDocument, Run, std::path::PathBuf) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/studio-whole-qa-v1");
    let document =
        ProjectDocument::decode(&std::fs::read_to_string(root.join("project.json")).unwrap())
            .unwrap();
    let run: Run =
        serde_json::from_slice(&std::fs::read(root.join("jobs/whole-native/result.json")).unwrap())
            .unwrap();
    let object = root
        .join("jobs/whole-native/objects")
        .join(&run.object_sha256);
    (document, run, object)
}

#[test]
fn complete_real_native_originals_bind_and_replay_without_scientific_execution() {
    let (document, run, object) = fixture();
    let bound = studio_whole::bind(
        &document,
        "studio-whole-speaker",
        serde_json::to_value(&run).unwrap(),
    )
    .unwrap();
    assert_eq!(bound.files.len(), 22);
    let mut report = Vec::new();
    bound
        .copy_file(
            std::fs::File::open(&object).unwrap(),
            Some("whole-speaker-report.json"),
            &mut report,
        )
        .unwrap();
    assert_eq!(report, run.report_json.as_bytes());
    for name in [
        "frequency-response.csv",
        "distributed-coupled-fields_0001.vtu",
        "resolved-enclosure-fields.pvd",
    ] {
        let mut bytes = Vec::new();
        run.copy_file(
            std::fs::File::open(&object).unwrap(),
            Some(name),
            &mut bytes,
        )
        .unwrap();
        assert!(!bytes.is_empty());
    }
    let mut changed = document.clone();
    changed.name.push_str(" changed");
    assert!(
        studio_whole::bind(
            &changed,
            "studio-whole-speaker",
            serde_json::to_value(&run).unwrap()
        )
        .is_err()
    );
    assert!(
        studio_whole::bind(
            &document,
            "wrong-study",
            serde_json::to_value(&run).unwrap()
        )
        .is_err()
    );
}

#[test]
fn changed_original_files_controls_or_inventory_cannot_be_presented_as_native_whole_results() {
    let (document, run, object) = fixture();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("native whole baseline required")
    };
    let mut bytes = std::fs::read(object).unwrap();
    bytes[10] ^= 1;
    assert!(
        run.copy_file(bytes.as_slice(), None, std::io::sink())
            .is_err()
    );
    let mut changed = run.clone();
    changed.files[1].name = "../outside.vtu".into();
    assert!(changed.validate(request).is_err());
    let mut changed = run.clone();
    changed.files.reverse();
    assert!(changed.validate(request).is_err());
    let mut changed = run.clone();
    changed.object_bytes += 1;
    assert!(changed.validate(request).is_err());
    let mut changed = run;
    let mut report: serde_json::Value = serde_json::from_str(&changed.report_json).unwrap();
    report["configuration"]["voltage_rms_v"] = 99.0.into();
    let old_bytes = changed.report_json.len() as u64;
    changed.report_json = serde_json::to_string_pretty(&report).unwrap();
    let file = changed.files.last_mut().unwrap();
    assert_eq!(file.name, "whole-speaker-report.json");
    file.bytes = changed.report_json.len() as u64;
    file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
    changed.object_bytes = changed.object_bytes - old_bytes + file.bytes;
    assert!(
        changed
            .validate(request)
            .unwrap_err()
            .contains("voltage_rms_v")
    );
}

#[test]
fn no_remote_or_executable_fallback_no_ignored_physical_assembly_and_no_legacy_lowering() {
    let (document, _, _) = fixture();
    assert_eq!(
        document.execution_worker("studio-whole-speaker").unwrap(),
        sonium_speaker_contract::job::WorkerKind::Modeling
    );
    assert!(document.legacy_study("studio-whole-speaker").is_err());
    let mut changed = document.clone();
    changed.product.cabinet = Some(sonium_speaker_contract::document::CabinetGeometry {
        outer_size_m: [1.; 3],
        wall_thickness_m: None,
    });
    assert!(changed.validate().is_err());
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("native whole baseline required")
    };
    for (key, value) in [
        ("execution", serde_json::json!("remote")),
        (
            "whole_speaker.executable_path",
            serde_json::json!("/some/custom-solver"),
        ),
    ] {
        let mut changed = (**request).clone();
        let mut source: serde_json::Value = serde_json::from_str(&changed.source_json).unwrap();
        if key == "execution" {
            source[key] = value;
        } else {
            source["whole_speaker"]["executable_path"] = value;
        }
        changed.source_json = serde_json::to_string(&source).unwrap();
        assert!(changed.settings().is_err());
        assert!(studio_whole::document(changed).is_err());
    }
}

#[test]
fn corrected_native_report_binds_final_states_and_retains_the_unmet_scalar_interface_check() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/studio-whole-qa-v1");
    let document =
        ProjectDocument::decode(&std::fs::read_to_string(root.join("project.json")).unwrap())
            .unwrap();
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("jobs/whole-final/result.json")).unwrap())
            .unwrap();
    let run = studio_whole::bind(&document, "studio-whole-speaker", value).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("frozen whole input")
    };
    let report = run.validate(request).unwrap();
    assert_eq!(report["schema_version"], 2);
    assert!(
        report["frequency_points"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["interface_transfer_within_tolerance"] == false)
    );
    assert_ne!(
        report["sweep_qa"]["minimum_impedance_real_ohm"],
        report["pre_feedback_sweep_qa"]["minimum_impedance_real_ohm"]
    );
    let digest = |name: &str| {
        run.files
            .iter()
            .find(|f| f.name == name)
            .unwrap()
            .sha256
            .clone()
    };
    assert_ne!(
        digest("compact-baseline-fields_0000.vtu"),
        digest("distributed-coupled-fields_0000.vtu")
    );
    for mutation in ["pre-feedback-minimum", "false-transfer-pass"] {
        let mut changed = run.clone();
        let mut report = report.clone();
        if mutation == "pre-feedback-minimum" {
            report["sweep_qa"]["minimum_impedance_real_ohm"] =
                report["pre_feedback_sweep_qa"]["minimum_impedance_real_ohm"].clone();
        } else {
            report["frequency_points"][0]["interface_transfer_within_tolerance"] = true.into();
        }
        let old = changed.report_json.len() as u64;
        changed.report_json = serde_json::to_string_pretty(&report).unwrap();
        let file = changed.files.last_mut().unwrap();
        file.bytes = changed.report_json.len() as u64;
        file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
        changed.object_bytes = changed.object_bytes - old + file.bytes;
        assert!(changed.validate(request).is_err(), "{mutation}");
    }
}

#[test]
fn native_radiation_report_rejects_changed_power_flags_quadrature_and_missing_diagnostics() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/resolved-power-qa-v1/execution-v2");
    let document = ProjectDocument::decode(
        &std::fs::read_to_string(root.join("feedback-project.json")).unwrap(),
    )
    .unwrap();
    let value =
        serde_json::from_slice(&std::fs::read(root.join("jobs/feedback/result.json")).unwrap())
            .unwrap();
    let run = studio_whole::bind(&document, "studio-whole-speaker", value).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("frozen whole input")
    };
    let original = run.validate(request).unwrap();
    assert_eq!(original["schema_version"], 3);
    assert_eq!(
        original["frequency_points"][0]["radiation"]["within_tolerance"],
        false
    );
    run.copy_file(
        std::fs::File::open(root.join("jobs/feedback/objects").join(&run.object_sha256)).unwrap(),
        None,
        std::io::sink(),
    )
    .unwrap();
    for mutation in ["pass", "quadrature", "missing", "receiver", "schema"] {
        let mut report = original.clone();
        match mutation {
            "pass" => report["frequency_points"][0]["radiation"]["within_tolerance"] = true.into(),
            "quadrature" => report["frequency_points"][0]["radiation"]["polar_samples"] = 1.into(),
            "missing" => report["frequency_points"][0]
                .as_object_mut()
                .unwrap()
                .remove("radiation")
                .map(|_| ())
                .unwrap(),
            "receiver" => report["resolved_discretization"]["sound_speed_m_per_s"] = 1e8.into(),
            "schema" => report["schema_version"] = 5.into(),
            _ => unreachable!(),
        }
        let mut changed = run.clone();
        let old = changed.report_json.len() as u64;
        changed.report_json = serde_json::to_string_pretty(&report).unwrap();
        let file = changed.files.last_mut().unwrap();
        file.bytes = changed.report_json.len() as u64;
        file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
        changed.object_bytes = changed.object_bytes - old + file.bytes;
        assert!(changed.validate(request).is_err(), "{mutation}");
    }
}

#[test]
fn radiation_diagnostics_preserve_negative_work_and_reject_nonfinite_or_overflowing_inputs() {
    use studio_whole::RadiationDiagnostic;
    let check =
        RadiationDiagnostic::evaluate(10., 1e-9, 1e-9, -2e-9, [-1e-9, 1e-9, 0., -2e-9]).unwrap();
    assert_eq!(check.reaction_power_w, -2e-9);
    assert!(!check.signed_powers_nonnegative && !check.within_tolerance);
    check.validate([-1e-9, 1e-9, 0., -2e-9]).unwrap();
    assert!(RadiationDiagnostic::evaluate(10., f64::NAN, 0., 0., [0.; 4]).is_err());
    assert!(RadiationDiagnostic::evaluate(10., 0., 1e308, 0., [0., 0., 0., -1e308]).is_err());
}

#[test]
fn cylindrical_metric_report_requires_its_identity_and_keeps_the_scalar_failure_explicit() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/resolved-convergence-qa-v1/native-cases");
    let document = ProjectDocument::decode(
        &std::fs::read_to_string(root.join("feedback-project.json")).unwrap(),
    )
    .unwrap();
    let value =
        serde_json::from_slice(&std::fs::read(root.join("jobs/feedback/result.json")).unwrap())
            .unwrap();
    let run = studio_whole::bind(&document, "studio-whole-speaker", value).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("frozen whole input")
    };
    let report = run.validate(request).unwrap();
    assert_eq!(report["schema_version"], 4);
    assert!(
        report["frequency_points"]
            .as_array()
            .unwrap()
            .iter()
            .all(|point| point["radiation"]["within_tolerance"] == true
                && point["interface_transfer_within_tolerance"] == false)
    );
    let mut changed = run.clone();
    let mut edited = report;
    edited["resolved_discretization"]["radial_pml_metric"] = "real_radius".into();
    let old = changed.report_json.len() as u64;
    changed.report_json = serde_json::to_string_pretty(&edited).unwrap();
    let file = changed.files.last_mut().unwrap();
    file.bytes = changed.report_json.len() as u64;
    file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
    changed.object_bytes = changed.object_bytes - old + file.bytes;
    assert!(changed.validate(request).is_err());
}
