//! Independent complex-work examples distinguish projection loss from fixed-point error.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::interface_projection::{Diagnostic, Sample};

fn example() -> Diagnostic {
    // v=(1+2i), compact force=-(3-i), so compact mean work=(1-7i).
    // Delta Z=(2+i) supplies (10+5i); resolved force=(3+2i) supplies (7-4i).
    Diagnostic {
        mean_velocity_rms_m_per_s: [1., 2.],
        compact_force_on_structure_n: [-3., 1.],
        compact_complex_work_w: [5., -10.],
        correction_impedance_n_s_per_m: [2., 1.],
        resolved_opposing_force_n: [3., 2.],
        samples: vec![
            Sample {
                structural_dof: 0,
                mean_weight: 0.5,
                velocity_rms_m_per_s: [2., 2.],
                compact_force_on_structure_n: [-3.5, 2.],
            },
            Sample {
                structural_dof: 1,
                mean_weight: 0.5,
                velocity_rms_m_per_s: [0., 2.],
                compact_force_on_structure_n: [0.5, -1.],
            },
        ],
    }
}

#[test]
fn signed_complex_projection_and_piston_errors_reconstruct_original_transfer() {
    let d = example();
    let t = d.terms().unwrap();
    assert_eq!(t.compact_mean_work_w, [1., -7.]);
    assert_eq!(t.nonuniform_compact_work_w, [4., -3.]);
    assert_eq!(t.correction_work_w, [10., 5.]);
    assert_eq!(t.resolved_work_w, [7., -4.]);
    assert_eq!(t.piston_balance_w, [4., 2.]);
    assert_eq!(t.transfer_difference_w, [8., -1.]);
    for k in 0..2 {
        assert_eq!(
            t.nonuniform_compact_work_w[k] + t.piston_balance_w[k],
            t.transfer_difference_w[k]
        );
    }
    assert_eq!(
        d,
        serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap()
    );
}

#[test]
fn zero_mean_motion_preserves_nonzero_work_without_a_floor_or_division() {
    let mut d = example();
    d.mean_velocity_rms_m_per_s = [0., 0.];
    d.samples[0].velocity_rms_m_per_s = [1., 0.];
    d.samples[1].velocity_rms_m_per_s = [-1., 0.];
    d.compact_complex_work_w = [4., -3.];
    let t = d.terms().unwrap();
    assert_eq!(t.compact_mean_work_w, [0., 0.]);
    assert_eq!(t.correction_work_w, [0., 0.]);
    assert_eq!(t.resolved_work_w, [0., 0.]);
    assert_eq!(t.nonuniform_compact_work_w, d.compact_complex_work_w);
    assert_eq!(t.transfer_difference_w, d.compact_complex_work_w);
}

#[test]
fn uniform_work_and_closed_force_balance_leave_no_projection_defect() {
    let mut d = example();
    d.compact_complex_work_w = [1., -7.];
    for sample in &mut d.samples {
        sample.velocity_rms_m_per_s = [1., 2.];
    }
    // -(compact force) + Delta Z*v = (3-i) + 5i = 3+4i.
    d.resolved_opposing_force_n = [3., 4.];
    let t = d.terms().unwrap();
    assert_eq!(t.nonuniform_compact_work_w, [0., 0.]);
    assert_eq!(t.piston_balance_w, [0., 0.]);
    assert_eq!(t.transfer_difference_w, [0., 0.]);
}

#[test]
fn nonfinite_or_overflowed_work_is_refused_without_clipping() {
    let mut d = example();
    d.compact_complex_work_w[1] = f64::NAN;
    assert!(d.terms().is_err());
    let mut d = example();
    d.mean_velocity_rms_m_per_s[0] = f64::MAX;
    assert!(d.terms().is_err());
    let mut value = serde_json::to_value(example()).unwrap();
    value["qualification"] = "qualified".into();
    assert!(serde_json::from_value::<Diagnostic>(value).is_err());
}

/// Use an actual schema-6 native package, not a synthetic resealing of old fields.
#[test]
fn original_projection_binds_and_cannot_hide_changed_work_or_missing_diagnostics() {
    use sha2::{Digest, Sha256};
    use sonium_speaker_contract::{
        document::{ProjectDocument, StudyInputs},
        studio_whole::Run,
    };
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/interface-projection-qa-v1/package");
    let document = ProjectDocument::decode(
        &std::fs::read_to_string(folder.join("sonium-project.json")).unwrap(),
    )
    .unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("Whole-speaker source missing")
    };
    let run: Run =
        serde_json::from_slice(&std::fs::read(folder.join("sonium-result.json")).unwrap()).unwrap();
    let report = run.validate(request).unwrap();
    assert_eq!(report["schema_version"], 6);
    assert!(
        report["frequency_points"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["interface_transfer_within_tolerance"] == false)
    );
    let edits: Vec<fn(&mut serde_json::Value)> = vec![
        |r| {
            r["frequency_points"][0]
                .as_object_mut()
                .unwrap()
                .remove("interface_projection");
        },
        |r| {
            r["frequency_points"][0]["interface_projection"]["compact_complex_work_w"][0] =
                1.0.into()
        },
        |r| {
            r["frequency_points"][0]["interface_projection"]["mean_velocity_rms_m_per_s"][1] =
                1.0.into()
        },
        |r| {
            r["frequency_points"][0]["interface_projection"]["correction_impedance_n_s_per_m"][0] =
                1.0.into()
        },
        |r| {
            r["frequency_points"][0]["interface_projection"]["resolved_opposing_force_n"][0] =
                1.0.into()
        },
        |r| {
            r["frequency_points"][0]["interface_projection"]["samples"][0]["mean_weight"] =
                0.7.into()
        },
        |r| r["schema_version"] = 5.into(),
        |r| r["frequency_points"][0]["interface_transfer_within_tolerance"] = true.into(),
    ];
    for edit in edits {
        let mut changed = run.clone();
        let mut value = report.clone();
        edit(&mut value);
        changed.report_json = serde_json::to_string(&value).unwrap();
        let mut offset = 0;
        for file in &mut changed.files {
            if file.name == "whole-speaker-report.json" {
                file.bytes = changed.report_json.len() as u64;
                file.sha256 = format!("{:x}", Sha256::digest(changed.report_json.as_bytes()));
            }
            file.offset = offset;
            offset += file.bytes;
        }
        changed.object_bytes = offset;
        let error = changed.validate(request).unwrap_err();
        assert!(
            !error.contains("absent or changed in its artifact object"),
            "Stopped at outer digest: {error}"
        );
    }
}
