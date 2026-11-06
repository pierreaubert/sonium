//! Frozen voltage objectives over real per-candidate acoustic solves.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker::{guide_driver, guide_voltage_design, guide_workbench};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    guide_design::{DesignPlan, DesignTarget},
    guide_design_archive::{DesignArchive, DesignArtifact},
    guide_driver::DriverOrigin,
    guide_voltage::Drive,
};

fn plan(zero_bl: bool) -> DesignPlan {
    let baseline = ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-radiation-demo.json"
    ))
    .unwrap();
    let Some(StudyInputs::ResolvedGuide { study }) = baseline
        .studies
        .iter()
        .find(|s| s.study.id == "ring-baffle-0")
        .unwrap()
        .inputs
        .as_ref()
    else {
        panic!("source")
    };
    let radius = study.guide.phase_plug.as_ref().unwrap().mouth_radius_m;
    let mut driver: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../reference/speaker/l150/assumed-guide-driver.json"
    ))
    .unwrap();
    if zero_bl {
        for p in driver["bl_curve"].as_array_mut().unwrap() {
            p["force_factor_tm"] = 0.0.into();
        }
    }
    let raw = serde_json::to_string_pretty(&driver).unwrap();
    DesignPlan {
        radius_tolerance: None,
        schema_version: 1,
        baseline,
        study_id: "ring-baffle-0".into(),
        mouth_radii_m: vec![radius, radius - 0.001, radius + 0.001],
        target: DesignTarget {
            frequency_band_hz: [1800., 20000.],
            full_width_degrees: 60.,
            maximum_ripple_db: 6.,
            maximum_off_axis_db: 3.,
            maximum_sensitivity_loss_db: 0.5,
            maximum_extra_regions: 1,
        },
        drive: Some(Drive {
            driver_id: "assumed-driver".into(),
            label: "Explicitly assumed piston".into(),
            origin: DriverOrigin::Assumed,
            driver_raw_sha256: format!("{:x}", Sha256::digest(raw.as_bytes())),
            driver_json: raw,
            terminal_voltage_rms_v: 2.83,
        }),
    }
}
fn execute(plan: DesignPlan) -> DesignArchive {
    let doc = plan.document().unwrap();
    let snapshot = serde_json::to_string_pretty(&doc).unwrap();
    let hash = format!("{:x}", Sha256::digest(snapshot.as_bytes()));
    let cases = (0..plan.mouth_radii_m.len())
        .map(|i| {
            let run = guide_workbench::execute(&doc, &plan.case_study_id(i).unwrap(), &hash, None)
                .unwrap();
            let raw = serde_json::to_string_pretty(&run).unwrap();
            DesignArtifact {
                job_id: format!("test-case-{i}"),
                result_sha256: format!("{:x}", Sha256::digest(raw.as_bytes())),
                result_json: raw,
            }
        })
        .collect();
    DesignArchive::build(plan, snapshot, cases).unwrap()
}

#[test]
fn design_frequency_comparison_reconstructs_both_loaded_reports_and_refuses_spliced_scores() {
    let old_plan = plan(false);
    let new_plan = sonium_speaker_contract::guide_design_frequency::refine(&old_plan).unwrap();
    let coarse = guide_voltage_design::complete(execute(old_plan)).unwrap();
    let fine = guide_voltage_design::complete(execute(new_plan)).unwrap();
    let comparison = guide_voltage_design::compare_frequencies(&coarse, &fine).unwrap();
    assert!(comparison.voltage.is_some());
    assert_eq!(
        comparison.repeated_points,
        comparison.unchanged_repeated_points
    );
    assert_eq!(comparison.source.cases.len(), 3);
    assert_eq!(comparison.voltage.as_ref().unwrap().cases.len(), 3);
    let mut altered = fine;
    altered.voltage.as_mut().unwrap().cases[0]
        .scores
        .sampled_constraints_met ^= true;
    assert!(guide_voltage_design::compare_frequencies(&coarse, &altered).is_err());
}

#[test]
fn each_geometry_uses_its_own_load_and_preserves_reference_scores_and_guard_samples() {
    let plan = plan(false);
    let source = execute(plan);
    let reference = source.report.clone();
    let loaded = guide_voltage_design::complete(source.clone()).unwrap();
    guide_voltage_design::verify(&loaded).unwrap();
    assert_eq!(loaded.report, reference);
    assert!(loaded.validate().is_err());
    loaded.validate_originals().unwrap();
    let report = loaded.voltage.as_ref().unwrap();
    assert_eq!(report.cases.len(), 3);
    assert!(
        report
            .cases
            .iter()
            .all(|c| c.samples.last().unwrap().frequency_hz == 22000.
                && !c.samples.last().unwrap().in_objective_band)
    );
    let effective = guide_voltage_design::effective_driver(&loaded.plan).unwrap();
    let mut doubled = effective.clone();
    doubled.reference_voltage_rms_v *= 2.;
    for (artifact, case) in source.cases.iter().zip(&report.cases) {
        let basis = serde_json::from_str(&artifact.result_json).unwrap();
        let two = guide_driver::solve(&basis, &doubled).unwrap();
        for (a, b) in case.samples.iter().zip(two.points) {
            assert_eq!(a.terminal_voltage_rms_v, [2.83, 0.]);
            assert!((b.electrical_power_w / a.electrical_power_w - 4.).abs() < 1e-12);
            assert!((b.velocity_rms_m_per_s[0] - 2. * a.velocity_rms_m_per_s[0]).abs() < 1e-12);
        }
    }
    assert!(report.cases.iter().zip(&reference.cases).any(|(a, b)| {
        (a.scores.on_axis_ripple_db.unwrap() - b.on_axis_ripple_db.unwrap()).abs() > 1.
    }));
    let mut changed = loaded.clone();
    changed.voltage.as_mut().unwrap().cases[0].samples[0].current_rms_a[0] += 0.01;
    assert!(guide_voltage_design::verify(&changed).is_err());
    let mut changed = loaded;
    changed.plan.drive.as_mut().unwrap().terminal_voltage_rms_v = 3.;
    assert!(guide_voltage_design::verify(&changed).is_err());
}

#[test]
fn zero_force_factor_retains_zero_output_and_unavailable_scores_without_a_feasible_choice() {
    let source = execute(plan(true));
    let loaded = guide_voltage_design::complete(source).unwrap();
    let report = loaded.voltage.as_ref().unwrap();
    assert!(report.cases.iter().all(|c| {
        c.samples
            .iter()
            .all(|p| p.coefficient_level_db_re_20upa_m.is_none())
            && !c.scores.sampled_constraints_met
    }));
    assert!(report.sampled_choice().eligible_study_ids.is_empty());
    guide_voltage_design::verify(&loaded).unwrap();
}

#[test]
fn preflight_refuses_uncovered_tables_and_drive_changes_change_frozen_snapshot() {
    let p = plan(false);
    guide_voltage_design::effective_driver(&p).unwrap();
    let mut transferred = p.clone();
    let d = transferred.drive.as_mut().unwrap();
    let mut raw: serde_json::Value = serde_json::from_str(&d.driver_json).unwrap();
    raw["drive_transfer"] = serde_json::json!([{"frequency_hz":1800.,"real":0.5,"imag":0.25},{"frequency_hz":22000.,"real":0.2,"imag":-0.1}]);
    d.driver_json = serde_json::to_string(&raw).unwrap();
    d.driver_raw_sha256 = format!("{:x}", Sha256::digest(d.driver_json.as_bytes()));
    let fixed = guide_voltage_design::effective_driver(&transferred).unwrap();
    assert!(fixed.drive_transfer.is_empty());
    assert_eq!(fixed.reference_voltage_rms_v, 2.83);
    let mut changed = p.clone();
    changed.drive.as_mut().unwrap().terminal_voltage_rms_v = 5.66;
    assert_ne!(p.fingerprint().unwrap(), changed.fingerprint().unwrap());
    assert_ne!(p.document().unwrap(), changed.document().unwrap());
    let mut model: serde_json::Value =
        serde_json::from_str(&changed.drive.as_ref().unwrap().driver_json).unwrap();
    model["inductance_curve"].as_array_mut().unwrap().pop();
    let raw = serde_json::to_string(&model).unwrap();
    let d = changed.drive.as_mut().unwrap();
    d.driver_raw_sha256 = format!("{:x}", Sha256::digest(raw.as_bytes()));
    d.driver_json = raw;
    assert!(guide_voltage_design::effective_driver(&changed).is_err());
}

#[test]
fn radius_tolerance_reconstructs_separate_source_and_loaded_groups_and_refuses_changed_aggregates()
{
    let mut nominal = plan(false);
    nominal.mouth_radii_m.truncate(2);
    let scenarios =
        sonium_speaker_contract::guide_design_tolerance::prepare(&nominal, 0.0002).unwrap();
    let archive = guide_voltage_design::complete(execute(scenarios)).unwrap();
    guide_voltage_design::verify(&archive).unwrap();
    assert_eq!(
        archive
            .report
            .radius_tolerance
            .as_ref()
            .unwrap()
            .groups
            .len(),
        2
    );
    assert_eq!(
        archive
            .voltage
            .as_ref()
            .unwrap()
            .radius_tolerance
            .as_ref()
            .unwrap()
            .groups
            .len(),
        2
    );
    let mut changed = archive.clone();
    changed
        .voltage
        .as_mut()
        .unwrap()
        .radius_tolerance
        .as_mut()
        .unwrap()
        .groups[0]
        .sampled_constraints_met ^= true;
    assert!(guide_voltage_design::verify(&changed).is_err());
    let mut changed = archive;
    changed.report.radius_tolerance.as_mut().unwrap().groups[0].samples[0].on_axis_ripple_db =
        Some(123.);
    assert!(guide_voltage_design::verify(&changed).is_err());
}
