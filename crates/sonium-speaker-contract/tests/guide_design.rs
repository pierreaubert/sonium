//! Frozen requests and manufactured design tradeoffs, not physical validation.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    guide::GuideRun,
    guide_design::{DesignPlan, DesignTarget, assess},
    guide_report::GuideReportBundle,
};

fn plan() -> DesignPlan {
    let mut baseline = ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-campaign-demo.json"
    ))
    .unwrap();
    if let Some(StudyInputs::ResolvedGuide { study }) = &mut baseline.studies[1].inputs {
        study.frequencies_hz = vec![1000., 2000., 8000.];
    }
    DesignPlan {
        radius_tolerance: None,
        drive: None,
        schema_version: 1,
        baseline,
        study_id: "ring-p1-v2".into(),
        mouth_radii_m: vec![0.012, 0.011, 0.013],
        target: DesignTarget {
            frequency_band_hz: [1000., 8000.],
            full_width_degrees: 60.,
            maximum_ripple_db: 10.,
            maximum_off_axis_db: 3.,
            maximum_sensitivity_loss_db: 0.5,
            maximum_extra_regions: 1,
        },
    }
}

fn runs(plan: &DesignPlan) -> Vec<GuideRun> {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/native-guide-campaign-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let source: GuideRun = serde_json::from_str(&bundle.result_json).unwrap();
    let doc = plan.document().unwrap();
    let hash = |v: &[u8]| format!("{:x}", Sha256::digest(v));
    (0..3)
        .map(|i| {
            let mut run = source.clone();
            run.study_id = plan.case_study_id(i).unwrap();
            run.input_snapshot_sha256 = hash(&serde_json::to_vec_pretty(&doc).unwrap());
            run.canonical_document_sha256 = hash(&serde_json::to_vec(&doc).unwrap());
            let Some(StudyInputs::ResolvedGuide { study }) = doc
                .studies
                .iter()
                .find(|s| s.study.id == run.study_id)
                .unwrap()
                .inputs
                .as_ref()
            else {
                panic!("missing guide")
            };
            run.result.study = study.clone();
            // Manufactured observable fixture using an existing valid field layout.
            // No changed observable here is exported as worker or physical evidence.
            run.result.points = study
                .frequencies_hz
                .iter()
                .enumerate()
                .map(|(j, f)| {
                    let mut p = source.result.points[0].clone();
                    p.frequency_hz = *f;
                    let d = p.baffled_radiation.as_mut().unwrap();
                    let half = if j == 0 { 15. } else { 30. };
                    let v = study.source_velocity_rms_m_per_s[0]
                        .hypot(study.source_velocity_rms_m_per_s[1]);
                    d.far_field_pressure_radius_product_pa_m = d
                        .far_field_angles_degrees
                        .iter()
                        .map(|angle| {
                            [
                                v * (1. - (1. - 10_f64.powf(-0.3)) * angle / half).max(0.001),
                                0.,
                            ]
                        })
                        .collect();
                    p
                })
                .collect();
            run.validate().unwrap();
            run
        })
        .collect()
}

#[test]
fn plan_preserves_other_controls_and_hashes_targets_and_budget() {
    let p = plan();
    let doc = p.document().unwrap();
    let source = p.baseline.studies[1].clone();
    for i in 0..3 {
        let mut spec = doc
            .studies
            .iter()
            .find(|s| s.study.id == p.case_study_id(i).unwrap())
            .unwrap()
            .clone();
        let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
            panic!("missing guide")
        };
        assert_eq!(
            study.guide.phase_plug.as_ref().unwrap().mouth_radius_m,
            p.mouth_radii_m[i]
        );
        study.guide.phase_plug.as_mut().unwrap().mouth_radius_m = 0.012;
        spec.study.id = source.study.id.clone();
        assert_eq!(spec, source);
    }
    let hash = p.fingerprint().unwrap();
    let mut changed = p.clone();
    changed.target.maximum_ripple_db = 9.;
    assert_ne!(hash, changed.fingerprint().unwrap());
    assert_eq!(
        hash,
        serde_json::from_str::<DesignPlan>(&serde_json::to_string(&p).unwrap())
            .unwrap()
            .fingerprint()
            .unwrap()
    );
    let mut collision = p.clone();
    let mut spec = source;
    spec.study.id = "guide-design-0-c2".into();
    collision.baseline.studies.push(spec);
    assert_eq!(collision.case_study_id(0).unwrap(), "guide-design-1-c0");
    assert!(p.case_study_id(3).is_err());
}

#[test]
fn invalid_targets_cases_and_changed_frozen_controls_are_rejected() {
    let mut p = plan();
    p.mouth_radii_m.push(p.mouth_radii_m[0]);
    assert!(p.document().is_err());
    let mut p = plan();
    p.mouth_radii_m.truncate(1);
    assert!(p.document().is_err());
    let mut p = plan();
    p.mouth_radii_m
        .extend((0..7).map(|i| 0.014 + i as f64 * 0.0001));
    assert!(p.document().is_err());
    let mut p = plan();
    p.mouth_radii_m[1] = f64::INFINITY;
    assert!(p.document().is_err());
    let mut p = plan();
    p.mouth_radii_m[0] = 0.0119;
    assert!(p.document().is_err());
    let mut p = plan();
    p.target.frequency_band_hz = [1500., 8000.];
    assert!(p.document().is_err());
    let mut p = plan();
    p.target.full_width_degrees = f64::NAN;
    assert!(p.document().is_err());
    let mut p = plan();
    p.target.maximum_ripple_db = -1.;
    assert!(p.document().is_err());
    let p = plan();
    let mut runs = runs(&p);
    runs[1].result.study.air_density_kg_per_m3 *= 1.01;
    assert!(assess(&p, &runs).is_err());
    let mut runs = self::runs(&p);
    runs[1].input_snapshot_sha256 = "a".repeat(64);
    assert!(assess(&p, &runs).is_err());
    let mut runs = self::runs(&p);
    runs[1] = runs[0].clone();
    assert!(assess(&p, &runs).is_err());
}

#[test]
fn known_width_integral_uses_log_frequency_weights_and_separate_sensitivity() {
    let p = plan();
    let mut runs = runs(&p);
    for point in &mut runs[1].result.points {
        for v in &mut point
            .baffled_radiation
            .as_mut()
            .unwrap()
            .far_field_pressure_radius_product_pa_m
        {
            v[0] *= 0.5;
        }
    }
    runs.reverse();
    let report = assess(&p, &runs).unwrap();
    let base = &report.cases[0];
    assert!((base.rms_width_error_degrees.unwrap() - 150_f64.sqrt()).abs() < 1e-11);
    assert_eq!(base.on_axis_ripple_db, Some(0.));
    assert!(base.sampled_constraints_met);
    let candidate = &report.cases[1];
    assert!(!candidate.sampled_constraints_met);
    assert!((candidate.worst_sensitivity_loss_db.unwrap() - 20. * 2_f64.log10()).abs() < 1e-12);
    assert_eq!(
        candidate.rms_width_error_degrees,
        base.rms_width_error_degrees
    );
    assert_eq!(candidate.constraint_failures.len(), 1);
    assert!(!report.qualification_unavailable_reason.is_empty());
}

#[test]
fn missing_reference_or_crossing_cannot_become_an_improvement() {
    let p = plan();
    let mut runs = runs(&p);
    runs[1].result.points[1]
        .baffled_radiation
        .as_mut()
        .unwrap()
        .far_field_pressure_radius_product_pa_m[0] = [0., 0.];
    let d = runs[2].result.points[0].baffled_radiation.as_mut().unwrap();
    d.far_field_pressure_radius_product_pa_m.fill([0.1, 0.]);
    let report = assess(&p, &runs).unwrap();
    assert!(report.cases[1].on_axis_ripple_db.is_none());
    assert!(report.cases[1].rms_width_error_degrees.is_none());
    assert!(report.cases[2].rms_width_error_degrees.is_none());
    assert!(!report.cases[1].sampled_constraints_met && !report.cases[2].sampled_constraints_met);
}

#[test]
fn adjacent_frequencies_have_finite_weights_and_complex_source_scaling_is_invariant() {
    let mut p = plan();
    let hi = f64::from_bits(1000_f64.to_bits() + 1);
    let Some(StudyInputs::ResolvedGuide { study }) = &mut p.baseline.studies[1].inputs else {
        panic!("missing guide")
    };
    study.frequencies_hz = vec![1000., hi];
    study.source_velocity_rms_m_per_s = [0., 0.1];
    p.target.frequency_band_hz = [1000., hi];
    let runs = runs(&p);
    let report = assess(&p, &runs).unwrap();
    for case in report.cases {
        assert!((case.rms_width_error_degrees.unwrap() - 450_f64.sqrt()).abs() < 1e-11);
        assert_eq!(case.on_axis_ripple_db, Some(0.));
        assert_eq!(case.samples[0].on_axis_transfer_level_db, Some(0.));
    }
}

#[test]
fn portable_design_archive_reconstructs_original_artifacts_and_rejects_changed_scores() {
    use sonium_speaker_contract::guide_design_archive::{DesignArchive, DesignArtifact};
    let p = plan();
    let runs = runs(&p);
    let artifacts = runs
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let result_json = serde_json::to_string_pretty(&r).unwrap();
            DesignArtifact {
                job_id: format!("trial-{i}"),
                result_sha256: format!("{:x}", Sha256::digest(result_json.as_bytes())),
                result_json,
            }
        })
        .collect();
    let input = serde_json::to_string_pretty(&p.document().unwrap()).unwrap();
    let archive = DesignArchive::build(p, input, artifacts).unwrap();
    archive.validate().unwrap();
    let mut roundtrip: DesignArchive =
        serde_json::from_slice(&serde_json::to_vec(&archive).unwrap()).unwrap();
    roundtrip.validate().unwrap();
    roundtrip.report.cases[0].sampled_constraints_met = false;
    assert!(roundtrip.validate().is_err());
    let mut changed = archive.clone();
    changed.report.target.maximum_ripple_db = 999.;
    assert!(changed.validate().is_err());
    let mut changed = archive.clone();
    changed.cases[0].result_json.push(' ');
    assert!(changed.validate().is_err());
    let mut changed = archive.clone();
    changed.input_snapshot_json.push(' ');
    assert!(changed.validate().is_err());
    let mut changed = archive.clone();
    changed.cases.swap(0, 1);
    assert!(changed.validate().is_err());
    let mut changed = archive.clone();
    changed.cases[1].job_id = changed.cases[0].job_id.clone();
    assert!(changed.validate().is_err());
    let mut changed = archive;
    changed.schema_version = 99;
    assert!(changed.validate().is_err());
}

#[test]
fn radius_search_freezes_exact_baseline_uniform_grid_and_rejects_aliases_or_budgets() {
    use sonium_speaker_contract::guide_design::radius_grid;
    let center = 0.012;
    let half = 0.0005;
    assert_eq!(
        radius_grid(center, half, 3).unwrap(),
        vec![center, center - half, center + half]
    );
    let values = radius_grid(center, half, 5).unwrap();
    assert_eq!(
        values,
        vec![
            center,
            center - half,
            center - half / 2.,
            center + half / 2.,
            center + half
        ]
    );
    assert_eq!(values[0].to_bits(), center.to_bits());
    for count in [0, 1, 2, 4, 6, 9, usize::MAX] {
        assert!(radius_grid(center, half, count).is_err());
    }
    for (a, b) in [
        (center, 0.),
        (center, -half),
        (center, f64::NAN),
        (f64::INFINITY, half),
        (1., 2.),
        (f64::MAX, f64::MAX / 2.),
        (1., f64::MIN_POSITIVE),
    ] {
        assert!(radius_grid(a, b, 5).is_err());
    }
    // Distinct endpoints are insufficient when an interior quarter point aliases.
    let ulp = f64::from_bits(1_f64.to_bits() + 1) - 1.;
    assert!(radius_grid(1., ulp, 3).is_ok());
    assert!(radius_grid(1., ulp, 5).is_err());
    let mut p = plan();
    p.mouth_radii_m = values;
    let doc = p.document().unwrap();
    assert_eq!(doc.studies.len(), p.baseline.studies.len() + 5);
    for i in 0..5 {
        let spec = doc
            .studies
            .iter()
            .find(|s| s.study.id == p.case_study_id(i).unwrap())
            .unwrap();
        let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_ref() else {
            panic!("missing guide")
        };
        let mut restored = study.clone();
        restored.guide.phase_plug.as_mut().unwrap().mouth_radius_m = center;
        let Some(StudyInputs::ResolvedGuide { study: source }) =
            p.baseline.studies[1].inputs.as_ref()
        else {
            panic!("missing source")
        };
        assert_eq!(&restored, source);
    }
}

#[test]
fn sampled_search_respects_constraints_missing_objectives_and_frozen_order_ties() {
    let p = plan();
    let mut r = assess(&p, &runs(&p)).unwrap();
    let c = r.sampled_choice();
    assert_eq!(c.eligible_study_ids.len(), 3);
    assert_eq!(
        c.lowest_width_error_study_id.as_deref(),
        Some(r.cases[0].study_id.as_str())
    );
    // Explicitly manufactured selection fixtures, not solved physical metrics.
    r.cases[0].rms_width_error_degrees = Some(100.);
    r.cases[1].rms_width_error_degrees = Some(1.);
    r.cases[1].sampled_constraints_met = false;
    r.cases[1].constraint_failures = vec!["manufactured constraint violation".into()];
    assert_eq!(
        r.sampled_choice().lowest_width_error_study_id.as_deref(),
        Some(r.cases[2].study_id.as_str())
    );
    r.cases[2].rms_width_error_degrees = None;
    assert_eq!(
        r.sampled_choice().lowest_width_error_study_id.as_deref(),
        Some(r.cases[0].study_id.as_str())
    );
    r.cases[0].rms_width_error_degrees = Some(f64::NAN);
    assert!(r.sampled_choice().lowest_width_error_study_id.is_none());
    assert!(!r.sampled_choice().scope.is_empty());
}
