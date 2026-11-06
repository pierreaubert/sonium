//! Nested grids, unchanged simulation controls and analytic interpolation diagnostics.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideRun, MouthTermination},
    guide_frequency::{GuideFrequencyComparison, GuideFrequencyPlan, nested_grids},
    guide_report::GuideReportBundle,
};

fn baseline() -> ProjectDocument {
    ProjectDocument::decode(include_str!(
        "../../../../reference/speaker/l150/guide-campaign-demo.json"
    ))
    .unwrap()
}

#[test]
fn local_band_retains_wider_source_and_all_nonfrequency_controls() {
    let document = baseline();
    let full = GuideFrequencyPlan::prepare(document.clone(), "ring-p1-v2".into()).unwrap();
    let old_value = serde_json::to_value(&full).unwrap();
    assert!(old_value.get("band_hz").is_none());
    let old: GuideFrequencyPlan = serde_json::from_value(old_value).unwrap();
    assert_eq!(full.fingerprint().unwrap(), old.fingerprint().unwrap());
    let frequencies = &full.grids().unwrap()[0];
    let band = [frequencies[1], frequencies[3]];
    let local =
        GuideFrequencyPlan::prepare_band(document.clone(), "ring-p1-v2".into(), band).unwrap();
    let grids = local.grids().unwrap();
    assert_eq!(grids[0], frequencies[1..=3]);
    assert_eq!(grids.iter().map(Vec::len).collect::<Vec<_>>(), [3, 5, 9]);
    let derived = local.document().unwrap();
    assert_eq!(
        &derived.studies[..document.studies.len()],
        &document.studies
    );
    for (i, grid) in grids.iter().enumerate() {
        let spec = derived
            .studies
            .iter()
            .find(|s| s.study.id == local.case_study_id(i).unwrap())
            .unwrap();
        let original = document
            .studies
            .iter()
            .find(|s| s.study.id == "ring-p1-v2")
            .unwrap();
        let mut restored = spec.clone();
        restored.study.id = original.study.id.clone();
        if let (
            Some(StudyInputs::ResolvedGuide { study }),
            Some(StudyInputs::ResolvedGuide { study: source }),
        ) = (&mut restored.inputs, &original.inputs)
        {
            assert_eq!(&study.frequencies_hz, grid);
            study.frequencies_hz = source.frequencies_hz.clone();
        } else {
            panic!("missing guide");
        }
        assert_eq!(restored, *original);
    }
    assert_ne!(full.fingerprint().unwrap(), local.fingerprint().unwrap());
    let replay: GuideFrequencyPlan =
        serde_json::from_str(&serde_json::to_string(&local).unwrap()).unwrap();
    assert_eq!(local.fingerprint().unwrap(), replay.fingerprint().unwrap());
    for band in [
        [band[1], band[0]],
        [band[0], band[0]],
        [band[0] + 0.125, band[1]],
        [f64::NAN, band[1]],
        [band[0], f64::INFINITY],
    ] {
        assert!(
            GuideFrequencyPlan::prepare_band(document.clone(), "ring-p1-v2".into(), band).is_err()
        );
    }
}

#[test]
fn frozen_frequency_plan_preserves_every_nonfrequency_control_and_exact_nested_samples() {
    let baseline = baseline();
    let before = serde_json::to_value(&baseline).unwrap();
    let plan = GuideFrequencyPlan::prepare(baseline, "ring-p1-v2".into()).unwrap();
    let grids = plan.grids().unwrap();
    assert_eq!(
        grids.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![6, 11, 21]
    );
    for step in 0..2 {
        for (i, f) in grids[step].iter().enumerate() {
            assert_eq!(f.to_bits(), grids[step + 1][2 * i].to_bits());
        }
    }
    let document = plan.document().unwrap();
    assert_eq!(document.studies.len(), plan.baseline.studies.len() + 3);
    let source = plan
        .baseline
        .studies
        .iter()
        .find(|s| s.study.id == plan.study_id)
        .unwrap();
    for (i, grid) in grids.iter().enumerate() {
        let mut spec = document
            .studies
            .iter()
            .find(|s| s.study.id == plan.case_study_id(i).unwrap())
            .unwrap()
            .clone();
        let (
            Some(StudyInputs::ResolvedGuide { study }),
            Some(StudyInputs::ResolvedGuide { study: original }),
        ) = (&mut spec.inputs, &source.inputs)
        else {
            panic!("guide inputs missing")
        };
        assert_eq!(&study.frequencies_hz, grid);
        study.frequencies_hz = original.frequencies_hz.clone();
        spec.study.id = source.study.id.clone();
        assert_eq!(spec, *source);
    }
    assert_eq!(serde_json::to_value(&plan.baseline).unwrap(), before);
    assert_eq!(
        plan.fingerprint().unwrap(),
        serde_json::from_str::<GuideFrequencyPlan>(&serde_json::to_string(&plan).unwrap())
            .unwrap()
            .fingerprint()
            .unwrap()
    );
}

#[test]
fn midpoint_limits_aliases_source_boundaries_and_case_indices_fail_closed() {
    let base = (0..32).map(|i| 1000. + i as f64 * 100.).collect::<Vec<_>>();
    assert_eq!(nested_grids(&base).unwrap()[2].len(), 125);
    assert!(nested_grids(&[1000.]).is_err());
    assert!(nested_grids(&[1000., 1000.]).is_err());
    assert!(nested_grids(&[1., f64::from_bits(1_f64.to_bits() + 1)]).is_err());
    assert!(nested_grids(&(0..33).map(|i| 1000. + i as f64).collect::<Vec<_>>()).is_err());
    let mut doc = baseline();
    let mut collision = doc.studies[1].clone();
    collision.study.id = "guide-frequency-0-f0".into();
    doc.studies.push(collision);
    let plan = GuideFrequencyPlan::prepare(doc, "ring-p1-v2".into()).unwrap();
    assert_eq!(plan.case_study_id(0).unwrap(), "guide-frequency-1-f0");
    assert!(plan.case_study_id(3).is_err());
    let mut doc = baseline();
    let spec = doc
        .studies
        .iter_mut()
        .find(|s| s.study.id == "ring-p1-v2")
        .unwrap();
    if let Some(StudyInputs::ResolvedGuide { study }) = &mut spec.inputs {
        study.mouth_termination = MouthTermination::LocalMatched;
    }
    assert!(GuideFrequencyPlan::prepare(doc, "ring-p1-v2".into()).is_err());
}

fn manufactured_linear_sweeps() -> Vec<GuideRun> {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/native-guide-campaign-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let source: GuideRun = serde_json::from_str(&bundle.result_json).unwrap();
    // Manufactured observable fixture only. Reuse valid field layout/metadata;
    // these points are not exported, solved-physics evidence or old producer output.
    nested_grids(&[1000., 5000.])
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, grid)| {
            let mut run = source.clone();
            run.study_id = format!("synthetic-frequency-{i}");
            run.result.study.frequencies_hz = grid.clone();
            run.result.points = grid
                .into_iter()
                .map(|f| {
                    let mut p = source.result.points[0].clone();
                    p.frequency_hz = f;
                    p.input_impedance_pa_s_per_m3 = [2. + f / 1000., -f / 2000.];
                    p.mouth_pressure_per_source_velocity_pa_s_per_m = [f / 1000., 0.3 + f / 3000.];
                    let d = p.baffled_radiation.as_mut().unwrap();
                    d.far_field_pressure_radius_product_pa_m = d
                        .far_field_angles_degrees
                        .iter()
                        .map(|a| {
                            let scale = 1. - 0.9 * a / 90.;
                            [scale * (1. + f / 1000.), scale * (0.1 + f / 2000.)]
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
fn analytic_linear_complex_observables_have_zero_midpoint_error_and_repeat_consistency() {
    let mut runs = manufactured_linear_sweeps();
    let current = runs.pop().unwrap();
    let report = GuideFrequencyComparison::assess(&current, &runs).unwrap();
    assert_eq!(
        report
            .steps
            .iter()
            .map(|s| s.inserted_points.len())
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(
        report
            .steps
            .iter()
            .map(|s| s.repeated_points.len())
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
    for step in &report.steps {
        assert!(step.repeated_points.iter().all(
            |r| r.numerical_repeat_criterion_met && r.relative_changes.iter().all(|v| *v == 0.)
        ));
        for p in &step.inserted_points {
            assert!(p.relative_prediction_differences.iter().all(|v| *v < 1e-14));
            assert_eq!(p.interpolation_fraction, 0.5);
            assert!(p.absolute_full_width_prediction_difference_degrees.unwrap() < 1e-12);
        }
    }
}

#[test]
fn worst_bracket_uses_inserted_complex_data_and_refuses_failed_repeat_consistency() {
    let mut runs = manufactured_linear_sweeps();
    let mut current = runs.pop().unwrap();
    current.result.points[3]
        .baffled_radiation
        .as_mut()
        .unwrap()
        .far_field_pressure_radius_product_pa_m[10][0] += 5.;
    let report = GuideFrequencyComparison::assess(&current, &runs).unwrap();
    assert_eq!(report.worst_bracket().unwrap(), [3000., 5000.]);
    let mut tied = report.clone();
    for p in &mut tied.steps.last_mut().unwrap().inserted_points {
        p.relative_prediction_differences = [0.5, 0.25, 0.125];
    }
    assert_eq!(tied.worst_bracket().unwrap(), [1000., 3000.]);
    let mut invalid = report.clone();
    invalid.steps[0].repeated_points[0].numerical_repeat_criterion_met = false;
    assert!(invalid.worst_bracket().is_err());
    let mut invalid = report.clone();
    invalid.steps.last_mut().unwrap().inserted_points[0].relative_prediction_differences[0] =
        f64::NAN;
    assert!(invalid.worst_bracket().is_err());
    let mut invalid = report;
    invalid.steps.last_mut().unwrap().inserted_points.clear();
    assert!(invalid.worst_bracket().is_err());
}

#[test]
fn genuine_saved_sweeps_target_the_observed_mouth_discrepancy_without_rewriting_the_band() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/native-guide-frequency-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    bundle.validate().unwrap();
    let current: GuideRun = serde_json::from_str(&bundle.result_json).unwrap();
    let others = bundle
        .related_results
        .iter()
        .map(|r| serde_json::from_str::<GuideRun>(&r.result_json).unwrap())
        .collect::<Vec<_>>();
    let comparison = GuideFrequencyComparison::assess(&current, &others).unwrap();
    let band = comparison.worst_bracket().unwrap();
    assert_eq!(band, [17500., 20000.]);
    let baseline = ProjectDocument::decode(&bundle.input_snapshot_json).unwrap();
    let plan =
        GuideFrequencyPlan::prepare_band(baseline.clone(), current.study_id.clone(), band).unwrap();
    assert_eq!(plan.grids().unwrap()[0], [17500., 18750., 20000.]);
    assert_eq!(
        &plan.document().unwrap().studies[..baseline.studies.len()],
        &baseline.studies
    );
    assert_eq!(current.result.study.frequencies_hz.len(), 21);
    assert_eq!(
        plan.grids().unwrap().iter().map(Vec::len).sum::<usize>(),
        17
    );
}

#[test]
fn nonlinear_inserted_data_repeat_corruption_and_incompatible_families_remain_visible() {
    let mut runs = manufactured_linear_sweeps();
    let mut current = runs.pop().unwrap();
    current.result.points[1]
        .baffled_radiation
        .as_mut()
        .unwrap()
        .far_field_pressure_radius_product_pa_m[10][0] += 0.5;
    current.result.points[0].pressure_rms_pa[0][0] += 0.5;
    let report = GuideFrequencyComparison::assess(&current, &runs).unwrap();
    assert!(!report.steps[1].repeated_points[0].numerical_repeat_criterion_met);
    assert!(report.steps[1].inserted_points[0].relative_prediction_differences[2] > 0.001);
    assert!(GuideFrequencyComparison::assess(&current, &runs[..1]).is_err());
    let mut changed = runs.clone();
    changed[0].input_snapshot_sha256 = "f".repeat(64);
    assert!(GuideFrequencyComparison::assess(&current, &changed).is_err());
    let mut changed = runs.clone();
    changed[0].result.study.air_density_kg_per_m3 += 0.01;
    assert!(GuideFrequencyComparison::assess(&current, &changed).is_err());
    let mut changed = runs.clone();
    changed.push(changed[0].clone());
    assert!(GuideFrequencyComparison::assess(&current, &changed).is_err());
    let mut extremes = runs.clone();
    extremes[1].result.points[0].pressure_rms_pa[0][0] = f64::MAX;
    current.result.points[0].pressure_rms_pa[0][0] = -f64::MAX;
    let report = GuideFrequencyComparison::assess(&current, &extremes).unwrap();
    assert_eq!(report.steps[1].repeated_points[0].relative_changes[0], 2.);
}
