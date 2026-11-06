//! Original saved ring ladders, common physical probes and unavailable-axis behavior.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    guide::GuideRun,
    guide_field::GuideField,
    guide_field_refinement::assess_recovered_fields,
    guide_report::{GuideReportBundle, assess_discretization},
};

fn originals() -> (GuideRun, Vec<GuideRun>) {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/native-guide-campaign-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    bundle.validate().unwrap();
    (
        serde_json::from_str(&bundle.result_json).unwrap(),
        bundle
            .related_results
            .iter()
            .map(|s| serde_json::from_str(&s.result_json).unwrap())
            .collect(),
    )
}

#[test]
fn recovered_ladders_use_identical_interior_physical_probes_and_keep_each_frequency_and_cut() {
    let (current, others) = originals();
    let original = assess_discretization(&current, &others);
    let report = assess_recovered_fields(&current, &others).unwrap();
    assert_eq!(
        report.probes_rz_m.len() + report.excluded_probes_rz_m.len(),
        288
    );
    assert!(report.probes_rz_m.len() > 100 && report.excluded_probes_rz_m.len() > 50);
    assert_eq!(report.axial_cuts_m.len(), 4);
    for run in std::iter::once(&current).chain(&others) {
        let field = GuideField::from_run(run, 0).unwrap();
        for &point in &report.probes_rz_m {
            let (id, bary) = field.locate_strict(point).unwrap().unwrap();
            let sample = field.sample(id, bary).unwrap();
            for (actual, expected) in sample.position_rz_m.into_iter().zip(point) {
                assert!((actual - expected).abs() < 1e-14)
            }
        }
    }
    for (axis, original) in [
        (&report.pressure, original.pressure),
        (&report.velocity, original.velocity),
    ] {
        assert!(axis.unavailable_reason.is_none());
        let ladder = axis.comparison.as_ref().unwrap();
        assert_eq!(
            ladder
                .levels
                .iter()
                .map(|l| l.study_id.clone())
                .collect::<Vec<_>>(),
            original.assessment.unwrap().study_ids
        );
        for step in &ladder.successive_changes {
            assert_eq!(step.len(), 6);
            for change in step {
                assert!(
                    change
                        .probe_relative_changes
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.)
                );
                assert_eq!(change.axial_cut_relative_changes.len(), 4);
            }
        }
        for level in &ladder.levels {
            assert_eq!(level.points.len(), 6);
            for point in &level.points {
                assert_eq!(
                    point
                        .axial_cuts
                        .iter()
                        .map(|c| c.axial_m)
                        .collect::<Vec<_>>(),
                    report.axial_cuts_m
                );
                assert!(
                    point
                        .probe_rms_norms
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.)
                );
            }
        }
    }
    // These remain diagnostics: no new criterion is serialized or assigned.
    let value = serde_json::to_value(&report).unwrap();
    assert!(!value.to_string().contains("criterion_met"));
    assert_eq!(
        assess_discretization(&current, &others).velocity.status(),
        "failed"
    );
    assert_eq!(
        assess_discretization(&current, &others).pressure.status(),
        "met"
    );
}

#[test]
fn missing_axis_invalid_source_and_ambiguous_level_identity_cannot_fabricate_field_evidence() {
    let (mut current, mut others) = originals();
    let ids = assess_discretization(&current, &others);
    let fine_velocity = ids.velocity.assessment.unwrap().study_ids[2].clone();
    let partial = others
        .iter()
        .filter(|r| r.study_id != fine_velocity)
        .cloned()
        .collect::<Vec<_>>();
    let report = assess_recovered_fields(&current, &partial).unwrap();
    assert!(report.pressure.comparison.is_some());
    assert!(report.velocity.comparison.is_none() && report.velocity.unavailable_reason.is_some());
    let ids = ids.pressure.assessment.unwrap().study_ids;
    others
        .iter_mut()
        .find(|r| r.study_id == ids[0])
        .unwrap()
        .study_id = ids[2].clone();
    assert!(
        assess_recovered_fields(&current, &others)
            .unwrap_err()
            .contains("Ambiguous")
    );
    current.result.points[0].pressure_rms_pa.pop();
    assert!(assess_recovered_fields(&current, &partial).is_err());
}
