//! Real worker-result comparisons, independent scalar guards and retained evidence.

// Rust guideline compliant 2026-10-09

#[path = "../examples/support/motor_field.rs"]
mod source;
use sonium_sim_speaker_modeling::motor_field::execute;
use sonium_speaker_contract::{
    document::StudyInputs,
    motor_cohort::{Axis, Criteria, Plan, Status, Variation, assess},
};

#[test]
fn real_motor_cohort_keeps_raw_mutual_entries_missing_axes_and_failed_limits_separate() {
    let mut document = source::document().unwrap();
    let Some(StudyInputs::MotorField { study }) = &document.studies[1].inputs else {
        panic!("motor fixture study")
    };
    let adopted_study = study.clone();
    let variations = [Axis::Spatial, Axis::Domain, Axis::Quadrature, Axis::Grading].map(|axis| {
        let mut study = adopted_study.clone();
        match axis {
            Axis::Spatial => study.resolution.subdivisions_per_strip = 5,
            Axis::Domain => study.domain.outer_radius_m = 0.13,
            Axis::Quadrature => study.resolution.quadrature_order = 6,
            Axis::Grading => study.config.exterior_grading_length_m = Some(0.02),
        }
        Variation { axis, study }
    });
    let plan = Plan {
        motor: document.product.motors[0].clone(),
        adopted: adopted_study,
        variations,
        criteria: Criteria {
            relative: 0.01,
            absolute: [0.; 6],
        },
    };
    let adopted = execute(&document, "motor-bh").unwrap();
    let mut originals = vec![document.clone()];
    let companions: Vec<_> = plan
        .variations
        .iter()
        .map(|variation| {
            document.studies[1].inputs = Some(StudyInputs::MotorField {
                study: variation.study.clone(),
            });
            originals.push(document.clone());
            execute(&document, "motor-bh").unwrap()
        })
        .collect();
    let borrowed: Vec<_> = companions.iter().collect();
    let report = assess(&plan, &adopted, &borrowed).unwrap();
    assert_eq!(
        report
            .comparisons
            .iter()
            .filter(|c| c.changes.is_some())
            .count(),
        4
    );
    for (comparison, original) in report.comparisons.iter().zip(&companions) {
        let changes = comparison.changes.as_ref().unwrap();
        assert_eq!(changes[3].observable, "L12");
        assert_eq!(changes[4].observable, "L21");
        assert_eq!(
            changes[3].companion,
            original.parameters.differential_inductance_h[0][1]
        );
        assert_eq!(
            changes[4].companion,
            original.parameters.differential_inductance_h[1][0]
        );
        for change in changes {
            assert_eq!(
                change.absolute_change,
                (change.companion - change.adopted).abs()
            );
            assert_eq!(
                change.met,
                change.absolute_change <= 0.01 * change.adopted.abs()
            );
        }
    }
    let partial = assess(&plan, &adopted, &borrowed[..3]).unwrap();
    assert_eq!(partial.comparisons[3].status, Status::Unassessed);
    assert_ne!(partial.status, Status::Met);
    assert!(assess(&plan, &adopted, &[borrowed[0], borrowed[0]]).is_err());
    // Intentionally permissive test criteria exercise status aggregation only;
    // they are not scientific qualification thresholds.
    let mut isolated = plan.clone();
    isolated.criteria = Criteria {
        relative: 0.,
        absolute: [1e6; 6],
    };
    assert_eq!(
        assess(&isolated, &adopted, &borrowed).unwrap().status,
        Status::Met
    );
    for index in 0..6 {
        isolated.criteria.absolute = [1e6; 6];
        isolated.criteria.absolute[index] = 0.;
        let guarded = assess(&isolated, &adopted, &borrowed).unwrap();
        assert_eq!(guarded.status, Status::Failed, "observable {index}");
        assert!(
            guarded
                .comparisons
                .iter()
                .any(|c| !c.changes.as_ref().unwrap()[index].met)
        );
        assert!(guarded.comparisons.iter().all(|c| {
            c.changes
                .as_ref()
                .unwrap()
                .iter()
                .enumerate()
                .all(|(i, change)| i == index || change.met)
        }));
    }
    // Optional local QA capture retains full originals, never just scalar rows.
    if let Some(path) = std::env::var_os("SONIUM_MOTOR_COHORT_CAPTURE") {
        let folder = std::path::PathBuf::from(path);
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(
            folder.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        std::fs::write(
            folder.join("assessment.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        for (i, result) in std::iter::once(&adopted).chain(&companions).enumerate() {
            std::fs::write(
                folder.join(format!("{i}.result.json")),
                serde_json::to_vec(result).unwrap(),
            )
            .unwrap();
            std::fs::write(
                folder.join(format!("{i}.input.json")),
                serde_json::to_vec(&originals[i]).unwrap(),
            )
            .unwrap();
        }
    }
}
