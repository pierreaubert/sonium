//! Frozen controls and manufactured quadrature families, not physics validation.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideRun, MouthTermination},
    guide_quadrature::{QuadratureKind, QuadraturePlan, assess},
    guide_report::GuideReportBundle,
};

fn plan() -> QuadraturePlan {
    QuadraturePlan {
        schema_version: 2,
        kind: QuadratureKind::GuideQuadratureRefinement,
        baseline: ProjectDocument::decode(include_str!(
            "../../../../reference/speaker/l150/guide-campaign-demo.json"
        ))
        .unwrap(),
        study_id: "ring-p1-v2".into(),
        relative_tolerance: 0.001,
        hemisphere_orders: [48, 64, 128],
    }
}

#[test]
fn independent_orders_preserve_every_other_control_and_existing_studies() {
    let plan = plan();
    let doc = plan.document().unwrap();
    let original = &plan.baseline.studies[1];
    assert_eq!(
        doc.studies[..plan.baseline.studies.len()],
        plan.baseline.studies
    );
    assert_eq!(
        plan.controls().unwrap(),
        [
            [6, 192, 64],
            [12, 96, 64],
            [12, 192, 48],
            [12, 192, 64],
            [12, 192, 128],
            [12, 384, 64],
            [24, 192, 64]
        ]
    );
    for (i, orders) in plan.controls().unwrap().into_iter().enumerate() {
        let mut spec = doc.studies[plan.baseline.studies.len() + i].clone();
        assert_eq!(spec.study.id, plan.case_study_id(i).unwrap());
        let Some(StudyInputs::ResolvedGuide { study }) = &mut spec.inputs else {
            panic!("guide inputs missing")
        };
        let MouthTermination::InfiniteRigidBaffle { quadrature: q } = &mut study.mouth_termination
        else {
            panic!("baffle missing")
        };
        assert_eq!(
            [q.radial_order, q.azimuth_order, q.hemisphere_order],
            orders
        );
        q.radial_order = 12;
        q.azimuth_order = 192;
        q.hemisphere_order = 64;
        spec.study.id = original.study.id.clone();
        assert_eq!(&spec, original);
    }
    let roundtrip: QuadraturePlan =
        serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
    assert_eq!(
        plan.fingerprint().unwrap(),
        roundtrip.fingerprint().unwrap()
    );
    let mut changed = plan.clone();
    changed.relative_tolerance = 0.002;
    assert_ne!(plan.fingerprint().unwrap(), changed.fingerprint().unwrap());
}

#[test]
fn unsupported_bounds_versions_sources_and_collisions_fail_closed() {
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, 1.01] {
        let mut p = plan();
        p.relative_tolerance = tolerance;
        assert!(p.document().is_err());
    }
    for orders in [
        [16, 64, 129],
        [64, 64, 128],
        [80, 64, 128],
        [48, 63, 128],
        [15, 64, 128],
        [usize::MAX, 64, 128],
    ] {
        let mut p = plan();
        p.hemisphere_orders = orders;
        assert!(p.document().is_err());
    }
    let mut p = plan();
    p.schema_version = 3;
    assert!(p.document().is_err());
    let mut p = plan();
    p.study_id = "guide-local".into();
    assert!(p.document().is_err());
    for orders in [
        [7, 192, 64],
        [12, 32, 64],
        [12, 192, 128],
        [13, 192, 64],
        [12, 193, 64],
        [12, 192, 33],
    ] {
        let mut p = plan();
        let Some(StudyInputs::ResolvedGuide { study }) = &mut p.baseline.studies[1].inputs else {
            panic!("guide missing")
        };
        let MouthTermination::InfiniteRigidBaffle { quadrature: q } = &mut study.mouth_termination
        else {
            panic!("baffle missing")
        };
        [q.radial_order, q.azimuth_order, q.hemisphere_order] = orders;
        assert!(p.document().is_err());
    }
    let mut p = plan();
    let mut collision = p.baseline.studies[1].clone();
    collision.study.id = "guide-quadrature-0-q5".into();
    p.baseline.studies.push(collision);
    assert_eq!(p.case_study_id(0).unwrap(), "guide-quadrature-1-q0");
    assert!(p.case_study_id(7).is_err());
    p.baseline.studies[1].study.enabled = false;
    assert!(p.document().is_err());
}

// Reusing one valid retained field at every order intentionally manufactures a
// zero-change family. It tests binding/assessment logic, not numerical convergence.
fn manufactured() -> (QuadraturePlan, Vec<GuideRun>) {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/native-guide-campaign-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let source: GuideRun = serde_json::from_str(&bundle.result_json).unwrap();
    let mut p = plan();
    p.baseline.studies[1].inputs = Some(StudyInputs::ResolvedGuide {
        study: source.result.study.clone(),
    });
    let doc = p.document().unwrap();
    let hash = |v: &[u8]| format!("{:x}", Sha256::digest(v));
    let input = hash(&serde_json::to_vec_pretty(&doc).unwrap());
    let canonical = hash(&serde_json::to_vec(&doc).unwrap());
    let runs = (0..7)
        .map(|i| {
            let mut r = source.clone();
            r.study_id = p.case_study_id(i).unwrap();
            r.input_snapshot_sha256 = input.clone();
            r.canonical_document_sha256 = canonical.clone();
            let Some(StudyInputs::ResolvedGuide { study }) =
                &doc.studies[p.baseline.studies.len() + i].inputs
            else {
                panic!("guide missing")
            };
            r.result.study = study.clone();
            r
        })
        .collect();
    (p, runs)
}

#[test]
fn manufactured_zero_change_and_frozen_family_rejections() {
    let (p, mut runs) = manufactured();
    runs.reverse();
    let report = assess(&p, &runs).unwrap();
    assert_eq!(report.axes.len(), 3);
    for axis in &report.axes {
        assert!(axis.sampled_criterion_met);
        assert_eq!(axis.steps.len(), 2);
        assert!(
            axis.steps
                .iter()
                .flatten()
                .all(|s| s.relative_changes == [0.; 7])
        );
    }
    assert!(report.scope.contains("No accepted design"));
    assert!(assess(&p, &runs[..6]).is_err());
    let original = runs[0].clone();
    runs[0] = runs[1].clone();
    assert!(assess(&p, &runs).is_err());
    runs[0] = original.clone();
    runs[0].input_snapshot_sha256 = "f".repeat(64);
    assert!(assess(&p, &runs).is_err());
    runs[0] = original.clone();
    runs[0].canonical_document_sha256 = "f".repeat(64);
    assert!(assess(&p, &runs).is_err());
    runs[0] = original.clone();
    runs[0].result.study.rigid_walls = !runs[0].result.study.rigid_walls;
    assert!(assess(&p, &runs).is_err());
    runs[0] = original.clone();
    runs[0].result.points[0].pressure_rms_pa[0][0] = f64::NAN;
    assert!(assess(&p, &runs).is_err());
    runs[0] = original;
    // The input-impedance observable is independently retained by the envelope.
    // This manufactured perturbation tests failure visibility, not physical validity.
    runs[0].result.points[0].input_impedance_pa_s_per_m3[0] *= 1.1;
    let report = assess(&p, &runs).unwrap();
    assert!(!report.axes[0].sampled_criterion_met);
    assert!(report.axes[0].steps[1][0].relative_changes[3] > p.relative_tolerance);
    assert!(report.axes[1].sampled_criterion_met && report.axes[2].sampled_criterion_met);
}
