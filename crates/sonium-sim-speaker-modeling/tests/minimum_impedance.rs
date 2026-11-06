//! Physical minimum impedance limits must reject low values and accept higher values.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::{
    CoupledProductConstraintReport, CoupledProductLimits, CoupledProductMetrics,
};

#[test]
fn minimum_impedance_is_a_lower_bound_and_missing_evidence_stays_infeasible() {
    let limits = CoupledProductLimits {
        minimum_impedance_real_ohm: Some(3.),
        ..Default::default()
    };
    for (value, feasible, margin) in [
        (Some(2.), false, Some(-1.)),
        (Some(3.), true, Some(0.)),
        (Some(4.), true, Some(1.)),
        (None, false, None),
    ] {
        let metrics = CoupledProductMetrics {
            minimum_impedance_real_ohm: value,
            ..Default::default()
        };
        let report = CoupledProductConstraintReport::evaluate(&metrics, &limits).unwrap();
        assert_eq!(report.feasible, feasible, "minimum 3 Ω, observed {value:?}");
        if let Some(margin) = margin {
            assert_eq!(report.margins, [margin]);
        } else {
            assert!(report.margins[0] < 0.);
        }
    }
}
