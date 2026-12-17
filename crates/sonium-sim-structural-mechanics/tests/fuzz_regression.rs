//! Deterministic adversarial fuzz regression tests for `sonium-sim-structural-mechanics`.
//!
//! Exercises zero, negative, NaN, Inf, and malformed JSON inputs across
//! `Beam2DStudy`, `Plate2DStudy`, `BucklingStudy`, and `BracketStudy`,
//! verifying graceful `Err` or finite outputs with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_sim_structural_mechanics::{
    Beam2DStudy, BracketStudy, BucklingStudy, Plate2DStudy, run_beam2d_modal, run_beam2d_static,
    run_linear_buckling, run_plate2d_static,
};

#[test]
fn adversarial_beam_studies_never_panic_or_produce_nan() {
    let base = Beam2DStudy::introductory();

    // Zero tip load is explicitly valid and must return finite 0.0 relative error (no 0/0 NaN).
    let mut zero_load = base.clone();
    zero_load.vertical_tip_force_n = 0.0;
    let res = run_beam2d_static(&zero_load).expect("zero load beam static succeeds");
    assert!(res.tip_deflection_m.abs() < 1e-15);
    assert!(res.analytical_relative_error.is_finite());
    assert!(res.strain_energy_j.is_finite());

    // Zero elements or zero modal_modes must return Err.
    let mut bad = base.clone();
    bad.geometry.elements = 0;
    assert!(run_beam2d_static(&bad).is_err());
    assert!(run_beam2d_modal(&bad).is_err());

    let mut bad = base.clone();
    bad.modal_modes = 0;
    assert!(run_beam2d_static(&bad).is_err());
    assert!(run_beam2d_modal(&bad).is_err());

    // Invalid material / geometry / load scalars.
    for v in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.geometry.length_m = v;
        assert!(run_beam2d_static(&s).is_err());

        let mut s = base.clone();
        s.material.youngs_modulus_pa = v;
        assert!(run_beam2d_static(&s).is_err());

        let mut s = base.clone();
        s.material.density_kg_m3 = v;
        assert!(run_beam2d_modal(&s).is_err());
    }

    for nu in [-1.0, 0.5, 0.9, f64::NAN, f64::INFINITY] {
        let mut s = base.clone();
        s.material.poisson_ratio = nu;
        assert!(run_beam2d_static(&s).is_err());
    }

    for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.vertical_tip_force_n = f;
        assert!(run_beam2d_static(&s).is_err());
    }
}

#[test]
fn adversarial_plate_and_buckling_studies_fail_gracefully() {
    let base_plate = Plate2DStudy::introductory();

    // Negative downward pressure must succeed with non-negative finite relative error.
    let mut neg_plate = base_plate.clone();
    neg_plate.geometry.nx = 4;
    neg_plate.geometry.ny = 4;
    neg_plate.pressure_amplitude_pa = -1.0e5;
    let res = run_plate2d_static(&neg_plate).expect("negative pressure succeeds");
    assert!(res.load_integration_relative_error >= 0.0);
    assert!(res.load_integration_relative_error.is_finite());

    // Invalid plate meshes (odd or < 2) and invalid scalars.
    for (nx, ny) in [(0, 4), (4, 0), (1, 4), (3, 4), (4, 5)] {
        let mut s = base_plate.clone();
        s.geometry.nx = nx;
        s.geometry.ny = ny;
        assert!(run_plate2d_static(&s).is_err());
    }

    for bad in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base_plate.clone();
        s.pressure_amplitude_pa = bad;
        assert!(run_plate2d_static(&s).is_err());
    }

    // Invalid buckling studies.
    let base_buckling = BucklingStudy::introductory();
    for elems in [0, 1] {
        let mut s = base_buckling.clone();
        s.geometry.elements = elems;
        assert!(run_linear_buckling(&s).is_err());
    }
    for bad in [0.0, -10.0, f64::NAN, f64::INFINITY] {
        let mut s = base_buckling.clone();
        s.youngs_modulus_pa = bad;
        assert!(run_linear_buckling(&s).is_err());

        let mut s = base_buckling.clone();
        s.geometry.length_m = bad;
        assert!(run_linear_buckling(&s).is_err());
    }
}

#[test]
fn malformed_structural_json_inputs_fail_without_panicking() {
    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"geometry\": {\"elements\": -3}}",
        "{\"material\": {\"youngs_modulus_pa\": \"steel\"}}",
    ] {
        assert!(serde_json::from_str::<Beam2DStudy>(payload).is_err());
        assert!(serde_json::from_str::<Plate2DStudy>(payload).is_err());
        assert!(serde_json::from_str::<BracketStudy>(payload).is_err());
    }
}
