//! Deterministic adversarial fuzz regression tests for `sonium-sim-pcfan`.
//!
//! Exercises extreme, zero, negative, NaN, Inf, and malformed JSON inputs
//! across `try_evaluate_pc_fan`, `annular_loading_tones`,
//! `modal_loading_amplitude_pa`, and `PcFanConfig` deserialization with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_fem::physics::acoustics::aeroacoustics::RevolvedQuadrature;
use sonium_sim_pcfan::{
    AnnularToneSpec, PcFanConfig, annular_loading_tones, modal_loading_amplitude_pa,
    try_evaluate_pc_fan,
};

fn valid_tone_spec() -> AnnularToneSpec {
    AnnularToneSpec {
        blade_count: 7,
        rpm: 1_500.0,
        thrust_n: 1.5,
        hub_radius_m: 0.018,
        tip_radius_m: 0.054,
        blade_solidity: 0.35,
        strip_count: 4,
        harmonics: vec![1, 2],
        density_kg_m3: 1.2,
        sound_speed_m_s: 343.0,
    }
}

#[test]
fn adversarial_pcfan_configs_fail_gracefully() {
    let base = PcFanConfig::bench_120mm();
    let design = base.default_design_variables();

    // Zero blades.
    let mut cfg = base.clone();
    cfg.blade_count = 0;
    assert!(try_evaluate_pc_fan(&cfg, &design).is_err());

    // Zero, negative, NaN, Inf RPM.
    for bad_rpm in [0.0, -1_200.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut cfg = base.clone();
        cfg.operating_point.rpm = bad_rpm;
        assert!(
            try_evaluate_pc_fan(&cfg, &design).is_err(),
            "rpm={bad_rpm} must return Err"
        );
    }

    // Invalid air density and sound speed.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut cfg = base.clone();
        cfg.operating_point.air_density_kg_m3 = bad;
        assert!(try_evaluate_pc_fan(&cfg, &design).is_err());

        let mut cfg = base.clone();
        cfg.operating_point.speed_of_sound_m_s = bad;
        assert!(try_evaluate_pc_fan(&cfg, &design).is_err());
    }

    // Inverted / non-positive / non-finite dimensions.
    for (hub, tip, shroud) in [
        (0.0, 0.05, 0.06),
        (-0.01, 0.05, 0.06),
        (0.05, 0.04, 0.06),
        (0.02, 0.06, 0.05),
        (f64::NAN, 0.05, 0.06),
        (0.02, f64::INFINITY, 0.06),
    ] {
        let mut cfg = base.clone();
        cfg.dimensions.hub_radius_m = hub;
        cfg.dimensions.blade_tip_radius_m = tip;
        cfg.dimensions.shroud_inner_radius_m = shroud;
        assert!(
            try_evaluate_pc_fan(&cfg, &design).is_err(),
            "invalid radii ({hub}, {tip}, {shroud}) must return Err"
        );
    }
}

#[test]
fn adversarial_annular_fwh_specs_never_panic() {
    let quad = RevolvedQuadrature::new(1e-6, 4).expect("valid quadrature");

    let mut cases: Vec<AnnularToneSpec> = Vec::new();
    let base = valid_tone_spec();

    // 0 blades, overflow harmonic * blades, 0 harmonic, empty harmonics, 0 strips.
    let mut c = base.clone();
    c.blade_count = 0;
    cases.push(c);

    let mut c = base.clone();
    c.blade_count = usize::MAX;
    c.harmonics = vec![2];
    cases.push(c);

    let mut c = base.clone();
    c.harmonics = vec![0];
    cases.push(c);

    let mut c = base.clone();
    c.harmonics.clear();
    cases.push(c);

    let mut c = base.clone();
    c.strip_count = 0;
    cases.push(c);

    // Extreme / non-finite scalars.
    for bad in [0.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = base.clone();
        c.rpm = bad;
        cases.push(c);

        let mut c = base.clone();
        c.density_kg_m3 = bad;
        cases.push(c);

        let mut c = base.clone();
        c.sound_speed_m_s = bad;
        cases.push(c);

        let mut c = base.clone();
        c.blade_solidity = bad;
        cases.push(c);
    }

    let mut c = base.clone();
    c.thrust_n = -1.0;
    cases.push(c);

    let mut c = base.clone();
    c.hub_radius_m = c.tip_radius_m;
    cases.push(c);

    for spec in &cases {
        assert!(
            annular_loading_tones(spec, [1.0, 0.0, 1.0], quad).is_err(),
            "invalid spec must return Err: {spec:?}"
        );
    }

    // Non-finite observer coordinates.
    for obs in [
        [f64::NAN, 0.0, 1.0],
        [0.0, f64::INFINITY, 1.0],
        [0.0, 0.0, f64::NEG_INFINITY],
    ] {
        assert!(annular_loading_tones(&base, obs, quad).is_err());
    }

    // Edge cases of modal_loading_amplitude_pa must not panic or divide 0/0.
    let dc = modal_loading_amplitude_pa(10.0, 0.01, 0.0, 0);
    assert!((dc - 1_000.0).abs() < 1e-12);
    let zero_sol = modal_loading_amplitude_pa(10.0, 0.01, 0.0, 3);
    assert!((zero_sol - 1_000.0).abs() < 1e-12);
    assert!(modal_loading_amplitude_pa(10.0, 0.0, 0.5, 1).is_nan());
    assert!(modal_loading_amplitude_pa(f64::NAN, 0.01, 0.5, 1).is_nan());
}

#[test]
fn malformed_pcfan_json_inputs_fail_without_panicking() {
    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"blade_count\": -5}",
        "{\"blade_count\": 1000000000000000000000000}",
        "{\"operating_point\": {\"rpm\": \"fast\"}}",
    ] {
        let parsed: Result<PcFanConfig, _> = serde_json::from_str(payload);
        assert!(parsed.is_err(), "malformed JSON should fail: {payload}");
    }
}
