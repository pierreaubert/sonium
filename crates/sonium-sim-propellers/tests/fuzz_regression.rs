//! Deterministic adversarial fuzz regression tests for `sonium-sim-propellers`.
//!
//! Exercises zero/negative/NaN/Inf/overflow inputs across
//! `PropellerOperatingEnvelope`, `RotatingDipoleReference`, `PropellerSpectrum`,
//! and `PropellerDesign` with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_fem::physics::acoustics::aeroacoustics::PropellerSource;
use sonium_sim_propellers::{
    EvaluationMode, HarmonicNoise, PropellerDesign, PropellerOperatingCondition,
    PropellerOperatingEnvelope, PropellerSpectrum, RotatingDipoleReference,
};

#[test]
fn adversarial_operating_envelope_inputs_fail_gracefully() {
    let base = PropellerSource::drone_5inch(10_000.0);

    // Zero blades.
    let mut bad = base.clone();
    bad.n_blades = 0;
    assert!(PropellerOperatingEnvelope::try_from_source(bad).is_err());

    // Zero, negative, NaN, Inf scalar fields.
    for v in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.rpm = v;
        assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());

        let mut s = base.clone();
        s.thrust = v;
        assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());

        let mut s = base.clone();
        s.torque = v;
        assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());

        let mut s = base.clone();
        s.density = v;
        assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());

        let mut s = base.clone();
        s.speed_of_sound = v;
        assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());
    }

    // Inverted hub/tip radii.
    let mut s = base.clone();
    s.hub_radius = s.tip_radius;
    assert!(PropellerOperatingEnvelope::try_from_source(s).is_err());

    // Valid envelope with adversarial freestream & off-design conditions (including overflow).
    let env = PropellerOperatingEnvelope::try_from_source(base).expect("valid drone_5inch");
    for bad_v in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e200] {
        assert!(
            env.evaluate(bad_v).is_err(),
            "freestream={bad_v} must return Err"
        );
    }

    let bad_conditions = [
        PropellerOperatingCondition {
            freestream_m_s: -1.0,
            rpm: 10_000.0,
            inflow_angle_rad: 0.0,
            density_kg_m3: 1.225,
            temperature_k: 288.15,
        },
        PropellerOperatingCondition {
            freestream_m_s: 0.0,
            rpm: 1.0e180, // overflows rpm_ratio^2
            inflow_angle_rad: 0.0,
            density_kg_m3: 1.225,
            temperature_k: 288.15,
        },
        PropellerOperatingCondition {
            freestream_m_s: 0.0,
            rpm: f64::NAN,
            inflow_angle_rad: 0.0,
            density_kg_m3: 1.225,
            temperature_k: 288.15,
        },
        PropellerOperatingCondition {
            freestream_m_s: 0.0,
            rpm: 10_000.0,
            inflow_angle_rad: 3.0, // outside [-pi/2, pi/2]
            density_kg_m3: 1.225,
            temperature_k: 288.15,
        },
        PropellerOperatingCondition {
            freestream_m_s: 0.0,
            rpm: 10_000.0,
            inflow_angle_rad: 0.0,
            density_kg_m3: 1.225,
            temperature_k: 0.0,
        },
    ];
    for cond in bad_conditions {
        assert!(
            env.evaluate_condition(cond).is_err(),
            "adversarial condition must return Err: {cond:?}"
        );
    }
}

#[test]
fn adversarial_dipole_and_spectrum_inputs_never_panic() {
    // Harmonic 0, negative/NaN/Inf parameters.
    assert!(
        RotatingDipoleReference::try_from_equatorial_amplitude(0, 500.0, 1.0, 1.0, 1.2, 343.0)
            .is_err()
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            RotatingDipoleReference::try_from_equatorial_amplitude(1, bad, 1.0, 1.0, 1.2, 343.0)
                .is_err()
        );
        assert!(
            RotatingDipoleReference::try_from_equatorial_amplitude(1, 500.0, bad, 1.0, 1.2, 343.0)
                .is_err()
        );
    }

    let dipole =
        RotatingDipoleReference::try_from_equatorial_amplitude(1, 500.0, 1.0, 1.0, 1.2, 343.0)
            .expect("valid dipole");
    for bad_theta in [-0.1, 4.0, f64::NAN, f64::INFINITY] {
        assert!(dipole.peak_pressure_pa(bad_theta).is_err());
    }
    assert!(dipole.complex_pressure_pa(0.001, 1.0, 0.0).is_err()); // near field k*r < 1
    assert!(dipole.complex_pressure_pa(10.0, 1.0, f64::NAN).is_err());

    // Malformed spectrum and bands.
    let bad_spec = PropellerSpectrum::from_harmonics(vec![HarmonicNoise {
        harmonic: 1,
        frequency_hz: f64::NAN,
        base_pressure_pa: 1.0,
        pressure_pa: 1.0,
        amplitude_reduction: 1.0,
    }]);
    assert!(bad_spec.try_a_weighted_mean_square_pressure_in_band(20.0, 20_000.0).is_err());
    assert!(bad_spec.try_a_weighted_spl_in_band(20.0, 20_000.0).is_err());

    // Infinite/NaN frequency in source model must not produce NaN reduction.
    let mut source = PropellerSource::drone_5inch(10_000.0);
    source.rpm = f64::INFINITY;
    let spec = PropellerDesign::toroidal_serrated(source).spectrum(2, EvaluationMode::FastSurrogate);
    assert!(spec.harmonics.iter().all(|h| h.amplitude_reduction.is_finite()));

    // Malformed JSON for PropellerSpectrum.
    for payload in ["", "{}", "null", "{\"harmonics\": \"bad\"}"] {
        let parsed: Result<PropellerSpectrum, _> = serde_json::from_str(payload);
        assert!(parsed.is_err());
    }
}
