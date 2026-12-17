//! Deterministic adversarial fuzzing and regression tests for `sonium-sim-speaker-modeling`.
//!
//! Exercises zero, negative, extreme, NaN, and Inf physical parameters across
//! Thiele-Small extraction, impedance modeling, enclosure/port models, piston
//! radiation, power ledgers, and JSON parsing. Every call must return `Err` or
//! finite output with zero panics and zero hangs.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_speaker_modeling::ts_extraction::{
    AddedMassSweep, ExtractionInputs, ImpedancePoint, ImpedanceSweep, ThieleSmallEstimate,
    estimate_thiele_small, model_free_air_impedance,
};
use sonium_sim_speaker_modeling::{
    AcousticMedium, BoundaryLayerSpec, DriverGeometry, EnclosureSpec, MovingSystemSpec,
    PassiveRadiatorSpec, PortSpec, PowerLedger, PowerLedgerTolerance, SpeakerDriverStudy,
    VoiceCoilSpec, baffled_piston_directivity, baffled_piston_far_field_pressure,
    baffled_piston_mechanical_radiation_impedance, sound_pressure_level_db,
};

const ADVERSARIAL_F64S: &[f64] = &[
    0.0,
    -0.0,
    -1.0,
    -1.0e300,
    f64::MIN_POSITIVE,
    1.0e-300,
    1.0e150,
    1.0e300,
    f64::MAX,
    f64::MIN,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

#[test]
fn fuzz_voice_coil_moving_system_and_medium_never_panic() {
    for &val in ADVERSARIAL_F64S {
        let vc = VoiceCoilSpec {
            resistance_ohm: val,
            inductance_h: val,
            bl_tm: val,
            active_turns: val,
        };
        let _ = vc.validate();
        let _ = vc.try_as_electrodynamic_coupling();
        let _ = vc.try_as_linear_voice_coil();

        let ms = MovingSystemSpec {
            moving_mass_kg: val,
            mechanical_resistance_kg_per_s: val,
            stiffness_n_per_m: val,
            xmax_m: Some(val),
        };
        let _ = ms.validate();
        if let Ok(fs) = ms.try_resonance_hz() {
            assert!(fs.is_finite() && fs > 0.0);
        }
        if let Ok(zm) = ms.try_mechanical_impedance(100.0) {
            assert!(zm.re.is_finite() && zm.im.is_finite());
        }

        let med = AcousticMedium {
            density_kg_per_m3: val,
            sound_speed_m_per_s: val,
            dynamic_viscosity_pa_s: val,
            thermal_diffusivity_m2_per_s: val,
        };
        let _ = med.validate();
        let _ = BoundaryLayerSpec::at_frequency(val, AcousticMedium::standard_air());
    }
}

#[test]
fn fuzz_enclosure_port_and_piston_radiation_never_panic() {
    let air = AcousticMedium::standard_air();
    for &val in ADVERSARIAL_F64S {
        let port = PortSpec {
            radius_m: val,
            length_m: 0.1,
            end_correction_m: 0.01,
            resistance_pa_s_per_m3: 0.0,
        };
        if let Ok(z) = port.acoustic_impedance(100.0, air) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }

        let pr = PassiveRadiatorSpec {
            area_m2: val,
            moving_mass_kg: 0.05,
            compliance_m_per_n: 0.001,
            resistance_kg_per_s: 0.0,
        };
        if let Ok(z) = pr.acoustic_impedance(100.0) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }

        let sealed = EnclosureSpec::Sealed {
            volume_m3: val,
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        };
        if let Ok(z) = sealed.acoustic_impedance(100.0, air) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }

        let vented = EnclosureSpec::Vented {
            volume_m3: 0.02,
            port: PortSpec {
                radius_m: 0.025,
                length_m: val,
                end_correction_m: 0.0,
                resistance_pa_s_per_m3: 0.0,
            },
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        };
        let _ = vented.tuning_frequency_hz(air);
        if let Ok(z) = vented.acoustic_impedance(val, air) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }

        if let Ok(zr) = baffled_piston_mechanical_radiation_impedance(val, 1000.0, air) {
            assert!(zr.re.is_finite() && zr.im.is_finite());
        }
        if let Ok(d) = baffled_piston_directivity(0.05, 1000.0, val, air) {
            assert!(d.is_finite());
        }
        if let Ok(p) = baffled_piston_far_field_pressure(
            0.05,
            1000.0,
            Complex64::new(val, 0.0),
            1.0,
            0.0,
            air,
        ) {
            assert!(p.re.is_finite() && p.im.is_finite());
        }
        let _ = sound_pressure_level_db(val);
    }

    // Mutated study with adversarial voice coil / moving system / frequency.
    let mut study = SpeakerDriverStudy::detailed_frequency_domain_driver();
    for &val in ADVERSARIAL_F64S {
        study.voice_coil.resistance_ohm = val;
        if let Ok(z) = study.try_small_signal_impedance(100.0) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }
        if let Ok(resp) = study.try_small_signal_response_at(100.0, Complex64::new(val, 0.0)) {
            assert!(resp.impedance.re.is_finite() && resp.coil_velocity.re.is_finite());
        }
    }
}

#[test]
fn fuzz_ts_extraction_regression_empty_unsorted_and_huge_phase_never_panic_or_hang() {
    // Regression: empty sweep must return Err, never panic.
    let empty = ImpedanceSweep { points: vec![] };
    assert!(empty.complex_at(100.0).is_err());
    assert!(empty.magnitude_at(100.0).is_err());
    assert!(empty.resonance_peak().is_err());

    // Regression: huge phase_deg must unwrap in O(1), never hang in a while loop.
    let huge_phase = ImpedanceSweep {
        points: vec![
            ImpedancePoint {
                frequency_hz: 20.0,
                magnitude_ohm: 6.0,
                phase_deg: 0.0,
            },
            ImpedancePoint {
                frequency_hz: 50.0,
                magnitude_ohm: 30.0,
                phase_deg: 1.0e20,
            },
            ImpedancePoint {
                frequency_hz: 200.0,
                magnitude_ohm: 7.0,
                phase_deg: -1.0e20,
            },
        ],
    };
    if let Ok(z) = huge_phase.complex_at(35.0) {
        assert!(z.re.is_finite() && z.im.is_finite());
    }
    let _ = huge_phase.resonance_peak();

    // Regression: unsorted sweep must return Err, never panic in clamp().
    let unsorted = ImpedanceSweep {
        points: vec![
            ImpedancePoint {
                frequency_hz: 200.0,
                magnitude_ohm: 6.0,
                phase_deg: 0.0,
            },
            ImpedancePoint {
                frequency_hz: 50.0,
                magnitude_ohm: 40.0,
                phase_deg: 0.0,
            },
            ImpedancePoint {
                frequency_hz: 20.0,
                magnitude_ohm: 7.0,
                phase_deg: 0.0,
            },
        ],
    };
    assert!(unsorted.resonance_peak().is_err());

    // Regression: NaN/Inf air density or sound speed must be rejected cleanly.
    let inputs = ExtractionInputs {
        free_air: huge_phase.clone(),
        sd_m2: 0.01,
        re_dc_ohm: Some(6.0),
        added_mass: Some(AddedMassSweep {
            added_mass_kg: 0.01,
            sweep: huge_phase,
        }),
        air_density_kg_per_m3: f64::NAN,
        sound_speed_m_per_s: f64::INFINITY,
    };
    assert!(estimate_thiele_small(&inputs).is_err());

    // Adversarial text exports.
    for text in [
        "",
        "not numeric\n",
        "100 NaN 0\n",
        "0 8 0\n",
        "-10 8 0\n",
        "100 8 0\n100 8 0\n",
    ] {
        assert!(ImpedanceSweep::parse_text_export(text).is_err());
    }

    // Adversarial model_free_air_impedance inputs.
    for &val in ADVERSARIAL_F64S {
        let est = ThieleSmallEstimate {
            re_ohm: val,
            fs_hz: 40.0,
            qms: 3.0,
            qes: 0.5,
            qts: 0.43,
            le_h: val,
            mms_kg: Some(val),
            cms_m_per_n: Some(val),
            vas_m3: None,
            bl_tm: Some(val),
            rms_kg_per_s: Some(val),
            fit_residual_max_fraction_10_500hz: None,
        };
        if let Ok(z) = model_free_air_impedance(&est, val) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }
    }
}

#[test]
fn fuzz_power_ledger_and_json_deserialization() {
    for &val in ADVERSARIAL_F64S {
        let _ = PowerLedger::from_components(val, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let _ = PowerLedger::from_components(1.0, val, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        if let Ok(ledger) = PowerLedger::from_components(1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0) {
            let _ = ledger.close(PowerLedgerTolerance {
                absolute_w: val,
                relative: val,
            });
        }
    }

    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"Sealed\": {\"volume_m3\": -1.0}}",
        "{\"points\": [{\"frequency_hz\": \"bad\"}]}",
    ] {
        let _ = serde_json::from_str::<SpeakerDriverStudy>(payload);
        let _ = serde_json::from_str::<EnclosureSpec>(payload);
        let _ = serde_json::from_str::<DriverGeometry>(payload);
        let _ = serde_json::from_str::<ImpedanceSweep>(payload);
        let _ = serde_json::from_str::<ThieleSmallEstimate>(payload);
        let _ = serde_json::from_str::<PowerLedger>(payload);
    }
}
