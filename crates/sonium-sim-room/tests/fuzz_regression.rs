//! Deterministic adversarial fuzzing and regression tests for `sonium-sim-room`.
//!
//! Exercises extreme, zero, negative, NaN, and Inf parameters across room-mode
//! references, fast-hybrid solver configs, Eyring decay constraints, spatial
//! metrics, frequency segment merging, scenario validation, and JSON parsing.
//! Every call must either return a clean `Err` or safe finite output with zero panics.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_room::fast_room::{
    FastRoomConfig, rigid_shoebox_mode_frequency_reference,
    rigid_shoebox_zero_mode_pressure_reference, run_fast_hybrid_with_config,
    run_modal_convergence_with_config, sample_fast_hybrid_field_with_config,
};
use sonium_sim_room::hf_extension::{try_extend_to_full_range, try_extend_to_full_range_with_room};
use sonium_sim_room::room_metrics::{
    SpatialMetricSeries, peak_pressure_to_spl, spl_to_peak_pressure,
};
use sonium_sim_room::roomeq_config_gen::{FemDiagnosticsMetadata, FemFrequencyDiagnosticsMetadata};
use sonium_sim_room::scenarios::all_scenarios;
use sonium_sim_room::treatment_optimization::TreatmentDecayConstraint;
use sonium_sim_room::{FrequencyProvenance, SimulationOutput};
use sonium_xem::{Point3D, RectangularRoom, RoomGeometry, RoomSimulation, Source, SurfaceConfig};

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

fn valid_sim() -> RoomSimulation {
    let mut sim = RoomSimulation::new(
        RoomGeometry::Rectangular(RectangularRoom::new(4.0, 5.0, 2.8)),
        vec![Source::omnidirectional(Point3D::new(1.0, 1.0, 1.0), 1.0).with_name("s0".into())],
        vec![Point3D::new(2.5, 3.0, 1.2)],
    );
    sim.frequencies = vec![50.0, 200.0];
    sim
}

#[test]
fn fuzz_shoebox_references_never_panic_and_return_finite_or_err() {
    for &x in ADVERSARIAL_F64S {
        for &y in &[0.0, 1.0, 1.0e200, f64::NAN, f64::INFINITY] {
            for &c in &[0.0, -343.0, 343.0, 1.0e200, f64::NAN, f64::INFINITY] {
                if let Ok(freq) = rigid_shoebox_mode_frequency_reference([x, y, 2.5], [1, 2, 3], c)
                {
                    assert!(freq.is_finite() && freq >= 0.0, "non-finite mode freq: {freq}");
                }
                if let Ok(p) = rigid_shoebox_zero_mode_pressure_reference([x, y, 2.5], 100.0, c) {
                    assert!(p.re.is_finite() && p.im.is_finite(), "non-finite zero-mode p: {p:?}");
                }
            }
        }
        if let Ok(p) = rigid_shoebox_zero_mode_pressure_reference([4.0, 5.0, 3.0], x, 343.0) {
            assert!(p.re.is_finite() && p.im.is_finite());
        }
    }
}

#[test]
fn fuzz_fast_hybrid_adversarial_configs_and_inputs_never_panic() {
    let base = valid_sim();

    // Adversarial FastRoomConfig values including huge image_order and non-finite fields.
    let bad_configs = [
        FastRoomConfig {
            image_order: 0,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            image_order: usize::MAX,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            image_order: 100_000,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            modal_damping_floor: 0.0,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            modal_damping_floor: f64::NAN,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            modal_frequency_margin: f64::INFINITY,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            max_path_time: -1.0,
            ..FastRoomConfig::default()
        },
        FastRoomConfig {
            min_transition_hz: 500.0,
            max_transition_hz: 100.0,
            ..FastRoomConfig::default()
        },
    ];
    for cfg in &bad_configs {
        assert!(run_fast_hybrid_with_config(&base, cfg).is_err());
    }

    // Extreme room dimensions, sound speeds, frequencies, positions, and surface configs.
    for &val in ADVERSARIAL_F64S {
        let mut sim = valid_sim();
        sim.room = RoomGeometry::Rectangular(RectangularRoom::new(val, 4.0, 2.8));
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }

        let mut sim = valid_sim();
        sim.speed_of_sound = val;
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }

        let mut sim = valid_sim();
        sim.frequencies = vec![val];
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }

        let mut sim = valid_sim();
        sim.sources[0].position = Point3D::new(val, 1.0, 1.0);
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }

        let mut sim = valid_sim();
        sim.listening_positions[0] = Point3D::new(2.0, val, 1.0);
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }

        let mut sim = valid_sim();
        sim.boundaries.floor = SurfaceConfig::Absorption { coefficient: val };
        if let Ok(out) = run_fast_hybrid_with_config(&sim, &FastRoomConfig::default()) {
            assert!(out.validate_layout().is_ok());
        }
    }

    // Empty frequencies must be rejected cleanly.
    let mut empty_freq = valid_sim();
    empty_freq.frequencies.clear();
    assert!(run_fast_hybrid_with_config(&empty_freq, &FastRoomConfig::default()).is_err());

    // Extreme cutoffs in modal convergence must not hang or panic.
    assert!(
        run_modal_convergence_with_config(
            &base,
            &FastRoomConfig::default(),
            0,
            0,
            50.0,
            [1.0e12, 2.0e12, 3.0e12],
            0.1,
            1.0e-6,
        )
        .is_err()
    );
    assert!(
        sample_fast_hybrid_field_with_config(
            &base,
            &FastRoomConfig::default(),
            99,
            100.0,
            &[Point3D::new(1.0, 1.0, 1.0)],
        )
        .is_err()
    );
}

#[test]
fn fuzz_eyring_decay_constraint_and_room_metrics_never_panic() {
    for &v in ADVERSARIAL_F64S {
        let _ = TreatmentDecayConstraint::new(v, 50.0, 5.0, vec![2.0], 0.0, None, None);
        let _ = TreatmentDecayConstraint::new(50.0, v, 5.0, vec![2.0], 0.0, None, None);
        let _ = TreatmentDecayConstraint::new(50.0, 50.0, v, vec![2.0], 0.0, None, None);
        let _ = TreatmentDecayConstraint::new(50.0, 50.0, 5.0, vec![v], 0.0, None, None);
        let _ = TreatmentDecayConstraint::new(50.0, 50.0, 5.0, vec![2.0], v, None, None);

        let spl = peak_pressure_to_spl(Complex64::new(v, 0.0));
        assert!(spl.is_finite(), "peak_pressure_to_spl({v}) returned non-finite {spl}");
        if let Ok(p) = spl_to_peak_pressure(v, 0.0) {
            assert!(p.re.is_finite() && p.im.is_finite());
        }
    }

    // Valid constraint must reject out-of-range treatments.
    let decay = TreatmentDecayConstraint::new(60.0, 94.0, 10.0, vec![5.0, 3.0], 0.0, None, None)
        .expect("valid constraint");
    for bad in [
        vec![],
        vec![0.5],
        vec![-0.1, 0.5],
        vec![1.1, 0.5],
        vec![f64::NAN, 0.5],
        vec![f64::INFINITY, 0.5],
    ] {
        assert!(decay.predict_rt60(&bad).is_err());
    }

    // SpatialMetricSeries with adversarial pressures and grids.
    assert!(SpatialMetricSeries::from_listener_pressures(&[], &[]).is_err());
    assert!(
        SpatialMetricSeries::from_listener_pressures(
            &[100.0],
            &[vec![Complex64::new(f64::NAN, 0.0)]],
        )
        .is_err()
    );
    assert!(
        SpatialMetricSeries::from_listener_pressures(
            &[100.0],
            &[vec![Complex64::new(1.0e250, 0.0)]],
        )
        .is_err()
    );
}

#[test]
fn fuzz_simulation_output_merge_hf_extension_and_json_parsing() {
    let bad_output = SimulationOutput {
        frequencies: vec![200.0, 100.0],
        pressures: vec![vec![vec![Complex64::new(f64::NAN, 0.0); 2]]],
        source_names: vec!["../bad".into()],
        provenance: vec![FrequencyProvenance::Solved],
    };
    assert!(bad_output.validate_layout().is_err());
    assert!(try_extend_to_full_range(&bad_output).is_err());
    assert!(try_extend_to_full_range_with_room(&bad_output, &valid_sim()).is_err());
    assert!(SimulationOutput::merge_frequency_segments(bad_output.clone(), bad_output.clone()).is_err());
    assert!(
        SimulationOutput::merge_frequency_segments_with_overlap(bad_output.clone(), bad_output)
            .is_err()
    );

    // Mutate a scenario with adversarial values and verify validate() rejects cleanly.
    let mut scenario = all_scenarios().remove(0);
    scenario.name = "CON".into();
    assert!(scenario.validate().is_err());
    scenario.name = "valid_name".into();
    scenario.simulation.frequencies.clear();
    assert!(scenario.validate().is_err());

    // Adversarial JSON payloads for serde types.
    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"backend\": 123}",
        "{\"room\": \"not_a_room\", \"frequencies\": [NaN]}",
    ] {
        let _ = serde_json::from_str::<FemDiagnosticsMetadata>(payload);
        let _ = serde_json::from_str::<FemFrequencyDiagnosticsMetadata>(payload);
    }
}
