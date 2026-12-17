//! Deterministic adversarial fuzzing and regression tests for `sonium-sim-speaker`.
//!
//! Exercises extreme, zero, negative, NaN, and Inf parameters across CEA-2034
//! spinorama computation, RMS pressure aggregation, response metrics, directivity
//! references, material admittance, and JSON deserialization with zero panics.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_compute::HostMatrix;
use sonium_sim_speaker::cea2034_output::{
    Cea2034ArtifactManifest, MeasuredSpinoramaPoint, SpinoramaMetrics,
    SpinoramaReferenceTolerances, TOTAL_EVAL_POINTS, compute_spinorama_curves,
    compute_spinorama_curves_from_rms_pressure, compute_spinorama_metrics,
    correlate_spinorama_reference,
};
use sonium_sim_speaker::directivity_reference::{
    DIRECTIVITY_REFERENCE_SCHEMA_VERSION, DirectivityReference, DirectivityReferencePoint,
};
use sonium_sim_speaker::model::{LoudspeakerModel, SpeakerMaterial};
use sonium_sim_speaker::response_metrics::{
    CutoffSide, cutoff_frequency_hz, fractional_octave_smooth_db, impedance_minimum,
    linearity_extrema_db, reference_band_sensitivity_db,
};
use sonium_sim_speaker::SimulationResult;

const ADVERSARIAL_F64S: &[f64] = &[
    0.0,
    -0.0,
    -1.0,
    -1.0e300,
    f64::MIN_POSITIVE,
    1.0e-200,
    1.0e200,
    1.0e308,
    f64::MAX,
    f64::MIN,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

#[expect(
    deprecated,
    reason = "SimulationResult struct literal initializes legacy per-driver Option vectors"
)]
fn make_result(frequencies: Vec<f64>, ncols: usize, spl_fill: f64, phase_fill: f64) -> SimulationResult {
    let n_freqs = frequencies.len();
    let mut spl = HostMatrix::<f64>::zeros(n_freqs, ncols);
    let mut phase = HostMatrix::<f64>::zeros(n_freqs, ncols);
    for r in 0..n_freqs {
        spl.row_mut(r).fill(spl_fill);
        phase.row_mut(r).fill(phase_fill);
    }
    SimulationResult {
        frequencies,
        complex_pressure: HostMatrix::zeros(n_freqs, ncols),
        spl,
        phase,
        woofer_electrical_impedance_ohm: vec![None; n_freqs],
        tweeter_electrical_impedance_ohm: vec![None; n_freqs],
        driver_electrical_impedances_ohm: vec![vec![None; 2]; n_freqs],
        radiation_matrices: vec![None; n_freqs],
        radiation_matrix_diagnostics: vec![None; n_freqs],
        thermal_driver_states: vec![[None, None]; n_freqs],
        driver_thermal_states: vec![vec![None; 2]; n_freqs],
        power_ledgers: vec![None; n_freqs],
        product_reference_sweep: None,
        structural_responses: Vec::new(),
        driver_velocities_bem: vec![vec![]; n_freqs],
        exact_residual_evaluations: 0,
        provenance: Default::default(),
    }
}

#[test]
fn fuzz_cea2034_curves_and_metrics_never_panic() {
    // Empty and wrong-column grids.
    assert!(compute_spinorama_curves(&make_result(vec![], TOTAL_EVAL_POINTS, 80.0, 0.0)).is_err());
    assert!(compute_spinorama_curves(&make_result(vec![100.0], 0, 80.0, 0.0)).is_err());
    assert!(compute_spinorama_curves(&make_result(vec![100.0], 71, 80.0, 0.0)).is_err());
    assert!(compute_spinorama_curves(&make_result(vec![200.0, 100.0], TOTAL_EVAL_POINTS, 80.0, 0.0)).is_err());

    // Adversarial SPL, phase, and frequency values.
    for &val in ADVERSARIAL_F64S {
        let res_spl = make_result(vec![100.0, 1000.0], TOTAL_EVAL_POINTS, val, 0.0);
        if let Ok(curves) = compute_spinorama_curves(&res_spl) {
            assert!(curves.on_axis_db.iter().all(|v| v.is_finite()));
            assert!(curves.sound_power_db.iter().all(|v| v.is_finite()));
            assert!(curves.sound_power_di_db.iter().all(|v| v.is_finite()));
        }
        let _ = compute_spinorama_metrics(&res_spl);

        let res_freq = make_result(vec![val], TOTAL_EVAL_POINTS, 80.0, 0.0);
        let _ = compute_spinorama_curves(&res_freq);

        let res_phase = make_result(vec![100.0], TOTAL_EVAL_POINTS, 80.0, val);
        let _ = compute_spinorama_curves(&res_phase);

        // RMS pressure path with adversarial values (including [1e308, 1e308] hypot overflow).
        let pressure_row = vec![[val, val]; TOTAL_EVAL_POINTS];
        if let Ok(curves) = compute_spinorama_curves_from_rms_pressure(&[100.0], &[pressure_row]) {
            assert!(curves.on_axis_db.iter().all(|v| v.is_finite()));
            assert!(curves.sound_power_di_db.iter().all(|v| v.is_finite()));
        }
    }

    // Empty pressure grids.
    assert!(compute_spinorama_curves_from_rms_pressure(&[], &[]).is_err());
    assert!(compute_spinorama_curves_from_rms_pressure(&[100.0], &[vec![]]).is_err());
}

#[test]
fn fuzz_response_metrics_never_panic_and_stay_finite() {
    let freqs = [100.0, 200.0, 400.0];
    for &val in ADVERSARIAL_F64S {
        if let Ok(s) = reference_band_sensitivity_db(&freqs, &[val, 80.0, 80.0], 100.0, 400.0) {
            assert!(s.is_finite());
        }
        if let Ok(s) = reference_band_sensitivity_db(&freqs, &[80.0, 80.0, 80.0], val, 400.0) {
            assert!(s.is_finite());
        }
        if let Ok(smoothed) = fractional_octave_smooth_db(&freqs, &[1.0, 2.0, 3.0], 6, val) {
            for entry in smoothed.into_iter().flatten() {
                assert!(entry.is_finite(), "non-finite smoothed value for ref={val}: {entry}");
            }
        }
        if let Ok(smoothed) = fractional_octave_smooth_db(&freqs, &[val, 1.0, 1.0], 6, 1.0) {
            for entry in smoothed.into_iter().flatten() {
                assert!(entry.is_finite());
            }
        }
        let _ = cutoff_frequency_hz(&freqs, &[80.0, 85.0, 80.0], 100.0, 400.0, val, 3.0, CutoffSide::Low);
        let _ = cutoff_frequency_hz(&freqs, &[80.0, 85.0, 80.0], 100.0, 400.0, 85.0, val, CutoffSide::High);
        let _ = impedance_minimum(&freqs, &[[val, 0.0], [8.0, 1.0], [8.0, 2.0]]);
        let _ = linearity_extrema_db(&freqs, &[80.0, 82.0, 79.0], 100.0, 400.0, val);
    }
    assert!(fractional_octave_smooth_db(&[], &[], 0, 1.0).is_err());
    assert!(impedance_minimum(&[], &[]).is_err());
}

#[test]
fn fuzz_materials_directivity_correlation_and_json_parsing() {
    for &val in ADVERSARIAL_F64S {
        let mat = SpeakerMaterial::ConstantImpedance {
            specific_impedance: val,
        };
        if let Ok(y) = mat.try_admittance_at(1000.0, 1.204, 343.0) {
            assert!(y.re.is_finite() && y.im.is_finite());
        }
        if let Ok(y) = SpeakerMaterial::mdf().try_outward_surface_admittance_at(val, 1.204, 343.0) {
            assert!(y.re.is_finite() && y.im.is_finite());
        }

        let dir_ref = DirectivityReference {
            schema_version: DIRECTIVITY_REFERENCE_SCHEMA_VERSION,
            provenance: "fuzz".into(),
            points: vec![DirectivityReferencePoint {
                frequency_hz: val,
                vertical_angle_deg: 90.0,
                horizontal_angle_deg: 90.0,
                normalized_pressure: Complex64::new(1.0, 0.0),
            }],
        };
        let _ = dir_ref.validate();
    }

    let empty_metrics = SpinoramaMetrics {
        on_axis: vec![],
        listening_window: vec![],
        early_reflections: vec![],
        sound_power: vec![],
        pir: vec![],
        preference_score: f64::NAN,
    };
    assert!(
        correlate_spinorama_reference(
            &[],
            &empty_metrics,
            &[],
            f64::NAN,
            SpinoramaReferenceTolerances::default(),
        )
        .is_err()
    );
    let _ = MeasuredSpinoramaPoint {
        frequency_hz: 100.0,
        on_axis_db: f64::NAN,
        listening_window_db: 0.0,
        early_reflections_db: 0.0,
        sound_power_db: 0.0,
        pir_db: 0.0,
    };

    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"woofer\": {\"radius\": -1}}",
        "{\"schema_version\": 999, \"points\": []}",
    ] {
        let _ = serde_json::from_str::<LoudspeakerModel>(payload);
        let _ = serde_json::from_str::<DirectivityReference>(payload);
        let _ = serde_json::from_str::<Cea2034ArtifactManifest>(payload);
    }
}
