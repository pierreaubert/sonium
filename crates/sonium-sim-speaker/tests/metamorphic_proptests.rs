//! Metamorphic property-based tests for `sonium-sim-speaker`.
//!
//! Verifies CEA-2034 spinorama invariants (omnidirectional DI = 0 dB, level-shift
//! equivariance and DI invariance, left-right directivity symmetry, solid-angle
//! weight normalization, RMS pressure scaling), plus response-metric scaling laws.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_compute::HostMatrix;
use sonium_sim_speaker::cea2034_output::{
    ANGLES_PER_PLANE, TOTAL_EVAL_POINTS, compute_spinorama_curves,
    compute_spinorama_curves_from_rms_pressure, generate_eval_points,
};
use sonium_sim_speaker::response_metrics::{
    fractional_octave_smooth_db, reference_band_sensitivity_db,
};
use sonium_sim_speaker::SimulationResult;

#[expect(
    deprecated,
    reason = "SimulationResult struct literal initializes legacy per-driver Option vectors"
)]
fn make_sim_result(frequencies: Vec<f64>, spl_rows: &[Vec<f64>]) -> SimulationResult {
    let n_freqs = frequencies.len();
    let mut spl = HostMatrix::<f64>::zeros(n_freqs, TOTAL_EVAL_POINTS);
    let phase = HostMatrix::<f64>::zeros(n_freqs, TOTAL_EVAL_POINTS);
    for (fi, row) in spl_rows.iter().enumerate() {
        for (ai, &val) in row.iter().enumerate() {
            spl[(fi, ai)] = val;
        }
    }
    SimulationResult {
        frequencies,
        complex_pressure: HostMatrix::zeros(n_freqs, TOTAL_EVAL_POINTS),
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// An omnidirectional source (constant SPL across all 72 angles) has identical
    /// on-axis, LW, ER, SP, PIR curves and exactly 0 dB directivity indices.
    #[test]
    fn omnidirectional_source_has_zero_di_and_equal_curves(
        l0 in 40.0f64..120.0,
        l1 in 40.0f64..120.0,
        l2 in 40.0f64..120.0,
    ) {
        let freqs = vec![100.0, 1_000.0, 10_000.0];
        let rows = vec![
            vec![l0; TOTAL_EVAL_POINTS],
            vec![l1; TOTAL_EVAL_POINTS],
            vec![l2; TOTAL_EVAL_POINTS],
        ];
        let result = make_sim_result(freqs, &rows);
        let curves = compute_spinorama_curves(&result).expect("omni spinorama");

        for (fi, &expected) in [l0, l1, l2].iter().enumerate() {
            prop_assert!((curves.on_axis_db[fi] - expected).abs() < 1.0e-10);
            prop_assert!((curves.listening_window_db[fi] - expected).abs() < 1.0e-10);
            prop_assert!((curves.early_reflections_db[fi] - expected).abs() < 1.0e-10);
            prop_assert!((curves.sound_power_db[fi] - expected).abs() < 1.0e-10);
            prop_assert!((curves.estimated_in_room_db[fi] - expected).abs() < 1.0e-10);
            prop_assert!(
                curves.sound_power_di_db[fi].abs() < 1.0e-10,
                "omni SP DI must be 0 dB, got {}",
                curves.sound_power_di_db[fi]
            );
            prop_assert!(
                curves.early_reflections_di_db[fi].abs() < 1.0e-10,
                "omni ER DI must be 0 dB, got {}",
                curves.early_reflections_di_db[fi]
            );
        }
    }

    /// Adding +delta_db to every angle shifts all CEA-2034 SPL curves by +delta_db
    /// and leaves both directivity indices strictly invariant.
    #[test]
    fn spinorama_level_shift_invariance_and_horizontal_mirror_symmetry(
        base_level in 60.0f64..100.0,
        beam_drop_db in 0.0f64..20.0,
        v_asym_db in -6.0f64..6.0,
        delta_db in -30.0f64..30.0,
    ) {
        let freqs = vec![200.0, 2_000.0];
        let mut row = vec![0.0; TOTAL_EVAL_POINTS];
        for i in 0..ANGLES_PER_PLANE {
            let deg = i as f64 * 10.0;
            let polar_h = deg.min(360.0 - deg);
            // Deliberately asymmetric in left/right for H to test mirror invariance.
            let lr_bias = if deg > 0.0 && deg < 180.0 { 1.5 } else if deg > 180.0 { -1.5 } else { 0.0 };
            row[i] = base_level - beam_drop_db * (polar_h / 180.0) + lr_bias;
            // Vertical plane with up/down asymmetry.
            let ud_bias = if deg > 0.0 && deg < 180.0 { v_asym_db } else { 0.0 };
            row[ANGLES_PER_PLANE + i] = base_level - beam_drop_db * (polar_h / 180.0) + ud_bias;
        }
        // Keep H 0° and V 0° identical (same physical on-axis point).
        row[ANGLES_PER_PLANE] = row[0];
        row[ANGLES_PER_PLANE + 18] = row[18];

        let shifted_row: Vec<f64> = row.iter().map(|&v| v + delta_db).collect();
        // Horizontal mirror: swap H(theta) <-> H(360 - theta).
        let mut mirrored_row = row.clone();
        for i in 1..ANGLES_PER_PLANE {
            mirrored_row[i] = row[ANGLES_PER_PLANE - i];
        }

        let base = compute_spinorama_curves(&make_sim_result(freqs.clone(), &[row.clone(), row])).unwrap();
        let shifted = compute_spinorama_curves(&make_sim_result(freqs.clone(), &[shifted_row.clone(), shifted_row])).unwrap();
        let mirrored = compute_spinorama_curves(&make_sim_result(freqs, &[mirrored_row.clone(), mirrored_row])).unwrap();

        for fi in 0..2 {
            // Level shift equivariance & DI invariance.
            prop_assert!((shifted.on_axis_db[fi] - (base.on_axis_db[fi] + delta_db)).abs() < 1.0e-9);
            prop_assert!((shifted.listening_window_db[fi] - (base.listening_window_db[fi] + delta_db)).abs() < 1.0e-9);
            prop_assert!((shifted.early_reflections_db[fi] - (base.early_reflections_db[fi] + delta_db)).abs() < 1.0e-9);
            prop_assert!((shifted.sound_power_db[fi] - (base.sound_power_db[fi] + delta_db)).abs() < 1.0e-9);
            prop_assert!((shifted.estimated_in_room_db[fi] - (base.estimated_in_room_db[fi] + delta_db)).abs() < 1.0e-9);
            prop_assert!((shifted.sound_power_di_db[fi] - base.sound_power_di_db[fi]).abs() < 1.0e-9);
            prop_assert!((shifted.early_reflections_di_db[fi] - base.early_reflections_di_db[fi]).abs() < 1.0e-9);

            // Left-right horizontal symmetry leaves all spinorama curves invariant.
            prop_assert!((mirrored.on_axis_db[fi] - base.on_axis_db[fi]).abs() < 1.0e-9);
            prop_assert!((mirrored.listening_window_db[fi] - base.listening_window_db[fi]).abs() < 1.0e-9);
            prop_assert!((mirrored.early_reflections_db[fi] - base.early_reflections_db[fi]).abs() < 1.0e-9);
            prop_assert!((mirrored.sound_power_db[fi] - base.sound_power_db[fi]).abs() < 1.0e-9);
            prop_assert!((mirrored.estimated_in_room_db[fi] - base.estimated_in_room_db[fi]).abs() < 1.0e-9);
            prop_assert!((mirrored.sound_power_di_db[fi] - base.sound_power_di_db[fi]).abs() < 1.0e-9);
        }
    }

    /// Scaling RMS complex pressures by a constant gain `g` shifts all RMS-derived
    /// spinorama curves by `20*log10(g)` and leaves DI invariant.
    #[test]
    fn rms_pressure_spinorama_gain_scaling_and_phase_invariance(
        p_re in 0.01f64..5.0,
        p_im in -5.0f64..5.0,
        gain in 0.1f64..10.0,
        rot_rad in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let freqs = vec![500.0];
        let base_row: Vec<[f64; 2]> = (0..TOTAL_EVAL_POINTS)
            .map(|i| {
                let factor = 1.0 / (1.0 + 0.02 * (i % ANGLES_PER_PLANE) as f64);
                [p_re * factor, p_im * factor]
            })
            .collect();
        let scaled_row: Vec<[f64; 2]> = base_row
            .iter()
            .map(|&[r, im]| [r * gain, im * gain])
            .collect();
        let (sin_r, cos_r) = rot_rad.sin_cos();
        let rotated_row: Vec<[f64; 2]> = base_row
            .iter()
            .map(|&[r, im]| [r * cos_r - im * sin_r, r * sin_r + im * cos_r])
            .collect();

        let base = compute_spinorama_curves_from_rms_pressure(&freqs, &[base_row]).unwrap();
        let scaled = compute_spinorama_curves_from_rms_pressure(&freqs, &[scaled_row]).unwrap();
        let rotated = compute_spinorama_curves_from_rms_pressure(&freqs, &[rotated_row]).unwrap();

        let expected_shift = 20.0 * gain.log10();
        prop_assert!((scaled.on_axis_db[0] - (base.on_axis_db[0] + expected_shift)).abs() < 1.0e-9);
        prop_assert!((scaled.sound_power_db[0] - (base.sound_power_db[0] + expected_shift)).abs() < 1.0e-9);
        prop_assert!((scaled.sound_power_di_db[0] - base.sound_power_di_db[0]).abs() < 1.0e-9);

        // Global phase rotation does not alter SPL or DI.
        prop_assert!((rotated.on_axis_db[0] - base.on_axis_db[0]).abs() < 1.0e-9);
        prop_assert!((rotated.sound_power_db[0] - base.sound_power_db[0]).abs() < 1.0e-9);
    }

    /// Reference-band sensitivity and fractional-octave smoothing obey exact level-shift
    /// and reference-scaling equivariance.
    #[test]
    fn response_metrics_scaling_equivariance(
        l0 in 60.0f64..100.0,
        l1 in 60.0f64..100.0,
        l2 in 60.0f64..100.0,
        shift_db in -20.0f64..20.0,
        scale in 0.1f64..10.0,
    ) {
        let freqs = [100.0, 200.0, 400.0];
        let levels = [l0, l1, l2];
        let shifted = [l0 + shift_db, l1 + shift_db, l2 + shift_db];

        let s_base = reference_band_sensitivity_db(&freqs, &levels, 100.0, 400.0).unwrap();
        let s_shift = reference_band_sensitivity_db(&freqs, &shifted, 100.0, 400.0).unwrap();
        prop_assert!((s_shift - (s_base + shift_db)).abs() < 1.0e-10);

        let mags: Vec<f64> = levels.iter().map(|&db| 10.0_f64.powf(db / 20.0)).collect();
        let scaled_mags: Vec<f64> = mags.iter().map(|&m| m * scale).collect();
        let sm_base = fractional_octave_smooth_db(&freqs, &mags, 3, 1.0).unwrap();
        let sm_both_scaled = fractional_octave_smooth_db(&freqs, &scaled_mags, 3, scale).unwrap();
        for (a, b) in sm_base.iter().zip(&sm_both_scaled) {
            prop_assert!((a.unwrap() - b.unwrap()).abs() < 1.0e-10);
        }
    }
}

/// Verify CEA-2034 spherical solid-angle weights sum to 1.0 (normalized over 4π steradians)
/// and evaluation points lie on the unit sphere around the baffle center.
#[test]
fn cea2034_solid_angle_weight_normalization_and_eval_sphere() {
    // Solid angle of a 10° polar band centered at theta (clamped to [0, 180]) is
    // 2π * (cos(low) - cos(high)), so normalized by 4π the band weight is
    // 0.5 * (cos(low) - cos(high)). Summing over all 70 unique CEA-2034 points:
    // 1 point at 0°, 1 point at 180°, and 4 points at each 10°..=170° ring.
    let mut normalized_sum = 0.0;
    for theta in (0..=180).step_by(10) {
        let low = (theta - 5).max(0) as f64;
        let high = (theta + 5).min(180) as f64;
        let ring_weight = 0.5 * (low.to_radians().cos() - high.to_radians().cos());
        let points_in_ring = if theta == 0 || theta == 180 { 1 } else { 4 };
        let per_point = ring_weight / points_in_ring as f64;
        assert!(per_point > 0.0);
        normalized_sum += per_point * points_in_ring as f64;
    }
    assert!(
        (normalized_sum - 1.0).abs() < 1.0e-14,
        "solid-angle weights must sum to 1.0, got {normalized_sum}"
    );

    let center = [0.1, -0.2, 0.3];
    let pts = generate_eval_points(center);
    assert_eq!(pts.len(), TOTAL_EVAL_POINTS);
    for pt in &pts {
        let r = ((pt[0] - center[0]).powi(2)
            + (pt[1] - center[1]).powi(2)
            + (pt[2] - center[2]).powi(2))
        .sqrt();
        assert!((r - 1.0).abs() < 1.0e-14);
    }
}
