//! Metamorphic property-based tests for `sonium-sim-room`.
//!
//! Verifies room-mode frequency scaling and symmetry, Eyring RT60 monotonicity
//! and geometric scaling, fast-hybrid modal/image-source reciprocity and mirror
//! symmetry, and spatial metric level-shift invariance.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_sim_room::fast_room::{
    FastRoomConfig, rigid_shoebox_mode_frequency_reference,
    rigid_shoebox_zero_mode_pressure_reference, run_fast_hybrid_with_config,
};
use sonium_sim_room::room_metrics::{SpatialMetricSeries, peak_pressure_to_spl, spl_to_peak_pressure};
use sonium_sim_room::scenarios::all_scenarios;
use sonium_sim_room::treatment_optimization::TreatmentDecayConstraint;
use sonium_xem::{
    BoundaryConfig, Point3D, RectangularRoom, RoomGeometry, RoomSimulation, Source, SurfaceConfig,
};

fn build_symmetric_room_sim(
    dims: [f64; 3],
    source_pos: Point3D,
    listener_pos: Point3D,
    freqs: Vec<f64>,
    alpha: f64,
) -> RoomSimulation {
    let source = Source::omnidirectional(source_pos, 1.0).with_name("src".to_string());
    let mut sim = RoomSimulation::new(
        RoomGeometry::Rectangular(RectangularRoom::new(dims[0], dims[1], dims[2])),
        vec![source],
        vec![listener_pos],
    );
    sim.frequencies = freqs;
    sim.boundaries = BoundaryConfig {
        floor: SurfaceConfig::Absorption { coefficient: alpha },
        ceiling: SurfaceConfig::Absorption { coefficient: alpha },
        walls: SurfaceConfig::Absorption { coefficient: alpha },
        front_wall: None,
        back_wall: None,
        left_wall: None,
        right_wall: None,
    };
    sim
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Scaling room dimensions by `s` scales all rigid shoebox mode frequencies by `1/s`,
    /// and scaling speed of sound by `k` scales frequencies by `k`.
    #[test]
    fn room_mode_frequency_scaling_and_permutation_symmetry(
        lx in 1.5f64..12.0,
        ly in 1.5f64..12.0,
        lz in 1.5f64..6.0,
        nx in 0usize..6,
        ny in 0usize..6,
        nz in 0usize..6,
        scale in 0.25f64..4.0,
        c in 300.0f64..380.0,
    ) {
        let dims = [lx, ly, lz];
        let scaled_dims = [lx * scale, ly * scale, lz * scale];
        let f_base = rigid_shoebox_mode_frequency_reference(dims, [nx, ny, nz], c)
            .expect("valid base mode frequency");
        let f_scaled = rigid_shoebox_mode_frequency_reference(scaled_dims, [nx, ny, nz], c)
            .expect("valid scaled mode frequency");

        let expected = f_base / scale;
        let tol = 1.0e-12 * expected.max(1.0);
        prop_assert!(
            (f_scaled - expected).abs() <= tol,
            "f(s*L)={f_scaled} vs f(L)/s={expected}"
        );

        // Axis permutation invariance: permuting (L_x, L_y, L_z) with (n_x, n_y, n_z).
        let f_perm = rigid_shoebox_mode_frequency_reference([ly, lz, lx], [ny, nz, nx], c)
            .expect("valid permuted mode frequency");
        prop_assert!(
            (f_perm - f_base).abs() <= 1.0e-12 * f_base.max(1.0),
            "permuted frequency {f_perm} != base {f_base}"
        );

        // Linear scaling with sound speed.
        let c2 = c * 1.15;
        let f_c2 = rigid_shoebox_mode_frequency_reference(dims, [nx, ny, nz], c2)
            .expect("valid c2 mode frequency");
        prop_assert!(
            (f_c2 - f_base * 1.15).abs() <= 1.0e-12 * f_c2.max(1.0),
            "sound-speed scaling failed: {f_c2} vs {}",
            f_base * 1.15
        );
    }

    /// Zero-mode pressure scales inversely with room volume (`s^-3` under uniform length scaling `s`).
    #[test]
    fn zero_mode_pressure_volume_scaling(
        lx in 1.0f64..8.0,
        ly in 1.0f64..8.0,
        lz in 1.0f64..5.0,
        scale in 0.5f64..3.0,
        freq in 20.0f64..500.0,
        c in 320.0f64..360.0,
    ) {
        let p_base = rigid_shoebox_zero_mode_pressure_reference([lx, ly, lz], freq, c)
            .expect("valid zero mode");
        let p_scaled = rigid_shoebox_zero_mode_pressure_reference(
            [lx * scale, ly * scale, lz * scale],
            freq,
            c,
        )
        .expect("valid scaled zero mode");

        let expected = p_base / scale.powi(3);
        let tol = 1.0e-12 * expected.norm().max(1.0e-15);
        prop_assert!(
            (p_scaled - expected).norm() <= tol,
            "zero-mode scaling mismatch: {p_scaled:?} vs {expected:?}"
        );
    }

    /// Eyring RT60 is strictly decreasing with increasing absorption, has negative
    /// analytic gradient matching central finite differences, and scales linearly
    /// with length `s` when `(V, S, A)` scale as `(s^3, s^2, s^2)` with zero air absorption.
    #[test]
    fn eyring_rt60_monotonicity_gradient_and_scaling(
        lx in 2.5f64..10.0,
        ly in 2.5f64..10.0,
        lz in 2.2f64..5.0,
        base_alpha in 0.05f64..0.30,
        delta_alpha in 0.05f64..0.35,
        t_low in 0.0f64..0.45,
        t_step in 0.05f64..0.45,
        scale in 0.5f64..3.0,
    ) {
        let volume = lx * ly * lz;
        let surface = 2.0 * (lx * ly + ly * lz + lx * lz);
        let base_area = base_alpha * surface;
        let delta_area = delta_alpha * surface;

        let decay = TreatmentDecayConstraint::new(
            volume,
            surface,
            base_area,
            vec![delta_area],
            0.0,
            None,
            None,
        )
        .expect("valid Eyring decay constraint");

        let t_high = (t_low + t_step).min(1.0);
        let (rt_low, grad_low) = decay.predict_rt60(&[t_low]).expect("predict low");
        let (rt_high, grad_high) = decay.predict_rt60(&[t_high]).expect("predict high");

        prop_assert!(rt_low > rt_high, "RT60 must decrease with absorption: {rt_low} <= {rt_high}");
        prop_assert!(grad_low[0] < 0.0 && grad_high[0] < 0.0, "d(RT60)/dt must be negative");

        // Verify analytic gradient against central finite difference at interior point.
        let t_mid = 0.5 * (t_low + t_high);
        let eps = 1.0e-6;
        let (_, grad_mid) = decay.predict_rt60(&[t_mid]).expect("predict mid");
        let (rt_plus, _) = decay.predict_rt60(&[(t_mid + eps).min(1.0)]).expect("predict plus");
        let (rt_minus, _) = decay.predict_rt60(&[(t_mid - eps).max(0.0)]).expect("predict minus");
        let fd = (rt_plus - rt_minus) / ((t_mid + eps).min(1.0) - (t_mid - eps).max(0.0));
        prop_assert!(
            (grad_mid[0] - fd).abs() <= 1.0e-5 * grad_mid[0].abs().max(1.0),
            "analytic gradient {} vs FD {fd}",
            grad_mid[0]
        );

        // Geometric scaling: L -> s*L => V -> s^3*V, S -> s^2*S, A -> s^2*A => RT60 -> s*RT60.
        let scaled_decay = TreatmentDecayConstraint::new(
            volume * scale.powi(3),
            surface * scale.powi(2),
            base_area * scale.powi(2),
            vec![delta_area * scale.powi(2)],
            0.0,
            None,
            None,
        )
        .expect("valid scaled Eyring decay constraint");
        let (rt_scaled, _) = scaled_decay.predict_rt60(&[t_mid]).expect("predict scaled");
        let (rt_orig, _) = decay.predict_rt60(&[t_mid]).expect("predict orig");
        prop_assert!(
            (rt_scaled - rt_orig * scale).abs() <= 1.0e-12 * rt_scaled.max(1.0),
            "RT60 geometric scaling failed: {rt_scaled} vs {}",
            rt_orig * scale
        );
    }

    /// Acoustic reciprocity and mirror symmetry in the fast-hybrid modal + image-source solver.
    #[test]
    fn fast_hybrid_reciprocity_and_mirror_symmetry(
        lx in 3.0f64..6.0,
        ly in 3.0f64..6.0,
        lz in 2.4f64..4.0,
        sx_frac in 0.15f64..0.85,
        sy_frac in 0.15f64..0.85,
        sz_frac in 0.15f64..0.85,
        rx_frac in 0.15f64..0.85,
        ry_frac in 0.15f64..0.85,
        rz_frac in 0.15f64..0.85,
        alpha in 0.10f64..0.60,
    ) {
        let dims = [lx, ly, lz];
        let src = Point3D::new(lx * sx_frac, ly * sy_frac, lz * sz_frac);
        let dst = Point3D::new(lx * rx_frac, ly * ry_frac, lz * rz_frac);
        // Avoid coincident source and listener where 1/r direct path is skipped.
        let dist = ((src.x - dst.x).powi(2) + (src.y - dst.y).powi(2) + (src.z - dst.z).powi(2)).sqrt();
        prop_assume!(dist > 0.25);

        let freqs = vec![55.0, 220.0, 800.0];
        let config = FastRoomConfig {
            image_order: 4,
            max_path_time: 0.10,
            ..FastRoomConfig::default()
        };

        let fwd = run_fast_hybrid_with_config(
            &build_symmetric_room_sim(dims, src, dst, freqs.clone(), alpha),
            &config,
        )
        .expect("forward solve");
        let rev = run_fast_hybrid_with_config(
            &build_symmetric_room_sim(dims, dst, src, freqs.clone(), alpha),
            &config,
        )
        .expect("reciprocal solve");

        let mirror_src = Point3D::new(lx - src.x, src.y, src.z);
        let mirror_dst = Point3D::new(lx - dst.x, dst.y, dst.z);
        let mirrored = run_fast_hybrid_with_config(
            &build_symmetric_room_sim(dims, mirror_src, mirror_dst, freqs, alpha),
            &config,
        )
        .expect("mirrored solve");

        for fi in 0..3 {
            let p_fwd = fwd.pressures[0][0][fi];
            let p_rev = rev.pressures[0][0][fi];
            let p_mir = mirrored.pressures[0][0][fi];
            let scale = p_fwd.norm().max(1.0e-12);
            prop_assert!(
                (p_fwd - p_rev).norm() <= 1.0e-11 * scale,
                "reciprocity violated at fi={fi}: fwd={p_fwd:?} vs rev={p_rev:?}"
            );
            prop_assert!(
                (p_fwd - p_mir).norm() <= 1.0e-11 * scale,
                "mirror symmetry violated at fi={fi}: fwd={p_fwd:?} vs mir={p_mir:?}"
            );
        }
    }

    /// SpatialMetricSeries shifts all SPL metrics by +delta dB and preserves listener spread
    /// when all complex pressures are scaled by 10^(delta/20).
    #[test]
    fn spatial_metrics_level_shift_and_spl_roundtrip(
        p1 in 0.01f64..10.0,
        p2 in 0.01f64..10.0,
        p3 in 0.01f64..10.0,
        phase in -std::f64::consts::PI..std::f64::consts::PI,
        delta_db in -30.0f64..30.0,
    ) {
        let freqs = vec![100.0, 400.0];
        let base_rows = vec![
            vec![Complex64::from_polar(p1, phase), Complex64::from_polar(p2, -phase)],
            vec![Complex64::from_polar(p2, 0.5 * phase), Complex64::from_polar(p3, 0.0)],
            vec![Complex64::from_polar(p3, -0.25 * phase), Complex64::from_polar(p1, phase)],
        ];
        let gain = 10.0_f64.powf(delta_db / 20.0);
        let shifted_rows: Vec<Vec<Complex64>> = base_rows
            .iter()
            .map(|row| row.iter().map(|&p| p * gain).collect())
            .collect();

        let base = SpatialMetricSeries::from_listener_pressures(&freqs, &base_rows).unwrap();
        let shifted = SpatialMetricSeries::from_listener_pressures(&freqs, &shifted_rows).unwrap();

        for (b, s) in base.samples.iter().zip(&shifted.samples) {
            prop_assert!((s.rms_spl_db - (b.rms_spl_db + delta_db)).abs() < 1.0e-9);
            prop_assert!((s.mean_listener_spl_db - (b.mean_listener_spl_db + delta_db)).abs() < 1.0e-9);
            prop_assert!((s.min_listener_spl_db - (b.min_listener_spl_db + delta_db)).abs() < 1.0e-9);
            prop_assert!((s.max_listener_spl_db - (b.max_listener_spl_db + delta_db)).abs() < 1.0e-9);
            prop_assert!((s.listener_spread_db - b.listener_spread_db).abs() < 1.0e-9);
        }

        // Round-trip SPL <-> complex peak pressure.
        let p = Complex64::from_polar(p1, phase);
        let spl = peak_pressure_to_spl(p);
        let recovered = spl_to_peak_pressure(spl, phase).unwrap();
        prop_assert!((recovered - p).norm() <= 1.0e-11 * p.norm());
    }
}

#[test]
fn all_builtin_scenarios_satisfy_validation_invariants() {
    let scenarios = all_scenarios();
    assert!(!scenarios.is_empty());
    for scenario in &scenarios {
        scenario
            .validate()
            .unwrap_or_else(|err| panic!("built-in scenario '{}' failed validation: {err}", scenario.name));
    }
}
