//! Metamorphic property tests for `sonium-sim-pcfan`.
//!
//! Verifies blade-passing frequency linearity, modal loading sinc identities,
//! fan affinity laws (airflow ~ N, pressure ~ N^2, power ~ N^3, acoustic SPL
//! scaling with RPM), and geometry/blade-count invariants.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_sim_pcfan::{
    PcFanConfig, PcFanMeshResolution, PcFanOperatingPoint, blade_passing_frequency_hz,
    evaluate_pc_fan, modal_loading_amplitude_pa, solve_pc_fan_mean_flow,
};

fn fast_bench_config(blade_count: usize, rpm: f64) -> PcFanConfig {
    let mut config = PcFanConfig::bench_120mm();
    config.blade_count = blade_count;
    config.operating_point = PcFanOperatingPoint::bench(rpm);
    config.mesh = PcFanMeshResolution {
        radial_segments: 2,
        chord_segments: 2,
        circumferential_segments: 8,
        harmonic_count: 3,
    };
    config
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn bpf_scales_linearly_with_blade_count_and_rpm(
        blades in 1_usize..24,
        rpm in 100.0_f64..10_000.0,
        scale in 0.25_f64..4.0,
    ) {
        let bpf = blade_passing_frequency_hz(blades, rpm);
        let expected = blades as f64 * rpm / 60.0;
        prop_assert!((bpf - expected).abs() <= 1e-12 * expected.max(1.0));

        let bpf_scaled_rpm = blade_passing_frequency_hz(blades, rpm * scale);
        prop_assert!((bpf_scaled_rpm - bpf * scale).abs() <= 1e-11 * bpf_scaled_rpm.max(1.0));

        let bpf_double_blades = blade_passing_frequency_hz(blades * 2, rpm);
        prop_assert!((bpf_double_blades - 2.0 * bpf).abs() <= 1e-11 * bpf_double_blades.max(1.0));
    }

    #[test]
    fn modal_loading_amplitude_obeys_linearity_and_sinc_limits(
        thrust in 0.0_f64..100.0,
        area in 1e-4_f64..1.0,
        solidity in 0.05_f64..0.95,
        harmonic in 1_usize..8,
        scale in 0.2_f64..5.0,
    ) {
        let amp = modal_loading_amplitude_pa(thrust, area, solidity, harmonic);
        let amp_scaled = modal_loading_amplitude_pa(thrust * scale, area, solidity, harmonic);
        prop_assert!(amp.is_finite());
        prop_assert!((amp_scaled - amp * scale).abs() <= 1e-11 * amp_scaled.abs().max(1.0));

        // Full disk (solidity == 1.0) is steady & axisymmetric: all h >= 1 vanish.
        let full_disk = modal_loading_amplitude_pa(thrust, area, 1.0, harmonic);
        prop_assert!(full_disk.abs() < 1e-12 * (thrust / area).max(1.0));

        // DC component (h == 0) equals mean pressure jump thrust / area without NaN.
        let dc = modal_loading_amplitude_pa(thrust, area, solidity, 0);
        prop_assert!((dc - thrust / area).abs() <= 1e-12 * (thrust / area).max(1.0));
    }

    #[test]
    fn fan_affinity_laws_hold_under_rpm_scaling(
        rpm in 500.0_f64..2_500.0,
        scale in 1.2_f64..2.2,
    ) {
        let cfg1 = fast_bench_config(7, rpm);
        let cfg2 = fast_bench_config(7, rpm * scale);
        let design = cfg1.default_design_variables();

        let flow1 = solve_pc_fan_mean_flow(&cfg1, &design);
        let flow2 = solve_pc_fan_mean_flow(&cfg2, &design);

        prop_assert!(flow1.airflow_cfm > 0.0 && flow2.airflow_cfm > 0.0);
        prop_assert!(flow1.pressure_rise_pa > 0.0 && flow2.pressure_rise_pa > 0.0);

        // Fan affinity laws: Q ~ N, dP ~ N^2, P_aero = Q * dP ~ N^3.
        let q_ratio = flow2.airflow_cfm / flow1.airflow_cfm;
        let dp_ratio = flow2.pressure_rise_pa / flow1.pressure_rise_pa;
        let p_ratio = q_ratio * dp_ratio;

        prop_assert!(
            (q_ratio - scale).abs() / scale < 0.05,
            "airflow ratio {q_ratio} expected ~{scale}"
        );
        prop_assert!(
            (dp_ratio - scale * scale).abs() / (scale * scale) < 0.10,
            "pressure ratio {dp_ratio} expected ~{}",
            scale * scale
        );
        prop_assert!(
            (p_ratio - scale.powi(3)).abs() / scale.powi(3) < 0.15,
            "aerodynamic power ratio {p_ratio} expected ~{}",
            scale.powi(3)
        );

        // Acoustic level must increase with RPM (higher tip speed and loading).
        let eval1 = evaluate_pc_fan(&cfg1, &design);
        let eval2 = evaluate_pc_fan(&cfg2, &design);
        prop_assert!(eval1.acoustic_level_db.is_finite() && eval2.acoustic_level_db.is_finite());
        prop_assert!(
            eval2.acoustic_level_db > eval1.acoustic_level_db,
            "SPL should increase with RPM: {} vs {}",
            eval1.acoustic_level_db,
            eval2.acoustic_level_db
        );
    }

    #[test]
    fn geometry_preserves_blade_count_and_shroud_bounds(
        blade_count in 3_usize..13,
    ) {
        let cfg = fast_bench_config(blade_count, 1_200.0);
        let design = cfg.default_design_variables();
        let geometry = cfg.build_geometry(&design);

        prop_assert_eq!(geometry.blades.len(), blade_count);
        prop_assert!(geometry.blades.iter().all(|b| !b.panels.is_empty()));
        prop_assert!(geometry.shroud.outer_radius_m <= 0.5 * geometry.frame_box.inner_side_m + 1e-12);
    }
}
