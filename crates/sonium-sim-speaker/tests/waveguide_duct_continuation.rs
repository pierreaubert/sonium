//! Public-API plane-wave qualification of both supported pressure degrees.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_speaker::waveguide_acoustics::AxisymmetricGuideStudy;

#[test]
fn public_uniform_duct_p1_and_p2_recover_absolute_plane_wave_load_and_phase() {
    for degree in [1, 2] {
        let study: AxisymmetricGuideStudy = serde_json::from_value(serde_json::json!({
            "guide": {
                "driver_id": "analytical-uniform-duct",
                "horizontal_spline": [[0.0, 0.01], [1.0, 0.01]],
                "vertical_spline": [[0.0, 0.01], [1.0, 0.01]],
                "depth_m": 0.03,
                "surface_specific_impedance_pa_s_per_m": 2500000.0
            },
            "axial_cells": 24,
            "radial_cells_per_band": 2,
            "pressure_degree": degree,
            "mouth_termination": {"model": "uniform_rigid_duct", "max_transverse_dofs": 64},
            "air_density_kg_per_m3": 1.21,
            "sound_speed_m_per_s": 343.0,
            "rigid_walls": true,
            "source_velocity_rms_m_per_s": [0.06, 0.08],
            "frequencies_hz": [500.0, 2000.0]
        }))
        .unwrap();
        let result = study.solve().unwrap();
        let area = std::f64::consts::PI * 0.01_f64.powi(2);
        assert!((result.source_area_m2 / area - 1.).abs() < 1e-12);
        let modes = result.duct_modes.as_ref().unwrap();
        assert_eq!(modes.transverse_wavenumber_squared_per_m2[0], 0.);
        for point in &result.points {
            let load = Complex64::new(
                point.input_impedance_pa_s_per_m3[0],
                point.input_impedance_pa_s_per_m3[1],
            );
            let actual_transfer = Complex64::new(
                point.mouth_pressure_per_source_velocity_pa_s_per_m[0],
                point.mouth_pressure_per_source_velocity_pa_s_per_m[1],
            );
            let expected_transfer = 1.21
                * 343.
                * Complex64::from_polar(
                    1.,
                    -std::f64::consts::TAU * point.frequency_hz * 0.03 / 343.,
                );
            // The P1 axial mesh has finite dispersion; P2 must recover a tighter limit.
            let tolerance = if degree == 1 { 0.002 } else { 1e-5 };
            assert!((load / (1.21 * 343. / area) - Complex64::new(1., 0.)).norm() < tolerance);
            assert!(
                (actual_transfer / expected_transfer - Complex64::new(1., 0.)).norm() < tolerance
            );
            assert!(point.relative_residual < 1e-8);
            assert!(point.relative_power_closure < 1e-8);
        }
    }
}
