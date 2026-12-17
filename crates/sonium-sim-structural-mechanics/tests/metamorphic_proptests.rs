//! Metamorphic property tests for `sonium-sim-structural-mechanics`.
//!
//! Verifies Euler-Bernoulli beam eigenfrequency scaling (`f ~ sqrt(E/rho) * h / L^2`),
//! modal orthogonality and mass normalization, static load linearity and strain
//! energy positivity (`U ~ F^2 >= 0`), Mindlin plate sign/scale linearity, and
//! Euler buckling load scaling (`P_cr ~ E * w * h^3 / L^2`).

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_sim_structural_mechanics::{
    Beam2DGeometry, Beam2DStudy, BucklingEndCondition, BucklingGeometry, BucklingStudy,
    Plate2DGeometry, Plate2DStudy, StructuralMaterial, run_beam2d_modal, run_beam2d_static,
    run_linear_buckling, run_plate2d_static,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn beam_eigenfrequencies_obey_euler_bernoulli_scaling_and_orthogonality(
        e_scale in 0.5_f64..3.0,
        rho_scale in 0.5_f64..3.0,
        l_scale in 0.7_f64..1.8,
        h_scale in 0.7_f64..1.5,
    ) {
        let base = Beam2DStudy {
            geometry: Beam2DGeometry {
                length_m: 0.4,
                width_m: 0.01,
                height_m: 0.02,
                elements: 8,
            },
            material: StructuralMaterial::default(),
            vertical_tip_force_n: -50.0,
            timoshenko: false,
            modal_modes: 3,
            ..Beam2DStudy::introductory()
        };
        let mut scaled = base.clone();
        scaled.material.youngs_modulus_pa *= e_scale;
        scaled.material.density_kg_m3 *= rho_scale;
        scaled.geometry.length_m *= l_scale;
        scaled.geometry.height_m *= h_scale;

        let m0 = run_beam2d_modal(&base).expect("base modal solve");
        let m1 = run_beam2d_modal(&scaled).expect("scaled modal solve");

        // Modal orthogonality and mass normalization must hold.
        prop_assert!(m0.orthogonality_error < 1e-8);
        prop_assert!(m0.mass_normalization_error < 1e-8);
        prop_assert!(m1.orthogonality_error < 1e-8);
        prop_assert!(m1.mass_normalization_error < 1e-8);

        // Fundamental transverse bending mode scales as sqrt(E / rho) * h / L^2.
        let expected_ratio = (e_scale / rho_scale).sqrt() * h_scale / (l_scale * l_scale);
        let actual_ratio = m1.frequencies_hz[0] / m0.frequencies_hz[0];
        prop_assert!(
            (actual_ratio - expected_ratio).abs() / expected_ratio < 1e-4,
            "freq ratio {actual_ratio} expected {expected_ratio}"
        );
    }

    #[test]
    fn beam_static_response_is_linear_in_load_with_positive_strain_energy(
        force in -500.0_f64..500.0,
        scale in -3.0_f64..3.0,
    ) {
        prop_assume!(force.abs() > 1.0 && scale.abs() > 0.2);

        let mut s1 = Beam2DStudy::introductory();
        s1.geometry.elements = 6;
        s1.vertical_tip_force_n = force;

        let mut s2 = s1.clone();
        s2.vertical_tip_force_n = force * scale;

        let r1 = run_beam2d_static(&s1).expect("static beam 1");
        let r2 = run_beam2d_static(&s2).expect("static beam 2");

        prop_assert!(r1.strain_energy_j > 0.0);
        prop_assert!(r2.strain_energy_j > 0.0);
        prop_assert!(
            (r2.tip_deflection_m - scale * r1.tip_deflection_m).abs()
                <= 1e-9 * r2.tip_deflection_m.abs().max(1e-12)
        );
        prop_assert!(
            (r2.strain_energy_j - scale * scale * r1.strain_energy_j).abs()
                <= 1e-9 * r2.strain_energy_j.max(1e-12)
        );
    }

    #[test]
    fn plate_static_response_is_linear_and_sign_symmetric(
        pressure in -2.0e6_f64..2.0e6,
    ) {
        prop_assume!(pressure.abs() > 1.0e4);

        let mut pos = Plate2DStudy::introductory();
        pos.geometry = Plate2DGeometry {
            length_m: 1.0,
            width_m: 1.0,
            thickness_m: 0.1,
            nx: 6,
            ny: 6,
        };
        pos.pressure_amplitude_pa = pressure;

        let mut neg = pos.clone();
        neg.pressure_amplitude_pa = -pressure;

        let r_pos = run_plate2d_static(&pos).expect("plate static +q");
        let r_neg = run_plate2d_static(&neg).expect("plate static -q");

        // Relative errors must always be non-negative and finite regardless of pressure sign.
        prop_assert!(r_pos.load_integration_relative_error >= 0.0);
        prop_assert!(r_neg.load_integration_relative_error >= 0.0);
        prop_assert!(
            (r_pos.load_integration_relative_error - r_neg.load_integration_relative_error).abs()
                < 1e-12
        );
        prop_assert!((r_pos.center_deflection_m + r_neg.center_deflection_m).abs() <= 1e-9 * r_pos.center_deflection_m.abs().max(1e-12));
        prop_assert!(r_pos.strain_energy_j > 0.0 && r_neg.strain_energy_j > 0.0);
        prop_assert!((r_pos.strain_energy_j - r_neg.strain_energy_j).abs() <= 1e-8 * r_pos.strain_energy_j);
    }

    #[test]
    fn euler_buckling_load_scales_with_stiffness_and_end_condition(
        e_scale in 0.5_f64..3.0,
        l_scale in 0.6_f64..2.0,
    ) {
        let base = BucklingStudy {
            geometry: BucklingGeometry {
                length_m: 1.0,
                width_m: 0.02,
                height_m: 0.02,
                elements: 8,
            },
            youngs_modulus_pa: 200.0e9,
            end_condition: BucklingEndCondition::PinnedPinned,
            ..BucklingStudy::introductory()
        };
        let mut scaled = base.clone();
        scaled.youngs_modulus_pa *= e_scale;
        scaled.geometry.length_m *= l_scale;

        let mut cantilever = base.clone();
        cantilever.end_condition = BucklingEndCondition::Cantilever;

        let b0 = run_linear_buckling(&base).expect("base buckling");
        let b1 = run_linear_buckling(&scaled).expect("scaled buckling");
        let bc = run_linear_buckling(&cantilever).expect("cantilever buckling");

        let expected = e_scale / (l_scale * l_scale);
        let actual = b1.eigenvalue_n / b0.eigenvalue_n;
        prop_assert!((actual - expected).abs() / expected < 1e-4);

        // Pinned-pinned (K=1) critical load is 4x cantilever (K=2).
        let bc_ratio = b0.eigenvalue_n / bc.eigenvalue_n;
        prop_assert!((bc_ratio - 4.0).abs() < 1e-2);
    }
}
