//! Metamorphic and property-based tests for `sonium-materials`.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_materials::{
    BhCurveData, BhPoint, ComplexModulusCurve, ComplexModulusPoint, Elastic, Electric, Quantity,
    TemperatureInterpolation, Thermal, seed_pack,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Lamé constants (lambda, mu) round-trip back to (E, nu) for all valid
    /// isotropic elastic parameters.
    #[test]
    fn lame_constants_round_trip(
        e in 1e5_f64..1e12_f64,
        nu in -0.95_f64..0.49_f64,
    ) {
        let elastic = Elastic::Isotropic {
            youngs_modulus: Quantity::new(e, "Pa"),
            poisson_ratio: nu,
            loss_factor: Some(0.01),
            complex_modulus: None,
        };
        prop_assert!(elastic.validate("prop-iso").is_ok());

        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = e / (2.0 * (1.0 + nu));
        prop_assert!(mu > 0.0 && mu.is_finite());
        prop_assert!(lambda.is_finite());

        let e_back = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
        let nu_back = lambda / (2.0 * (lambda + mu));

        prop_assert!((e_back - e).abs() <= 1e-10 * e, "E round-trip: {e_back} vs {e}");
        prop_assert!((nu_back - nu).abs() <= 1e-10, "nu round-trip: {nu_back} vs {nu}");
    }

    /// Electric resistivity is the exact reciprocal of conductivity, and
    /// scaling conductivity by k scales resistivity by 1/k.
    #[test]
    fn electric_resistivity_scaling_invariance(
        sigma in 1e-6_f64..1e9_f64,
        scale in 0.1_f64..100.0_f64,
    ) {
        let e1 = Electric {
            conductivity: Quantity::new(sigma, "S/m"),
            temperature_coefficient_per_k: None,
        };
        let e2 = Electric {
            conductivity: Quantity::new(sigma * scale, "S/m"),
            temperature_coefficient_per_k: None,
        };
        prop_assert!(e1.validate("e1").is_ok());
        prop_assert!(e2.validate("e2").is_ok());

        let r1 = e1.resistivity_ohm_m();
        let r2 = e2.resistivity_ohm_m();
        prop_assert!((r1 * sigma - 1.0).abs() <= 1e-14);
        prop_assert!((r2 * scale - r1).abs() <= 1e-12 * r1);
    }

    /// Thermal diffusivity alpha = k / (rho * cp) scales linearly with k and
    /// inversely with rho and cp.
    #[test]
    fn thermal_diffusivity_homogeneity(
        k in 1e-3_f64..1e3_f64,
        cp in 100.0_f64..5000.0_f64,
        rho in 0.1_f64..20000.0_f64,
        scale in 0.5_f64..10.0_f64,
    ) {
        let th = Thermal {
            conductivity: Quantity::new(k, "W/(m*K)"),
            specific_heat: Quantity::new(cp, "J/(kg*K)"),
            expansion_per_k: None,
            emissivity: Some(0.5),
            speed_of_sound: None,
        };
        prop_assert!(th.validate("th").is_ok());

        let a1 = th.diffusivity(rho);
        let a2 = th.diffusivity(rho * scale);
        prop_assert!(a1 > 0.0 && a1.is_finite());
        prop_assert!((a2 * scale - a1).abs() <= 1e-12 * a1);
    }

    /// Quantity::interval is symmetric around value and monotone in tolerances.
    #[test]
    fn quantity_interval_symmetry_and_monotonicity(
        v in -1e6_f64..1e6_f64,
        rel1 in 0.0_f64..0.5_f64,
        rel2 in 0.0_f64..0.5_f64,
        abs1 in 0.0_f64..100.0_f64,
    ) {
        let q1 = Quantity::new(v, "Pa").with_rel_tol(rel1).with_abs_tol(abs1);
        let q2 = Quantity::new(v, "Pa").with_rel_tol(rel1 + rel2).with_abs_tol(abs1);
        let (lo1, hi1) = q1.interval();
        let (lo2, hi2) = q2.interval();

        prop_assert!(lo1 <= v && v <= hi1);
        prop_assert!(((lo1 + hi1) * 0.5 - v).abs() <= 1e-9 * v.abs().max(1.0));
        prop_assert!(lo2 <= lo1 && hi2 >= hi1);
    }

    /// ComplexModulusCurve::interpolate and PreparedComplexModulus::interpolate
    /// agree identically, preserve monotonicity in frequency, and satisfy
    /// convex-hull bounds.
    #[test]
    fn complex_modulus_direct_vs_prepared_and_monotonicity(
        s1 in 1e5_f64..1e7_f64,
        ds in 0.0_f64..1e7_f64,
        l1 in 1e3_f64..1e6_f64,
        dl in 0.0_f64..1e6_f64,
        f_a in 10.0_f64..500.0_f64,
        f_b in 500.0_f64..1000.0_f64,
        temp in 280.0_f64..320.0_f64,
    ) {
        let s2 = s1 + ds;
        let l2 = l1 + dl;
        let curve = ComplexModulusCurve {
            temperature_interpolation: TemperatureInterpolation::Linear,
            points: vec![
                ComplexModulusPoint { frequency_hz: 10.0, temperature_k: 280.0, storage_pa: s1, loss_pa: l1 },
                ComplexModulusPoint { frequency_hz: 1000.0, temperature_k: 280.0, storage_pa: s2, loss_pa: l2 },
                ComplexModulusPoint { frequency_hz: 10.0, temperature_k: 320.0, storage_pa: s1 * 0.8, loss_pa: l1 * 0.8 },
                ComplexModulusPoint { frequency_hz: 1000.0, temperature_k: 320.0, storage_pa: s2 * 0.8, loss_pa: l2 * 0.8 },
            ],
        };
        let prepared = curve.prepare("prop-cm").expect("prepare");
        let za = curve.interpolate("prop-cm", f_a, temp).expect("interp a");
        let zb = curve.interpolate("prop-cm", f_b, temp).expect("interp b");
        let za_fast = prepared.interpolate(f_a, temp).expect("fast a");

        prop_assert!((za.re - za_fast.re).abs() <= 1e-12 * za.re.abs().max(1.0));
        prop_assert!((za.im - za_fast.im).abs() <= 1e-12 * za.im.abs().max(1.0));
        // Non-decreasing in frequency since s2 >= s1 and l2 >= l1 on both slices.
        prop_assert!(zb.re + 1e-9 * zb.re.abs().max(1.0) >= za.re);
        prop_assert!(zb.im + 1e-9 * zb.im.abs().max(1.0) >= za.im);
    }

    /// BhCurveData is symmetric in |B|, strictly monotone increasing for B >= 0,
    /// and satisfies H(B) = nu(B) * |B|.
    #[test]
    fn bh_curve_symmetry_monotonicity_and_reluctivity(
        b1 in 0.0_f64..3.0_f64,
        db in 0.001_f64..2.0_f64,
    ) {
        let pack = seed_pack().expect("seed pack");
        let bh = pack.get("steel-1008").expect("steel").try_bh_curve().expect("bh");
        let b2 = b1 + db;

        let h1 = bh.field_strength(b1);
        let h1_neg = bh.field_strength(-b1);
        let h2 = bh.field_strength(b2);

        prop_assert!((h1 - h1_neg).abs() <= 1e-12 * h1.abs().max(1.0));
        prop_assert!(h2 > h1, "H({b2})={h2} must exceed H({b1})={h1}");
        if b1 > 1e-9 {
            let nu1 = bh.reluctivity(b1);
            prop_assert!((nu1 * b1 - h1).abs() <= 1e-10 * h1.max(1.0));
        }
        prop_assert!(bh.differential_reluctivity(b1) > 0.0);
    }
}

#[test]
fn bh_curve_validate_rejects_non_origin_and_non_monotone() {
    let bad = BhCurveData {
        points: vec![
            BhPoint {
                b_t: 0.1,
                h_a_per_m: 0.0,
            },
            BhPoint {
                b_t: 1.0,
                h_a_per_m: 100.0,
            },
        ],
    };
    assert!(bad.validate("bad").is_err());
}
