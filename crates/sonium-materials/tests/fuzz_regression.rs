//! Adversarial and fuzz-regression tests for `sonium-materials`.

// Rust guideline compliant 2026-10-09

use sonium_materials::{
    BhCurveData, BhPoint, ComplexModulusCurve, ComplexModulusPoint, Elastic, JcaParams,
    MaterialPack, Quantity, TemperatureInterpolation, preflight, seed_pack,
};

#[test]
fn malformed_json_and_toml_never_panic() {
    let adversarial_inputs = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        "{{{",
        "{\"schema_version\": 999, \"name\": \"x\", \"materials\": [], \"checksum\": \"\"}",
        "{\"schema_version\": 1, \"name\": \"x\", \"materials\": [{}], \"checksum\": \"00\"}",
        "schema_version = 1\nname = 'x'\nchecksum = 'bad'\nmaterials = []\n",
        "\0\0\0\u{FFFD}",
        "{\"schema_version\": -1}",
    ];
    for input in adversarial_inputs {
        assert!(MaterialPack::from_json(input).is_err());
        assert!(MaterialPack::from_toml(input).is_err());
    }
}

#[test]
fn boundary_poisson_ratio_and_non_finite_rejected() {
    for bad_nu in [
        -1.0,
        -1.0001,
        0.5,
        0.5001,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let elastic = Elastic::Isotropic {
            youngs_modulus: Quantity::new(1e9, "Pa"),
            poisson_ratio: bad_nu,
            loss_factor: None,
            complex_modulus: None,
        };
        assert!(
            elastic.validate("bad-nu").is_err(),
            "nu={bad_nu} must be rejected"
        );
    }
}

#[test]
fn bh_curve_degenerate_and_non_finite_never_panic() {
    let empty = BhCurveData { points: vec![] };
    assert!(empty.validate("empty").is_err());
    assert!(empty.field_strength(1.0).is_nan());
    assert!(empty.reluctivity(1.0).is_nan());
    assert!(empty.differential_reluctivity(1.0).is_nan());

    let single = BhCurveData {
        points: vec![BhPoint {
            b_t: 0.0,
            h_a_per_m: 0.0,
        }],
    };
    assert!(single.validate("single").is_err());
    assert!(single.field_strength(0.5).is_nan());
    assert!(single.reluctivity(0.5).is_nan());
    assert!(single.differential_reluctivity(0.5).is_nan());

    let pack = seed_pack().expect("seed pack");
    let bh = pack
        .get("steel-1008")
        .expect("steel")
        .try_bh_curve()
        .expect("bh");
    for bad_b in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(bh.field_strength(bad_b).is_nan());
        assert!(bh.reluctivity(bad_b).is_nan());
        assert!(bh.differential_reluctivity(bad_b).is_nan());
    }
}

#[test]
fn complex_modulus_adversarial_queries_return_err() {
    let empty = ComplexModulusCurve {
        points: vec![],
        temperature_interpolation: TemperatureInterpolation::Linear,
    };
    assert!(empty.validate("empty").is_err());
    assert!(empty.interpolate("empty", 100.0, 300.0).is_err());

    let curve = ComplexModulusCurve {
        points: vec![
            ComplexModulusPoint {
                frequency_hz: 10.0,
                temperature_k: 293.15,
                storage_pa: 1e6,
                loss_pa: 1e5,
            },
            ComplexModulusPoint {
                frequency_hz: 1000.0,
                temperature_k: 293.15,
                storage_pa: 2e6,
                loss_pa: 2e5,
            },
        ],
        temperature_interpolation: TemperatureInterpolation::Linear,
    };
    for (f, t) in [
        (0.0, 293.15),
        (-10.0, 293.15),
        (f64::NAN, 293.15),
        (f64::INFINITY, 293.15),
        (100.0, 0.0),
        (100.0, -5.0),
        (100.0, f64::NAN),
        (100.0, f64::INFINITY),
        (100.0, 200.0),
        (100.0, 400.0),
    ] {
        assert!(curve.interpolate("c", f, t).is_err());
    }
}

#[test]
fn jca_and_preflight_adversarial_inputs_never_panic() {
    let bad_jca_cases = [
        JcaParams {
            flow_resistivity_pa_s_per_m2: 0.0,
            porosity: 0.9,
            tortuosity: 1.0,
            viscous_characteristic_length_m: 1e-4,
            thermal_characteristic_length_m: 2e-4,
        },
        JcaParams {
            flow_resistivity_pa_s_per_m2: 10000.0,
            porosity: 0.0,
            tortuosity: 1.0,
            viscous_characteristic_length_m: 1e-4,
            thermal_characteristic_length_m: 2e-4,
        },
        JcaParams {
            flow_resistivity_pa_s_per_m2: 10000.0,
            porosity: 1.1,
            tortuosity: 1.0,
            viscous_characteristic_length_m: 1e-4,
            thermal_characteristic_length_m: 2e-4,
        },
        JcaParams {
            flow_resistivity_pa_s_per_m2: 10000.0,
            porosity: 0.9,
            tortuosity: 0.99,
            viscous_characteristic_length_m: 1e-4,
            thermal_characteristic_length_m: 2e-4,
        },
        JcaParams {
            flow_resistivity_pa_s_per_m2: f64::NAN,
            porosity: 0.9,
            tortuosity: 1.0,
            viscous_characteristic_length_m: 1e-4,
            thermal_characteristic_length_m: 2e-4,
        },
    ];
    for jca in bad_jca_cases {
        assert!(jca.validate("bad-jca").is_err());
    }

    let mut pack = seed_pack().expect("seed pack");
    pack.checksum = "corrupted".into();
    let report = preflight(&pack);
    assert!(!report.passed());
}
