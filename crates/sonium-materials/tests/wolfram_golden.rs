//! Wolfram 50-digit golden cross-validation for `sonium-materials`.

// Rust guideline compliant 2026-10-09

use serde::Deserialize;
use sonium_materials::{
    BhCurveData, BhPoint, ComplexModulusCurve, ComplexModulusPoint, TemperatureInterpolation,
    seed_pack,
};

const FIXTURE: &str = include_str!("../fixtures/wolfram-materials-golden-v1.json");

#[derive(Debug, Deserialize)]
struct AmbientGolden {
    air_impedance: String,
    air_diffusivity: String,
}

#[derive(Debug, Deserialize)]
struct ThermalElectricGolden {
    id: String,
    diffusivity: String,
    resistivity: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ElasticLameGolden {
    id: String,
    e_pa: String,
    nu: String,
}

#[derive(Debug, Deserialize)]
struct ComplexPointGolden {
    storage_pa: String,
    loss_pa: String,
}

#[derive(Debug, Deserialize)]
struct ComplexModulusGolden {
    linear_295k_100hz: ComplexPointGolden,
    close_knot_102hz: ComplexPointGolden,
}

#[derive(Debug, Deserialize)]
struct BhGolden {
    b_t: String,
    h_a_per_m: String,
    reluctivity: String,
    diff_reluctivity: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    schema: String,
    precision_digits: u32,
    ambient: AmbientGolden,
    thermal_electric: Vec<ThermalElectricGolden>,
    elastic_lame: Vec<ElasticLameGolden>,
    complex_modulus: ComplexModulusGolden,
    bh_curve: Vec<BhGolden>,
}

fn parse(s: &str) -> f64 {
    s.parse().expect("valid decimal string")
}

fn parse_fixture() -> Fixture {
    let f: Fixture = serde_json::from_str(FIXTURE).expect("valid golden JSON");
    assert_eq!(f.schema, "sonium-materials.wolfram-golden.v1");
    assert_eq!(f.precision_digits, 50);
    f
}

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1e-30);
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= rel_tol,
        "{label}: actual={actual:e}, wolfram={expected:e}, rel_err={err:e} > {rel_tol:e}"
    );
}

#[test]
fn ambient_air_properties_match_wolfram() {
    let fixture = parse_fixture();
    let pack = seed_pack().expect("seed pack");
    let air = pack.get("air").expect("air");
    let ambient = air.try_ambient_medium().expect("ambient medium");
    let thermal = air.thermal.as_ref().expect("air thermal");

    let z = ambient.density * ambient.speed_of_sound;
    assert_rel_close(z, parse(&fixture.ambient.air_impedance), 1e-14, "air Z=rho*c");

    let alpha = thermal.diffusivity(air.density.value);
    assert_rel_close(
        alpha,
        parse(&fixture.ambient.air_diffusivity),
        1e-14,
        "air diffusivity",
    );
}

#[test]
fn thermal_and_electric_derived_properties_match_wolfram() {
    let fixture = parse_fixture();
    let pack = seed_pack().expect("seed pack");

    for case in &fixture.thermal_electric {
        let mat = pack.get(&case.id).expect("material exists");
        let thermal = mat.thermal.as_ref().expect("thermal block");
        let alpha = thermal.diffusivity(mat.density.value);
        assert_rel_close(
            alpha,
            parse(&case.diffusivity),
            1e-14,
            &format!("{} diffusivity", case.id),
        );
        if let Some(ref rho_e_str) = case.resistivity {
            let electric = mat.electric.as_ref().expect("electric block");
            let rho_e = electric.resistivity_ohm_m();
            assert_rel_close(
                rho_e,
                parse(rho_e_str),
                1e-14,
                &format!("{} resistivity", case.id),
            );
        }
    }
}

#[test]
fn isotropic_view_elastic_constants_match_wolfram() {
    let fixture = parse_fixture();
    let pack = seed_pack().expect("seed pack");

    for case in &fixture.elastic_lame {
        let mat = pack.get(&case.id).expect("material exists");
        let iso = mat.try_isotropic().expect("isotropic view");
        assert_rel_close(iso.youngs_modulus, parse(&case.e_pa), 1e-14, "E");
        assert_rel_close(iso.poisson_ratio, parse(&case.nu), 1e-14, "nu");
    }
}

#[test]
fn complex_modulus_interpolation_matches_wolfram() {
    let fixture = parse_fixture();

    let curve = ComplexModulusCurve {
        temperature_interpolation: TemperatureInterpolation::Linear,
        points: vec![
            ComplexModulusPoint {
                frequency_hz: 10.0,
                temperature_k: 290.0,
                storage_pa: 4.0e6,
                loss_pa: 4.0e5,
            },
            ComplexModulusPoint {
                frequency_hz: 1000.0,
                temperature_k: 290.0,
                storage_pa: 8.0e6,
                loss_pa: 1.2e6,
            },
            ComplexModulusPoint {
                frequency_hz: 10.0,
                temperature_k: 310.0,
                storage_pa: 2.0e6,
                loss_pa: 2.0e5,
            },
            ComplexModulusPoint {
                frequency_hz: 1000.0,
                temperature_k: 310.0,
                storage_pa: 5.0e6,
                loss_pa: 7.0e5,
            },
        ],
    };
    let prepared = curve.prepare("test-mat").expect("prepare");
    let direct = curve.interpolate("test-mat", 100.0, 295.0).expect("direct");
    let fast = prepared.interpolate(100.0, 295.0).expect("prepared");

    let expected_s = parse(&fixture.complex_modulus.linear_295k_100hz.storage_pa);
    let expected_l = parse(&fixture.complex_modulus.linear_295k_100hz.loss_pa);
    assert_rel_close(direct.re, expected_s, 1e-14, "direct storage");
    assert_rel_close(direct.im, expected_l, 1e-14, "direct loss");
    assert_rel_close(fast.re, expected_s, 1e-14, "prepared storage");
    assert_rel_close(fast.im, expected_l, 1e-14, "prepared loss");

    let close_curve = ComplexModulusCurve {
        temperature_interpolation: TemperatureInterpolation::Nearest,
        points: vec![
            ComplexModulusPoint {
                frequency_hz: 100.0,
                temperature_k: 293.15,
                storage_pa: 5.0e6,
                loss_pa: 5.0e5,
            },
            ComplexModulusPoint {
                frequency_hz: 105.0,
                temperature_k: 293.15,
                storage_pa: 5.1e6,
                loss_pa: 5.2e5,
            },
        ],
    };
    let val = close_curve
        .interpolate("close-mat", 102.0, 293.15)
        .expect("close interp");
    assert_rel_close(
        val.re,
        parse(&fixture.complex_modulus.close_knot_102hz.storage_pa),
        1e-14,
        "close storage",
    );
    assert_rel_close(
        val.im,
        parse(&fixture.complex_modulus.close_knot_102hz.loss_pa),
        1e-14,
        "close loss",
    );
}

#[test]
fn bh_curve_evaluation_matches_wolfram() {
    let fixture = parse_fixture();
    let bh = BhCurveData {
        points: vec![
            BhPoint {
                b_t: 0.0,
                h_a_per_m: 0.0,
            },
            BhPoint {
                b_t: 1.0,
                h_a_per_m: 500.0,
            },
            BhPoint {
                b_t: 1.5,
                h_a_per_m: 2000.0,
            },
            BhPoint {
                b_t: 2.0,
                h_a_per_m: 12000.0,
            },
        ],
    };
    bh.validate("test-steel").expect("valid B-H curve");

    for case in &fixture.bh_curve {
        let b = parse(&case.b_t);
        assert_rel_close(
            bh.field_strength(b),
            parse(&case.h_a_per_m),
            1e-14,
            &format!("H({b})"),
        );
        assert_rel_close(
            bh.reluctivity(b),
            parse(&case.reluctivity),
            1e-14,
            &format!("nu({b})"),
        );
        assert_rel_close(
            bh.differential_reluctivity(b),
            parse(&case.diff_reluctivity),
            1e-14,
            &format!("dH/dB({b})"),
        );
    }
}
