//! Wolfram Engine arbitrary-precision edge-case golden cross-check for `sonium-wave`.
//!
//! Validates spherical Bessel/Hankel functions, Legendre polynomials and
//! derivatives near poles, 3D rigid-sphere Mie scattering, 2D rigid-cylinder
//! scattering, and 2D/3D Helmholtz Green's functions against 50-digit
//! Wolfram Engine reference values in `fixtures/wolfram-wave-edge-v1.json`.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde::Deserialize;
use sonium_wave::Point;
use sonium_wave::analytical::{
    cylinder_scattering_2d, cylinder_scattering_cross_section_2d, sphere_rcs_3d,
    sphere_scattering_3d,
};
use sonium_wave::special::helmholtz::{
    greens_function_2d, greens_function_3d, greens_function_normal_derivative_3d,
};
use sonium_wave::special::{legendre_polynomials, legendre_polynomials_derivative};
use sonium_wave::special::spherical::{
    spherical_bessel_j, spherical_bessel_j_derivative, spherical_bessel_y,
    spherical_bessel_y_derivative, spherical_hankel_first_kind,
};

const GOLDEN_JSON: &str = include_str!("../fixtures/wolfram-wave-edge-v1.json");

#[derive(Deserialize)]
struct GoldenFixture {
    schema: String,
    spherical: Vec<SphericalCase>,
    legendre: Vec<LegendreCase>,
    mie_3d: Vec<MieCase>,
    cylinder_2d: Vec<CylinderCase>,
    greens: Vec<GreenCase>,
}

#[derive(Deserialize)]
struct ComplexStr {
    re: String,
    im: String,
}

impl ComplexStr {
    fn parse(&self) -> Complex64 {
        Complex64::new(parse_f64(&self.re), parse_f64(&self.im))
    }
}

#[derive(Deserialize)]
struct SphericalCase {
    name: String,
    x: String,
    order: usize,
    j: Vec<String>,
    y: Vec<String>,
    j_derivative: Vec<String>,
    y_derivative: Vec<String>,
}

#[derive(Deserialize)]
struct LegendreCase {
    name: String,
    x: String,
    order: usize,
    p: Vec<String>,
    p_derivative: Vec<String>,
}

#[derive(Deserialize)]
struct FieldPoint {
    r: String,
    theta: String,
    pressure: ComplexStr,
}

#[derive(Deserialize)]
struct MieCase {
    name: String,
    k: String,
    a: String,
    num_terms: usize,
    rcs: String,
    points: Vec<FieldPoint>,
}

#[derive(Deserialize)]
struct CylinderCase {
    name: String,
    k: String,
    a: String,
    num_terms: usize,
    cross_section: String,
    points: Vec<FieldPoint>,
}

#[derive(Deserialize)]
struct GreenCase {
    name: String,
    r: String,
    k: String,
    g3d: ComplexStr,
    g2d: ComplexStr,
    dg3d_dr: ComplexStr,
}

fn parse_f64(s: &str) -> f64 {
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("failed to parse Wolfram number '{s}': {e}"))
}

fn rel_err(actual: f64, expected: f64) -> f64 {
    let scale = expected.abs().max(1e-300);
    (actual - expected).abs() / scale
}

fn load_fixture() -> GoldenFixture {
    let fixture: GoldenFixture =
        serde_json::from_str(GOLDEN_JSON).expect("parse wolfram-wave-edge-v1.json");
    assert_eq!(fixture.schema, "sonium-wave.wolfram-edge-cases.v1");
    fixture
}

#[test]
fn wolfram_spherical_bessel_and_hankel_edge_cases() {
    let fixture = load_fixture();
    for case in &fixture.spherical {
        let x = parse_f64(&case.x);
        let j = spherical_bessel_j(case.order, x);
        let y = spherical_bessel_y(case.order, x);
        let jd = spherical_bessel_j_derivative(case.order, x);
        let yd = spherical_bessel_y_derivative(case.order, x);
        let h1 = spherical_hankel_first_kind(case.order, x, 1.0);

        for n in 0..case.order {
            let exp_j = parse_f64(&case.j[n]);
            let exp_y = parse_f64(&case.y[n]);
            let exp_jd = parse_f64(&case.j_derivative[n]);
            let exp_yd = parse_f64(&case.y_derivative[n]);

            // Tighter tolerance for j_n and j_n'; allow slightly looser tolerance
            // near roots of sin(x) where j_0(k*pi) is ~1e-16 rounding noise.
            if exp_j.abs() > 1e-14 {
                assert!(
                    rel_err(j[n], exp_j) < 1e-11,
                    "{} j_{n}({x}): got {} expected {} (rel={})",
                    case.name,
                    j[n],
                    exp_j,
                    rel_err(j[n], exp_j)
                );
            } else {
                assert!(
                    (j[n] - exp_j).abs() < 1e-14,
                    "{} j_{n}({x}) near zero: got {} expected {}",
                    case.name,
                    j[n],
                    exp_j
                );
            }

            if exp_jd.abs() > 1e-14 {
                assert!(
                    rel_err(jd[n], exp_jd) < 1e-10,
                    "{} j'_{n}({x}): got {} expected {} (rel={})",
                    case.name,
                    jd[n],
                    exp_jd,
                    rel_err(jd[n], exp_jd)
                );
            }

            if exp_y.is_finite() && exp_y.abs() < 1e290 {
                assert!(
                    rel_err(y[n], exp_y) < 1e-10,
                    "{} y_{n}({x}): got {} expected {} (rel={})",
                    case.name,
                    y[n],
                    exp_y,
                    rel_err(y[n], exp_y)
                );
                assert!(
                    rel_err(h1[n].im, exp_y) < 1e-10,
                    "{} Im(h1_{n}({x})): got {} expected {}",
                    case.name,
                    h1[n].im,
                    exp_y
                );
            }
            if exp_yd.is_finite() && exp_yd.abs() < 1e290 {
                assert!(
                    rel_err(yd[n], exp_yd) < 1e-10,
                    "{} y'_{n}({x}): got {} expected {} (rel={})",
                    case.name,
                    yd[n],
                    exp_yd,
                    rel_err(yd[n], exp_yd)
                );
            }

            // Hankel real part must match j_n exactly.
            assert_eq!(
                h1[n].re, j[n],
                "{} Re(h1_{n}({x})) diverged from j_{n}",
                case.name
            );
        }
    }
}

#[test]
fn wolfram_legendre_pole_and_near_pole_edge_cases() {
    let fixture = load_fixture();
    for case in &fixture.legendre {
        let x = parse_f64(&case.x);
        let p = legendre_polynomials(case.order, x);
        let dp = legendre_polynomials_derivative(case.order, x);

        for n in 0..case.order {
            let exp_p = parse_f64(&case.p[n]);
            let exp_dp = parse_f64(&case.p_derivative[n]);

            assert!(
                (p[n] - exp_p).abs() < 1e-12 * exp_p.abs().max(1.0),
                "{} P_{n}({x}): got {} expected {}",
                case.name,
                p[n],
                exp_p
            );
            assert!(
                (dp[n] - exp_dp).abs() < 1e-11 * exp_dp.abs().max(1.0),
                "{} P'_{n}({x}): got {} expected {}",
                case.name,
                dp[n],
                exp_dp
            );
        }
    }
}

#[test]
fn wolfram_mie_3d_scattering_edge_cases() {
    let fixture = load_fixture();
    for case in &fixture.mie_3d {
        let k = parse_f64(&case.k);
        let a = parse_f64(&case.a);
        let exp_rcs = parse_f64(&case.rcs);

        let rcs = sphere_rcs_3d(k, a, case.num_terms);
        assert!(
            rel_err(rcs, exp_rcs) < 1e-10,
            "{} RCS: got {} expected {} (rel={})",
            case.name,
            rcs,
            exp_rcs,
            rel_err(rcs, exp_rcs)
        );

        for pt in &case.points {
            let r = parse_f64(&pt.r);
            let theta = parse_f64(&pt.theta);
            let expected = pt.pressure.parse();
            let sol = sphere_scattering_3d(k, a, case.num_terms, vec![r], vec![theta]);
            let actual = sol.pressure[0];
            let err = (actual - expected).norm() / expected.norm().max(1e-15);
            assert!(
                err < 1e-10,
                "{} p(r={r}, theta={theta}): got {actual} expected {expected} (rel={err})",
                case.name
            );
        }
    }
}

#[test]
fn wolfram_cylinder_2d_scattering_edge_cases() {
    let fixture = load_fixture();
    for case in &fixture.cylinder_2d {
        let k = parse_f64(&case.k);
        let a = parse_f64(&case.a);
        let exp_sigma = parse_f64(&case.cross_section);

        let sigma = cylinder_scattering_cross_section_2d(k, a, case.num_terms);
        assert!(
            rel_err(sigma, exp_sigma) < 1e-10,
            "{} cross_section: got {} expected {} (rel={})",
            case.name,
            sigma,
            exp_sigma,
            rel_err(sigma, exp_sigma)
        );

        for pt in &case.points {
            let r = parse_f64(&pt.r);
            let theta = parse_f64(&pt.theta);
            let expected = pt.pressure.parse();
            let sol = cylinder_scattering_2d(k, a, case.num_terms, vec![r], vec![theta]);
            let actual = sol.pressure[0];
            let err = (actual - expected).norm() / expected.norm().max(1e-15);
            assert!(
                err < 1e-10,
                "{} p(r={r}, theta={theta}): got {actual} expected {expected} (rel={err})",
                case.name
            );
        }
    }
}

#[test]
fn wolfram_greens_functions_edge_cases() {
    let fixture = load_fixture();
    for case in &fixture.greens {
        let r = parse_f64(&case.r);
        let k = parse_f64(&case.k);
        let exp_g3 = case.g3d.parse();
        let exp_g2 = case.g2d.parse();
        let exp_dg3 = case.dg3d_dr.parse();

        let g3 = greens_function_3d(r, k);
        let g2 = greens_function_2d(r, k);
        let dg3 = greens_function_normal_derivative_3d(
            &Point::new_3d(0.0, 0.0, 0.0),
            &Point::new_3d(r, 0.0, 0.0),
            &[1.0, 0.0, 0.0],
            k,
        );

        let err3 = (g3 - exp_g3).norm() / exp_g3.norm();
        assert!(
            err3 < 1e-12,
            "{} G3D: got {g3} expected {exp_g3} (rel={err3})",
            case.name
        );

        let err2 = (g2 - exp_g2).norm() / exp_g2.norm();
        assert!(
            err2 < 1e-11,
            "{} G2D: got {g2} expected {exp_g2} (rel={err2})",
            case.name
        );

        let err_dg3 = (dg3 - exp_dg3).norm() / exp_dg3.norm();
        assert!(
            err_dg3 < 1e-12,
            "{} dG3D/dr: got {dg3} expected {exp_dg3} (rel={err_dg3})",
            case.name
        );
    }
}
