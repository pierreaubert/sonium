//! Bounded target-specific Helmholtz QBX prototype for one flat triangle.
//!
//! Axis-aligned local addition-theorem coefficients certify coefficient
//! quadrature and expansion truncation separately. No boundary-limit API or
//! smooth-surface/corner capability is enabled by this diagnostic.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::json;
use sonium_bem::core::integration::gauss::gauss_legendre;
use sonium_bem::core::postprocess::pressure::prepared::try_adaptive_field_coefficients;
use sonium_wave::special::spherical::{spherical_bessel_j, spherical_hankel_first_kind};
use std::time::Instant;

fn coefficients(anchor: [f64; 2], height: f64, k: f64, p: usize, n: usize) -> Vec<[Complex64; 2]> {
    let vertices = [[0., 0.], [1., 0.], [0., 1.]];
    let (nodes, weights) = gauss_legendre(n);
    let mut result = vec![[Complex64::new(0., 0.); 2]; p + 1];
    for edge in 0..3 {
        let a = std::array::from_fn::<_, 2, _>(|i| vertices[edge][i] - anchor[i]);
        let b = std::array::from_fn::<_, 2, _>(|i| vertices[(edge + 1) % 3][i] - anchor[i]);
        let jac = (a[0] * b[1] - a[1] * b[0]).abs();
        if jac == 0. {
            continue;
        }
        for (&u, &wu) in nodes.iter().zip(&weights) {
            let s = (u + 1.) * 0.5;
            let direction = std::array::from_fn::<_, 2, _>(|i| (1. - s) * a[i] + s * b[i]);
            let length = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = height / length;
            let extent = (1. / scale).asinh();
            for (&v, &wv) in nodes.iter().zip(&weights) {
                let z = (v + 1.) * 0.5 * extent;
                let t = scale * z.sinh();
                let dt = scale * z.cosh() * extent * 0.5;
                let r = (height * height + t * t * length * length).sqrt();
                let cosine = height / r;
                let hankel = spherical_hankel_first_kind(p + 2, k * r, 1.);
                let mut legendre = vec![0.; p + 1];
                let mut derivative = vec![0.; p + 1];
                legendre[0] = 1.;
                if p > 0 {
                    legendre[1] = cosine;
                    derivative[1] = 1.;
                }
                for l in 2..=p {
                    legendre[l] = ((2 * l - 1) as f64 * cosine * legendre[l - 1]
                        - (l - 1) as f64 * legendre[l - 2])
                        / l as f64;
                    derivative[l] = ((2 * l - 1) as f64
                        * (legendre[l - 1] + cosine * derivative[l - 1])
                        - (l - 1) as f64 * derivative[l - 2])
                        / l as f64;
                }
                let weight = wu * wv * 0.5 * jac * t * dt;
                for l in 0..=p {
                    let radial_derivative = hankel[l] * (l as f64 / r) - hankel[l + 1] * k;
                    let d = -radial_derivative * cosine * legendre[l]
                        - hankel[l] * derivative[l] * (1. - cosine * cosine) / r;
                    result[l][0] += d * weight;
                    result[l][1] += hankel[l] * legendre[l] * weight;
                }
            }
        }
    }
    result
}
fn evaluate(
    coefficients: &[[Complex64; 2]],
    height: f64,
    distance: f64,
    k: f64,
    p: usize,
) -> [Complex64; 2] {
    let j = spherical_bessel_j(p + 1, k * (height - distance));
    let mut result = [Complex64::new(0., 0.); 2];
    for l in 0..=p {
        for layer in 0..2 {
            result[layer] += coefficients[l][layer] * j[l] * (2 * l + 1) as f64;
        }
    }
    result.map(|z| z * Complex64::new(0., k / (4. * std::f64::consts::PI)))
}
fn relative(a: [Complex64; 2], b: [Complex64; 2]) -> f64 {
    ((a[0] - b[0]).norm_sqr() + (a[1] - b[1]).norm_sqr()).sqrt()
        / (b[0].norm_sqr() + b[1].norm_sqr()).sqrt()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let k = 0.5;
    let mut rows = Vec::new();
    for anchor in [[1. / 3., 1. / 3.], [0.5, 0.], [0., 0.]] {
        for height in [0.05, 0.2] {
            let start = Instant::now();
            let a = coefficients(anchor, height, k, 32, 48);
            let b = coefficients(anchor, height, k, 32, 72);
            let coefficient_ms = start.elapsed().as_secs_f64() * 1000.;
            for distance in [0.01, 0.001] {
                let adaptive_started = Instant::now();
                let exact = try_adaptive_field_coefficients(
                    triangle,
                    [anchor[0], anchor[1], distance],
                    k,
                    false,
                    Default::default(),
                )?;
                let adaptive_ms = adaptive_started.elapsed().as_secs_f64() * 1000.;
                let reference = [exact.values[0], exact.values[1]];
                for order in [4, 8, 16, 32] {
                    let start = Instant::now();
                    let actual = evaluate(&b, height, distance, k, order);
                    let action_us = start.elapsed().as_secs_f64() * 1e6;
                    let coefficient_error =
                        relative(evaluate(&a, height, distance, k, order), actual);
                    let truncation_error = relative(actual, reference);
                    rows.push(json!({"anchor":anchor,"center_height":height,"distance":distance,"order":order,"coefficient_quadrature48_72_change":coefficient_error,"expansion_vs_adaptive_error":truncation_error,"integral_budget_pass":coefficient_error<1e-8 && truncation_error<=1e-6,"adaptive_reference_ms_single_trial":adaptive_ms,"adaptive_leaves":exact.leaves,"coefficient_setup_ms_single_trial":coefficient_ms,"target_action_us_single_trial":action_us}));
                }
            }
        }
    }
    // A center above the opposite wall of a 0.002-wide gap has a source inside
    // its target expansion ball. Detect this invalid placement before evaluation.
    let gap = 0.002;
    let center_height = 0.05;
    let target_distance = 0.001;
    let target_radius: f64 = center_height - target_distance;
    let opposite_source_radius: f64 = (center_height - gap).abs();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.b6-qbx-prototype/v1","k":k,"integral_target":1e-6,"coefficient_reference_target":1e-8,"rows":rows,"gap_placement":{"gap":gap,"center_height":center_height,"target_radius":target_radius,"opposite_source_radius":opposite_source_radius,"admitted":target_radius<opposite_source_radius},"scope":"axis-aligned Helmholtz target-specific Legendre addition theorem, single flat panel, pressure channels only, orders4/8/16/32, no FMM acceleration, no production admission","references":["https://arxiv.org/abs/1603.08366","https://arxiv.org/abs/1811.01110"]})
        )?
    );
    Ok(())
}
