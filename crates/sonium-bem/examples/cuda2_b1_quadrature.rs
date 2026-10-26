//! Independent graded-Duffy characterization of fixed and adaptive panel rules.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::integration::gauss::gauss_legendre;
use sonium_bem::core::integration::regular::{
    regular_integration, regular_integration_error_estimate,
};
use sonium_bem::core::integration::singular::{MAX_SUBELEMENTS, generate_subelements};
use sonium_bem::core::types::{ElementType, IntegrationResult, PhysicsParams};
use sonium_solvers::dense::DenseMatrix;

fn channels(r: &IntegrationResult) -> [Complex64; 4] {
    [
        r.g_integral,
        r.dg_dn_integral,
        r.dg_dnx_integral,
        r.d2g_dnxdny_integral,
    ]
}

// Target-centered triangular fan with geometrically graded radial intervals.
// This reference does not call the production panel integration/chart builder.
fn reference(x: f64, y: f64, d: f64, k: f64, order: usize) -> [Complex64; 4] {
    let vertices = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let (q, w) = gauss_legendre(order);
    let mut cuts = vec![0.0, d.min(1.0)];
    while *cuts.last().unwrap() < 1.0 {
        cuts.push((cuts.last().unwrap() * 2.0).min(1.0));
    }
    let mut out = [Complex64::default(); 4];
    for edge in 0..3 {
        let a = [vertices[edge][0] - x, vertices[edge][1] - y];
        let b = [
            vertices[(edge + 1) % 3][0] - x,
            vertices[(edge + 1) % 3][1] - y,
        ];
        let determinant: f64 = a[0] * b[1] - a[1] * b[0];
        if determinant.abs() < 1e-16 {
            continue;
        }
        for cut in cuts.windows(2) {
            for (&qu, &wu) in q.iter().zip(&w) {
                let u = (cut[0] + cut[1]) * 0.5 + qu * (cut[1] - cut[0]) * 0.5;
                for (&qv, &wv) in q.iter().zip(&w) {
                    let v = (qv + 1.0) * 0.5;
                    let px = u * (a[0] * (1.0 - v) + b[0] * v);
                    let py = u * (a[1] * (1.0 - v) + b[1] * v);
                    let r = (px * px + py * py + d * d).sqrt();
                    let weight = determinant.abs() * u * wu * wv * (cut[1] - cut[0]) * 0.25;
                    let g = Complex64::from_polar(weight / (4.0 * std::f64::consts::PI * r), k * r);
                    let hb = g * Complex64::new(-1.0 / r, k);
                    let r1 = -d / r;
                    let r2 = d / r;
                    out[0] += g;
                    out[1] += hb * r1;
                    out[2] += hb * r2;
                    out[3] += g * Complex64::new(
                        (3.0 / (r * r) - k * k) * r1 * r2 + 1.0 / (r * r),
                        -k / r * (3.0 * r1 * r2 + 1.0),
                    );
                }
            }
        }
    }
    out
}

fn errors(a: [Complex64; 4], b: [Complex64; 4]) -> [f64; 4] {
    std::array::from_fn(|i| (a[i] - b[i]).norm() / (1e-8 + b[i].norm()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut coords = DenseMatrix::zeros(3, 3);
    coords[[1, 0]] = 1.0;
    coords[[2, 1]] = 1.0;
    let area = 0.5;
    let h = f64::sqrt(area);
    let mut rows = Vec::new();
    for (location, x, y) in [
        ("center", 1.0 / 3.0, 1.0 / 3.0),
        ("edge", 0.5, 0.0),
        ("vertex", 0.0, 0.0),
    ] {
        for dh in [10.0, 1.0, 0.1, 0.01, 0.001] {
            for k in [1e-8, 0.05, 5.0, 25.0] {
                let d = dh * h;
                let physics = PhysicsParams::new(
                    k * 343.0 / (2.0 * std::f64::consts::PI),
                    343.0,
                    1.21,
                    false,
                );
                let source = [x, y, d];
                let normal = [0.0, 0.0, 1.0];
                let lo = reference(x, y, d, k, 48);
                let hi = reference(x, y, d, k, 72);
                let reference_error = errors(lo, hi);
                let sub = generate_subelements(&source, &coords, ElementType::Tri3, area);
                let coverage: f64 = sub
                    .iter()
                    .map(|s| {
                        s.tri_vertices.map_or(s.factor * s.factor, |v| {
                            ((v[1].0 - v[0].0) * (v[2].1 - v[0].1)
                                - (v[2].0 - v[0].0) * (v[1].1 - v[0].1))
                                .abs()
                        })
                    })
                    .sum();
                let adaptive = regular_integration(
                    &source,
                    &normal,
                    &coords,
                    ElementType::Tri3,
                    area,
                    &physics,
                    None,
                    0,
                    false,
                );
                let adaptive_error = errors(channels(&adaptive), hi);
                let mut estimates = Vec::new();
                for (coarse, fine) in [(4, 5), (7, 8), (15, 16)] {
                    let estimate = regular_integration_error_estimate(
                        &source,
                        &normal,
                        &coords,
                        ElementType::Tri3,
                        &physics,
                        coarse,
                        fine,
                    )?;
                    let actual = errors(channels(&estimate.fine), hi);
                    let accepted = estimate.is_converged(1e-8, 1e-6);
                    estimates.push(serde_json::json!({"orders":[coarse,fine],"accepted":accepted,"estimated_max_relative":estimate.error.max_relative,"actual_relative_by_channel":actual,"false_accept":accepted&&actual.into_iter().any(|e|e>1e-6)}));
                }
                rows.push(serde_json::json!({"location":location,"d_over_h":dh,"k":k,"kh":k*h,"subelements":sub.len(),"cap_hit":false,"legacy_limit":MAX_SUBELEMENTS,"checked_leaf_limit":4096,"exceeds_legacy_limit":sub.len()>=MAX_SUBELEMENTS,"coverage":coverage,"complete_partition":(coverage-1.0).abs()<1e-12,"reference_orders":[48,72],"reference_relative_difference":reference_error,"reference_resolved":reference_error.into_iter().all(|e|e<1e-8),"adaptive_relative_by_channel":adaptive_error,"adjacent_estimates":estimates}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"schema":"sonium.cuda2-bem.b1-quadrature/v1","channels":["G","H","Ht","E"],"geometry":"unit right triangle","rows":rows})
        )?
    );
    Ok(())
}
