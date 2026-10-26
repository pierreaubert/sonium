//! Bounded source-tree reuse prototype at fixed first-order kernel accuracy.
//!
//! Reuses the production MLFMM source partition with new receiver batches.
//! This diagnostic does not enable a production approximation or native fallback.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::json;
use sonium_bem::core::assembly::mlfmm::build_cluster_tree;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::postprocess::pressure::prepared::{
    FieldQuadratureConfig, try_adaptive_field_coefficients,
};
use sonium_bem::core::types::{ClusterLevel, PhysicsParams};
use std::time::Instant;

fn leaves(tree: &[ClusterLevel], level: usize, index: usize, out: &mut Vec<(usize, usize)>) {
    let cluster = &tree[level].clusters[index];
    if cluster.sons.is_empty() {
        out.push((level, index));
    } else {
        for &child in &cluster.sons {
            leaves(tree, level + 1, child, out);
        }
    }
}
#[derive(Debug)]
struct Moments {
    center: [f64; 3],
    velocity: Complex64,
    velocity_first: [Complex64; 3],
    pressure_normal: [Complex64; 3],
    pressure_normal_first: [[Complex64; 3]; 3],
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = generate_icosphere_mesh(0.2, 2);
    let physics = PhysicsParams::new(2.5 * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let k = physics.wave_number;
    let trace: Vec<_> = mesh
        .elements
        .iter()
        .map(|e| {
            let r = e.center.iter().map(|x| x * x).sum::<f64>().sqrt();
            let p = Complex64::from_polar(1. / (4. * std::f64::consts::PI * r), k * r);
            let derivative = p
                * Complex64::new(-1. / r, k)
                * (0..3).map(|a| e.center[a] * e.normal[a] / r).sum::<f64>();
            (p, derivative / Complex64::new(0., physics.pressure_factor))
        })
        .collect();
    let theta: Vec<_> = (0..19)
        .map(|i| 0.1 + i as f64 * (std::f64::consts::PI - 0.2) / 18.)
        .collect();
    let mut rows = Vec::new();
    for leaf_size in [320, 32, 4, 1] {
        let started = Instant::now();
        let tree = build_cluster_tree(&mesh.elements, leaf_size, &physics);
        let mut selected = Vec::new();
        leaves(&tree, 0, 0, &mut selected);
        let mut coverage = vec![0; mesh.elements.len()];
        let mut moments = Vec::new();
        for (level, index) in selected {
            let cluster = &tree[level].clusters[index];
            let zero = Complex64::new(0., 0.);
            let mut m = Moments {
                center: cluster.center,
                velocity: zero,
                velocity_first: [zero; 3],
                pressure_normal: [zero; 3],
                pressure_normal_first: [[zero; 3]; 3],
            };
            for &source in &cluster.element_indices {
                coverage[source] += 1;
                let e = &mesh.elements[source];
                let (p, v) = trace[source];
                m.velocity += e.area * v;
                for a in 0..3 {
                    m.velocity_first[a] += e.area * v * (e.center[a] - m.center[a]);
                    m.pressure_normal[a] += e.area * p * e.normal[a];
                    for b in 0..3 {
                        m.pressure_normal_first[a][b] +=
                            e.area * p * e.normal[a] * (e.center[b] - m.center[b]);
                    }
                }
            }
            moments.push(m);
        }
        if coverage.iter().any(|&n| n != 1) {
            return Err("source partition is incomplete or overlaps".into());
        }
        let setup_ms = started.elapsed().as_secs_f64() * 1000.;
        for radius in [0.25, 0.5, 2.4, 24.] {
            let points: Vec<_> = theta
                .iter()
                .map(|t| [radius * t.sin(), 0., radius * t.cos()])
                .collect();
            let started = Instant::now();
            let mut reference = Vec::new();
            for &point in &points {
                let mut sum = Complex64::new(0., 0.);
                for (source, e) in mesh.elements.iter().enumerate() {
                    let vertices = [
                        mesh.nodes[e.connectivity[0]],
                        mesh.nodes[e.connectivity[1]],
                        mesh.nodes[e.connectivity[2]],
                    ];
                    let c = try_adaptive_field_coefficients(
                        vertices,
                        point,
                        k,
                        false,
                        FieldQuadratureConfig::default(),
                    )?;
                    sum += c.values[0] * trace[source].0
                        - Complex64::new(0., physics.pressure_factor)
                            * c.values[1]
                            * trace[source].1;
                }
                reference.push(sum);
            }
            let reference_ms = started.elapsed().as_secs_f64() * 1000.;
            for order in [0, 1] {
                let started = Instant::now();
                let mut actual = Vec::new();
                for &x in &points {
                    let mut sum = Complex64::new(0., 0.);
                    for m in &moments {
                        let delta = std::array::from_fn::<_, 3, _>(|a| m.center[a] - x[a]);
                        let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let unit = delta.map(|v| v / r);
                        let g = Complex64::from_polar(1. / (4. * std::f64::consts::PI * r), k * r);
                        let a = Complex64::new(-1. / r, k);
                        let b = a * a + Complex64::new(1. / (r * r), 0.);
                        let derivative = unit.map(|u| g * a * u);
                        let mut d = Complex64::new(0., 0.);
                        let mut s = g * m.velocity;
                        for i in 0..3 {
                            d += derivative[i] * m.pressure_normal[i];
                            if order == 1 {
                                s += derivative[i] * m.velocity_first[i];
                                for j in 0..3 {
                                    let diagonal = if i == j { 1. } else { 0. };
                                    let hessian = g
                                        * (b * unit[i] * unit[j]
                                            + a * (diagonal - unit[i] * unit[j]) / r);
                                    d += hessian * m.pressure_normal_first[i][j];
                                }
                            }
                        }
                        sum += d - Complex64::new(0., physics.pressure_factor) * s;
                    }
                    actual.push(sum);
                }
                let action_ms = started.elapsed().as_secs_f64() * 1000.;
                let error = (actual
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| (*a - *b).norm_sqr())
                    .sum::<f64>()
                    / reference.iter().map(|v| v.norm_sqr()).sum::<f64>())
                .sqrt();
                rows.push(json!({"leaf_size":leaf_size,"clusters":moments.len(),"kernel_taylor_order":order,"receiver_radius":radius,"setup_ms":setup_ms,"action_ms_single_trial":action_ms,"adaptive_reference_ms_single_trial":reference_ms,"relative_discrete_potential_error":error,"integral_budget_pass":error<=1e-6}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.b6-hierarchy-prototype/v1","N":mesh.elements.len(),"k":k,"receiver_count":theta.len(),"source_geometry":"production MLFMM build_cluster_tree, every source exactly once","reuse":"source partition and moments retained while receiver batches change","integral_target":1e-6,"rows":rows,"limits":"bounded order0/1 CPU source-to-target prototype, no native admission and no general no-go claim for high-order MLFMM expansions"})
        )?
    );
    Ok(())
}
