//! Shared deterministic fixtures for the B2 bounded studies.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::{Value, json};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::{BoundaryCondition, Cluster, Element};
use std::time::Instant;
pub(super) fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

pub(super) fn norm(v: &[Complex64]) -> f64 {
    v.iter().fold(0.0, |n, z| n.hypot(z.norm()))
}

pub(super) fn relative(a: &[Complex64], b: &[Complex64]) -> f64 {
    norm(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>()) / norm(a).max(1e-300)
}

pub(super) fn quantiles(mut values: Vec<f64>) -> Value {
    values.sort_by(f64::total_cmp);
    json!({"min":values[0],"p50":values[values.len()/2],"max":values[values.len()-1]})
}

pub(super) fn probes(n: usize) -> Vec<(String, Vec<Complex64>)> {
    let mut result = vec![
        ("constant".into(), vec![Complex64::new(1.0, 0.0); n]),
        (
            "localized".into(),
            (0..n)
                .map(|i| Complex64::new(f64::from(i == n / 3), 0.0))
                .collect(),
        ),
        (
            "oscillatory".into(),
            (0..n)
                .map(|i| Complex64::from_polar(1.0, i as f64 * 2.399963229728653))
                .collect(),
        ),
    ];
    for seed in [17_u64, 41, 103] {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        result.push((
            format!("random-{seed}"),
            (0..n).map(|_| Complex64::new(next(), next())).collect(),
        ));
    }
    result
}

fn update_geometry(elements: &mut [Element], nodes: &[[f64; 3]], interior: bool) {
    for (i, e) in elements.iter_mut().enumerate() {
        let a = nodes[e.connectivity[0]];
        let b = nodes[e.connectivity[1]];
        let c = nodes[e.connectivity[2]];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let w = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let length = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        e.area = length / 2.0;
        e.normal = w.map(|x| x / length * if interior { -1.0 } else { 1.0 });
        e.center = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        e.node_normals = vec![e.normal; 3];
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::default()]);
    }
}

pub(super) fn fixture(
    subdivision: usize,
    geometry: &str,
) -> Result<(Vec<Element>, Vec<[f64; 3]>), String> {
    let mesh = generate_icosphere_mesh(1.0, subdivision);
    let mut nodes = mesh.nodes;
    let mut elements = mesh.elements;
    match geometry {
        "sphere" | "interior" => {}
        "ellipsoid" => {
            for p in &mut nodes {
                p[1] *= 0.65;
                p[2] *= 1.4;
            }
        }
        "graded" => {
            for p in &mut nodes {
                let z = p[2];
                p[2] = z + 0.35 * (1.0 - z * z);
                let l = p.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in p {
                    *x /= l;
                }
            }
        }
        "separated" | "gap" => {
            let distance = if geometry == "gap" { 2.02 } else { 6.0 };
            let offset = nodes.len();
            let original = nodes.clone();
            nodes.extend(original.into_iter().map(|mut p| {
                p[0] += distance;
                p
            }));
            let extra = elements
                .iter()
                .cloned()
                .map(|mut e| {
                    for i in &mut e.connectivity {
                        *i += offset;
                    }
                    e
                })
                .collect::<Vec<_>>();
            elements.extend(extra);
        }
        _ => return Err(format!("unknown geometry {geometry}")),
    }
    update_geometry(&mut elements, &nodes, geometry == "interior");
    Ok((elements, nodes))
}

pub(super) fn clusters(elements: &[Element]) -> Vec<Cluster> {
    clusters_with_leaf(elements, 32)
}

pub(super) fn clusters_with_leaf(elements: &[Element], leaf: usize) -> Vec<Cluster> {
    let centers = elements.iter().map(|e| e.center).collect::<Vec<_>>();
    let mut tree = sonium_bem::core::mesh::octree::Octree::build(&centers, leaf, 8);
    tree.compute_interaction_lists(1.2);
    let leaves = tree.leaves();
    let map = leaves
        .iter()
        .enumerate()
        .map(|(i, &node)| (node, i))
        .collect::<std::collections::HashMap<_, _>>();
    leaves
        .iter()
        .map(|&i| {
            let n = &tree.nodes[i];
            let mut c = Cluster::new(n.center);
            c.radius = n.radius();
            c.element_indices = n.element_indices.clone();
            c.num_elements = c.element_indices.len();
            c.near_clusters = n
                .near_clusters
                .iter()
                .filter_map(|j| map.get(j).copied())
                .collect();
            c.far_clusters = n
                .far_clusters
                .iter()
                .filter_map(|j| map.get(j).copied())
                .collect();
            c
        })
        .collect()
}
