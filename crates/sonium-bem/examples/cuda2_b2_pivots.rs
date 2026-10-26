//! Bounded far-panel ACA sampling across independent blocks, with CPU decisions.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::json;
use sonium_bem::core::{
    assembly::hmatrix::{
        AcaVariant, LowRankPrecision, build_hmatrix_with_variant_precision_and_beta,
    },
    integration::{
        gauss::triangle_quadrature,
        regular::{QUASI_SINGULAR_THRESHOLD, regular_integration_with_normals},
        singular::try_generate_subelements,
    },
    types::{Element, ElementType, PhysicsParams},
};
use sonium_compute::{BemQuadraturePairC64, BemQuadratureSampleC64, CudaBackend};
use sonium_solvers::dense::DenseMatrix;
use std::{collections::HashMap, time::Instant};
#[path = "cuda2_b2_support/mod.rs"]
#[allow(dead_code, reason = "shared deterministic study fixtures")]
mod support;
use support::{clusters, elapsed_ms, fixture};

fn coords(e: &Element, nodes: &[[f64; 3]]) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(3, 3, |i, j| nodes[e.connectivity[i]][j])
}
fn cpu(i: usize, j: usize, elements: &[Element], nodes: &[[f64; 3]], p: &PhysicsParams) -> C {
    let a = &elements[i];
    let b = &elements[j];
    let r = regular_integration_with_normals(
        &a.center,
        &a.normal,
        &coords(b, nodes),
        ElementType::Tri3,
        b.area,
        p,
        None,
        0,
        false,
        None,
    );
    PhysicsParams::optimal_formulation_sign(p.wave_number)
        * (r.dg_dn_integral * p.gamma() * p.tau
            + r.d2g_dnxdny_integral * p.burton_miller_beta_scaled(1.))
}
fn pack(
    requests: &[(usize, usize)],
    elements: &[Element],
    nodes: &[[f64; 3]],
) -> Result<(Vec<BemQuadraturePairC64>, Vec<BemQuadratureSampleC64>), String> {
    let mut pairs = Vec::new();
    let mut samples = Vec::new();
    let mut cache = HashMap::new();
    for &(i, j) in requests {
        let a = &elements[i];
        let b = &elements[j];
        let distance = a
            .center
            .iter()
            .zip(b.center)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        if i == j || distance / b.area.sqrt() < QUASI_SINGULAR_THRESHOLD {
            return Err("far-only prototype received near pair".into());
        }
        let (offset, count) = if let Some(&r) = cache.get(&j) {
            r
        } else {
            let start = samples.len();
            let co = coords(b, nodes);
            let sub = try_generate_subelements(&a.center, &co, ElementType::Tri3, b.area)
                .map_err(|e| e.to_string())?;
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
            if (coverage - 1.).abs() > 1e-12 {
                return Err("incomplete chart coverage".into());
            }
            for s in sub {
                for (xi, eta, w) in triangle_quadrature(s.gauss_order) {
                    let (xi, eta, w) = if let Some(v) = s.tri_vertices {
                        let l = 1. - xi - eta;
                        let det = ((v[1].0 - v[0].0) * (v[2].1 - v[0].1)
                            - (v[2].0 - v[0].0) * (v[1].1 - v[0].1))
                            .abs();
                        (
                            v[0].0 * l + v[1].0 * xi + v[2].0 * eta,
                            v[0].1 * l + v[1].1 * xi + v[2].1 * eta,
                            w * det,
                        )
                    } else {
                        (
                            s.xi_center + xi * s.factor,
                            s.eta_center + eta * s.factor,
                            w * s.factor * s.factor,
                        )
                    };
                    let position = std::array::from_fn(|k| {
                        co[(0, k)] * (1. - xi - eta) + co[(1, k)] * xi + co[(2, k)] * eta
                    });
                    samples.push(BemQuadratureSampleC64::full(
                        position,
                        b.normal,
                        w * 2. * b.area,
                        1.,
                    ));
                }
            }
            let range = (start as u64, (samples.len() - start) as u64);
            cache.insert(j, range);
            range
        };
        pairs.push(BemQuadraturePairC64::new(a.center, a.normal, offset, count));
    }
    Ok((pairs, samples))
}
struct Block {
    rows: Vec<usize>,
    cols: Vec<usize>,
    u: Vec<Vec<C>>,
    v: Vec<Vec<C>>,
    pivot: usize,
    used: Vec<bool>,
}
fn main() -> Result<(), String> {
    let (elements, nodes) = fixture(3, "sphere")?;
    let p = PhysicsParams::new(5. * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let c = clusters(&elements);
    let h = build_hmatrix_with_variant_precision_and_beta(
        &elements,
        &nodes,
        &c,
        &p,
        1e-5,
        64,
        AcaVariant::Hca,
        LowRankPrecision::F64,
        PhysicsParams::optimal_formulation_sign(p.wave_number),
        p.burton_miller_beta_scaled(1.),
    );
    let mut accepted = h.low_rank_blocks.iter().collect::<Vec<_>>();
    accepted.sort_by_key(|b| std::cmp::Reverse(b.factors.bytes()));
    let mut blocks = accepted
        .into_iter()
        .filter_map(|b| {
            let rows = h.cluster_dof_indices[b.source_cluster].clone();
            let cols = h.cluster_dof_indices[b.field_cluster].clone();
            let far = rows.iter().all(|&i| {
                cols.iter().all(|&j| {
                    elements[i]
                        .center
                        .iter()
                        .zip(elements[j].center)
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        / elements[j].area.sqrt()
                        >= QUASI_SINGULAR_THRESHOLD
                })
            });
            far.then(|| Block {
                used: vec![false; rows.len()],
                rows,
                cols,
                u: Vec::new(),
                v: Vec::new(),
                pivot: 0,
            })
        })
        .take(32)
        .collect::<Vec<_>>();
    if blocks.len() < 2 {
        return Err("insufficient independent far blocks".into());
    }
    let backend = CudaBackend::new(0).map_err(|e| e.to_string())?;
    let mut records = Vec::new();
    let mut max_error = 0.0_f64;
    // Each block's column request depends on its completed pivot row. The next
    // pivot row depends on the completed column, never parallel pivots in a block.
    for stage in 0..8 {
        let mut row_residuals: Vec<Vec<C>> = Vec::new();
        let mut pivot_columns: Vec<usize> = Vec::new();
        for column_pass in [false, true] {
            let mut requests = Vec::new();
            let mut ranges = Vec::new();
            for (bi, b) in blocks.iter().enumerate() {
                let start = requests.len();
                if column_pass {
                    requests.extend(b.rows.iter().map(|&i| (i, b.cols[pivot_columns[bi]])));
                } else {
                    requests.extend(b.cols.iter().map(|&j| (b.rows[b.pivot], j)));
                }
                ranges.push(start..requests.len());
            }
            let t = Instant::now();
            let (pairs, samples) = pack(&requests, &elements, &nodes)?;
            let packing = elapsed_ms(t);
            let t = Instant::now();
            let expected = requests
                .iter()
                .map(|&(i, j)| cpu(i, j, &elements, &nodes, &p))
                .collect::<Vec<_>>();
            let cpu_ms = elapsed_ms(t);
            let t = Instant::now();
            let raw = backend
                .try_bem_quadrature_pair_c64_batch(
                    &pairs,
                    &samples,
                    p.wave_number,
                    p.harmonic_factor,
                )
                .map_err(|e| e.to_string())?;
            let gpu_ms = elapsed_ms(t);
            let values = raw
                .iter()
                .map(|r| {
                    PhysicsParams::optimal_formulation_sign(p.wave_number)
                        * (r.h * p.gamma() * p.tau + r.e * p.burton_miller_beta_scaled(1.))
                })
                .collect::<Vec<_>>();
            for (a, b) in expected.iter().zip(&values) {
                let error = (*a - *b).norm() / a.norm().max(1e-30);
                max_error = max_error.max(error);
                if error > 1e-11 {
                    return Err(format!("independent entry error {error:e}"));
                }
            }
            records.push(json!({"stage":stage,"pass":if column_pass{"column"}else{"row"},"independent_blocks":blocks.len(),"pairs":pairs.len(),"samples":samples.len(),"packing_ms":packing,"matched_cpu_entries_ms":cpu_ms,"gpu_upload_evaluate_readback_ms":gpu_ms}));
            for (bi, b) in blocks.iter_mut().enumerate() {
                let mut r = values[ranges[bi].clone()].to_vec();
                for (u, v) in b.u.iter().zip(&b.v) {
                    for (q, z) in r.iter_mut().enumerate() {
                        *z -= if column_pass {
                            u[q] * v[pivot_columns[bi]]
                        } else {
                            u[b.pivot] * v[q]
                        };
                    }
                }
                if column_pass {
                    let pivot = row_residuals[bi][pivot_columns[bi]];
                    if pivot.norm() < 1e-25 {
                        return Err("bounded prototype exhausted pivot".into());
                    }
                    for z in &mut r {
                        *z /= pivot;
                    }
                    b.used[b.pivot] = true;
                    b.pivot = (0..r.len())
                        .filter(|&i| !b.used[i])
                        .max_by(|&i, &j| r[i].norm().total_cmp(&r[j].norm()))
                        .ok_or("no unused pivot")?;
                    b.u.push(r);
                    b.v.push(row_residuals[bi].clone());
                } else {
                    let pivot = (0..r.len())
                        .max_by(|&i, &j| r[i].norm().total_cmp(&r[j].norm()))
                        .ok_or("empty row")?;
                    pivot_columns.push(pivot);
                    row_residuals.push(r);
                }
            }
        }
    }
    println!("{}",serde_json::to_string_pretty(&json!({"schema":"sonium.cuda2-bem.batched-pivot/v1","blocks":blocks.len(),"sequential_stages":8,"max_independent_entry_error":max_error,"records":records,"scope":"bounded real ACA row/column requests; CPU pivot decisions and c64 factor updates; native upload/evaluation/readback across independent far blocks; no production compression policy change","performance_scope":"stage characterization including first JIT; no controlled 3x10 promotion claim"})).map_err(|e|e.to_string())?);
    Ok(())
}
