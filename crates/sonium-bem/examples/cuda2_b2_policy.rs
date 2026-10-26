//! Explicit compression policy experiments; production admission is unchanged.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::json;
use sonium_bem::core::{
    assembly::{
        hmatrix::{
            AcaVariant, HMatrix, LowRankPrecision, build_hmatrix_with_variant_precision_and_beta,
        },
        tbem::build_tbem_system_stabilized,
    },
    types::PhysicsParams,
};
use std::time::Instant;
#[path = "cuda2_b2_support/mod.rs"]
#[allow(dead_code, reason = "shared bounded study fixtures")]
mod support;
use support::{clusters_with_leaf, elapsed_ms, fixture, probes, relative};
fn errors(h: &HMatrix, tests: &[(String, Vec<C>)], references: &[Vec<C>]) -> Vec<f64> {
    tests
        .iter()
        .zip(references)
        .map(|((_, x), r)| relative(r, &h.matvec(x)))
        .collect()
}
fn main() -> Result<(), String> {
    let (elements, nodes) = fixture(3, "sphere")?;
    let p = PhysicsParams::new(5. * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let sign = PhysicsParams::optimal_formulation_sign(p.wave_number);
    let beta = p.burton_miller_beta_scaled(1.);
    let direct = build_tbem_system_stabilized(&elements, &nodes, &p, sign, 1.).matrix;
    let mut tests = probes(elements.len());
    let x = sonium_solvers::lu_solve(&direct, &tests[0].1).map_err(|e| e.to_string())?;
    tests.push(("solver_generated".into(), x));
    let references = tests
        .iter()
        .map(|(_, x)| direct.matvec(x))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for leaf in [32, 16, 8] {
        let clusters = clusters_with_leaf(&elements, leaf);
        let t = Instant::now();
        let h = build_hmatrix_with_variant_precision_and_beta(
            &elements,
            &nodes,
            &clusters,
            &p,
            1e-5,
            2,
            AcaVariant::Hca,
            LowRankPrecision::F64,
            sign,
            beta,
        );
        let setup = elapsed_ms(t);
        let fallback = h
            .dense_blocks
            .iter()
            .filter(|b| {
                !clusters[b.source_cluster]
                    .near_clusters
                    .contains(&b.field_cluster)
            })
            .count();
        rows.push(json!({"experiment":"rankcap2_further_geometric_subdivision_vs_dense_fallback","leaf":leaf,"depth":8,"interaction":1.2,"setup_ms":setup,"bytes":h.memory_bytes,"low_rank_blocks":h.low_rank_blocks.len(),"dense_blocks":h.dense_blocks.len(),"dense_fallback_blocks":fallback,"probe_errors":errors(&h,&tests,&references),"unresolved_retained":h.rank_stats().saturated_count}));
    }
    let clusters = clusters_with_leaf(&elements, 32);
    for tolerance in [1e-3, 1e-5, 1e-7] {
        let t = Instant::now();
        let h = build_hmatrix_with_variant_precision_and_beta(
            &elements,
            &nodes,
            &clusters,
            &p,
            tolerance,
            64,
            AcaVariant::Hca,
            LowRankPrecision::F64,
            sign,
            beta,
        );
        rows.push(json!({"experiment":"uniform_ACA_tolerance_sensitivity","tolerance":tolerance,"setup_ms":elapsed_ms(t),"bytes":h.memory_bytes,"rank_sum":h.low_rank_blocks.iter().map(|b|b.rank).sum::<usize>(),"probe_errors":errors(&h,&tests,&references)}));
        if tolerance == 1e-5 {
            let mut q = h.clone();
            let t = Instant::now();
            let mut original_norm = 0.0_f64;
            let mut error_bound = 0.0_f64;
            let mut reports = Vec::new();
            for b in &mut q.low_rank_blocks {
                let (u, v) = match &b.factors {
                    sonium_bem::core::assembly::hmatrix::LowRankFactors::F64 { u, v } => (u, v),
                    _ => return Err("expected c64 factors".into()),
                };
                let block_norm = (0..u.nrows())
                    .flat_map(|i| (0..v.nrows()).map(move |j| (i, j)))
                    .map(|(i, j)| (0..b.rank).map(|k| u[(i, k)] * v[(j, k)]).sum::<C>())
                    .fold(0.0_f64, |s, z| s.hypot(z.norm()));
                // A fixed bounded area weight changes the per-block budget. Every block
                // is still directly certified, and disjoint blocks give a Frobenius bound.
                let budget = 1e-6
                    * (32. / (u.nrows().max(v.nrows()) as f64))
                        .sqrt()
                        .clamp(0.5, 2.);
                original_norm = original_norm.hypot(block_norm);
                let r = b.try_recompress_qr(budget).map_err(|e| e.to_string())?;
                error_bound = error_bound.hypot(block_norm * r.relative_factor_error);
                reports.push(json!({"tolerance":budget,"ranks":r.ranks,"certified_relative_error":r.relative_factor_error}));
            }
            rows.push(json!({"experiment":"block_specific_recompression_budget","setup_ms":elapsed_ms(t),"relative_frobenius_bound_to_original_low_rank_submatrix":error_bound/original_norm.max(1e-300),"scope":"disjoint low-rank blocks; exact block reconstruction certification; direct physical operator probes remain independent","reports":reports,"probe_errors":errors(&q,&tests,&references)}));
        }
    }
    println!("{}",serde_json::to_string_pretty(&json!({"schema":"sonium.cuda2-bem.compression-policy/v1","N":elements.len(),"kD":10,"production_tree":"Octree32/depth8/interaction1.2 remains unchanged","rows":rows,"timing_scope":"bounded setup characterization, no 3x10 timing promotion"})).map_err(|e|e.to_string())?);
    Ok(())
}
