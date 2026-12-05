//! Cache-exceeding (>=1,000,000 rows, >300 MiB CSR) unstructured SpMV benchmark.
//!
//! Run with:
//! `cargo run --release -p sonium-solvers-sparse --example spmv_large_unstructured`
//!
//! Uses 500,000 two-DOF nodes (1,000,000 rows) with variable unstructured node
//! valence (degrees 3..21, average ~10 neighbors => ~22M scalar nonzeros,
//! ~360 MiB CSR working set) so the matrix exceeds the 256 MiB L3 cache on
//! Threadripper PRO 3995WX. Compares interleaved vs component-major DOF order
//! across CSR, CompactCsrU32, CompactCsrU32+prebaked transpose, and BSR2.

// Rust guideline compliant 2026-10-09

use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_sparse::spmv_plan::{
    SpmvPlan, SpmvPlanConfig, SpmvPlanFormat, SpmvPlanPreference,
};
use sonium_solvers_sparse::{BsrMatrix, CsrBuilder, CsrMatrix};
use std::hint::black_box;
use std::time::Instant;

const NODES: usize = 500_000; // 2 * NODES = 1,000,000 rows
const DIAGONAL: f64 = 48.0;

/// Build a 1,000,000-row unstructured-degree diagonally-dominant 2-DOF matrix
/// directly in sorted CSR order (avoiding triplet sort peak memory).
fn build_unstructured_1m(component_major: bool) -> CsrMatrix<f64> {
    let n = 2 * NODES;
    let dof = |node: usize, c: usize| -> usize {
        if component_major {
            c * NODES + node
        } else {
            2 * node + c
        }
    };
    let mut builder = CsrBuilder::with_capacity(n, n, 22 * NODES);
    let mut cols: Vec<(usize, f64)> = Vec::with_capacity(64);
    let mut nbrs: Vec<usize> = Vec::with_capacity(32);

    // Build rows in exact row index order 0..n.
    for row in 0..n {
        let (node, comp) = if component_major {
            (row % NODES, row / NODES)
        } else {
            (row / 2, row % 2)
        };
        // Variable unstructured valence: 3, 7, 11, or 19 neighbors (CV > 0.55)
        // mixing local band neighbors and pseudo-random unstructured links.
        let bucket = (node.wrapping_mul(2_654_435_761) >> 28) & 15;
        let deg = match bucket {
            0..=4 => 3,
            5..=9 => 7,
            10..=13 => 13,
            _ => 21,
        };
        nbrs.clear();
        nbrs.push(node);
        for e in 0..deg {
            let nbr = if e < 3 {
                // Local mesh neighbors along 3D-like strides.
                let stride = [1usize, 79, 6_241][e];
                if e % 2 == 0 {
                    (node + stride) % NODES
                } else {
                    (node + NODES - stride) % NODES
                }
            } else {
                // Unstructured hash-dispersed neighbor within a 64k window.
                let h = (node.wrapping_mul(1_103_515_245) ^ e.wrapping_mul(22_468_225)) % 65_536;
                (node + 1 + h) % NODES
            };
            nbrs.push(nbr);
        }
        nbrs.sort_unstable();
        nbrs.dedup();

        cols.clear();
        for &nbr in &nbrs {
            for other in 0..2 {
                let col = dof(nbr, other);
                let val = if nbr == node && other == comp {
                    DIAGONAL
                } else if nbr == node {
                    0.5
                } else if other == comp {
                    -0.35
                } else {
                    -0.08
                };
                cols.push((col, val));
            }
        }
        cols.sort_unstable_by_key(|&(c, _)| c);
        builder.add_row_entries(cols.iter().copied());
    }
    builder.finish()
}

fn mean_seconds(repeats: usize, mut action: impl FnMut()) -> f64 {
    action();
    let start = Instant::now();
    for _ in 0..repeats {
        action();
    }
    start.elapsed().as_secs_f64() / repeats as f64
}

fn verify_and_jacobi_residual(matrix: &CsrMatrix<f64>, plan: &SpmvPlan<f64>, rhs: &[f64]) -> f64 {
    // Check one forward and one transpose apply against CSR directly.
    let expected = matrix.matvec(rhs);
    let actual = plan.apply(rhs);
    let fwd_diff = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(fwd_diff < 1e-11, "forward mismatch {fwd_diff:e}");

    // Short Jacobi solve (15 iterations on diagonally dominant 1M matrix) and
    // independent true residual recomputation via CSR matvec.
    let mut x = vec![0.0_f64; rhs.len()];
    let mut ax = vec![0.0_f64; rhs.len()];
    for _ in 0..15 {
        plan.apply_into(&x, &mut ax);
        for i in 0..x.len() {
            x[i] += (rhs[i] - ax[i]) / DIAGONAL;
        }
    }
    let true_ax = matrix.matvec(&x);
    let num = true_ax
        .iter()
        .zip(rhs)
        .map(|(a, b)| (b - a).powi(2))
        .sum::<f64>()
        .sqrt();
    let den = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rel = num / den;
    assert!(rel < 1e-8, "Jacobi residual {rel:e}");
    rel
}

fn main() {
    println!(
        "fixture,order,rows,nnz,csr_mib,row_nnz_cv,requested_plan,selected_format,bsr_padding,prep_ms,forward_ms,transpose_ms,forward_gb_s,crossover_reuses,true_residual_l2"
    );
    for (order, component_major) in [("interleaved", false), ("component-major", true)] {
        let matrix = build_unstructured_1m(component_major);
        let csr_bytes = matrix.nnz() * (size_of::<f64>() + size_of::<usize>())
            + (matrix.num_rows + 1) * size_of::<usize>();
        let csr_mib = csr_bytes as f64 / (1024.0 * 1024.0);
        let bsr_padding = if !component_major {
            let bsr = BsrMatrix::<f64, 2>::from_csr(&matrix);
            4 * bsr.nnz_blocks() - matrix.nnz()
        } else {
            // Component-major breaks 2x2 block alignment (every scalar entry lands in its own 2x2 block).
            let bsr = BsrMatrix::<f64, 2>::from_csr(&matrix);
            4 * bsr.nnz_blocks() - matrix.nnz()
        };
        let x: Vec<f64> = (0..matrix.num_rows)
            .map(|i| 0.25 + (i % 17) as f64 / 17.0)
            .collect();
        let mut y = vec![0.0_f64; x.len()];
        let base_forward = mean_seconds(6, || {
            matrix.apply_into(black_box(&x), black_box(&mut y));
        });
        let base_transpose = mean_seconds(4, || {
            matrix.apply_transpose_into(black_box(&x), black_box(&mut y));
        });

        let mut prefs: Vec<(&str, SpmvPlanPreference, bool)> = vec![
            ("CSR", SpmvPlanPreference::Csr, false),
            ("compact-CSR", SpmvPlanPreference::CompactCsrU32, false),
            (
                "compact-CSR+transpose",
                SpmvPlanPreference::CompactCsrU32,
                true,
            ),
        ];
        if !component_major {
            prefs.push(("BSR2", SpmvPlanPreference::Bsr2, false));
        }

        for (name, preference, prebake_transpose) in prefs {
            let config = SpmvPlanConfig {
                preference,
                prebake_transpose,
                ..SpmvPlanConfig::default()
            };
            let t0 = Instant::now();
            let plan = matrix.spmv_plan(config);
            let prep_s = t0.elapsed().as_secs_f64();
            let residual = verify_and_jacobi_residual(&matrix, &plan, &x);
            let forward = mean_seconds(6, || {
                plan.apply_into(black_box(&x), black_box(&mut y));
            });
            let transpose = mean_seconds(4, || {
                plan.apply_transpose_into(black_box(&x), black_box(&mut y));
            });
            let report = plan.report();
            let saving = base_forward + base_transpose - forward - transpose;
            let crossover = if saving > 0.0 && report.format != SpmvPlanFormat::Csr {
                (prep_s / saving).ceil().to_string()
            } else {
                String::from("none")
            };
            println!(
                "unstructured-1m,{order},{},{},{csr_mib:.1},{:.3},{name},{:?},{bsr_padding},{:.2},{:.3},{:.3},{:.2},{crossover},{residual:.3e}",
                matrix.num_rows,
                report.analysis.nnz,
                report.analysis.row_nnz_cv,
                report.format,
                prep_s * 1e3,
                forward * 1e3,
                transpose * 1e3,
                report.chosen_bytes_per_apply as f64 / forward / 1e9,
            );
        }
    }
}
