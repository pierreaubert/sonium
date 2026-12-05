//! Compare SpMV inspection costs at fixed dimensions and nonzero count.
//!
//! Run with `cargo bench -p sonium-solvers-sparse --bench spmv_plan_reuse`.
//! The crossover assumes one forward and one transpose action per reuse.
//! Bandwidth estimates count the matrix bytes reported by the planner.

// Rust guideline compliant 2026-10-09

use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_sparse::spmv_plan::{SpmvPlan, SpmvPlanConfig, SpmvPlanPreference};
use sonium_solvers_sparse::{BsrMatrix, CsrMatrix};
use std::hint::black_box;
use std::time::Instant;

const NODES: usize = 8192;
const DIAGONAL: f64 = 8.0;

fn matrix(irregular: bool, component_major: bool) -> CsrMatrix<f64> {
    const ROW_WIDTH: usize = 128;
    let dof = |node, component| {
        if component_major {
            component * NODES + node
        } else {
            2 * node + component
        }
    };
    let mut entries = Vec::with_capacity(18 * NODES);
    for node in 0..NODES {
        let degree = if irregular {
            if node % 2 == 0 { 2 } else { 6 }
        } else {
            4
        };
        for component in 0..2 {
            let row = dof(node, component);
            entries.push((row, row, DIAGONAL));
            for edge in 0..degree {
                let neighbor = if irregular {
                    (node + 1 + (node * 257 + edge * 127) % (NODES - 1)) % NODES
                } else {
                    let i = node % ROW_WIDTH;
                    match edge {
                        0 => node - i + (i + 1) % ROW_WIDTH,
                        1 => node - i + (i + ROW_WIDTH - 1) % ROW_WIDTH,
                        2 => (node + ROW_WIDTH) % NODES,
                        _ => (node + NODES - ROW_WIDTH) % NODES,
                    }
                };
                for other in 0..2 {
                    let weight = if edge < 2 { -0.30 } else { -0.06 };
                    let coupling = if component == other { 1.0 } else { 0.25 };
                    entries.push((row, dof(neighbor, other), weight * coupling));
                }
            }
        }
    }
    let matrix = CsrMatrix::from_triplets(2 * NODES, 2 * NODES, entries);
    assert_eq!(matrix.values.len(), 18 * NODES);
    matrix
}

// Two coupled reaction-diffusion fields on P1 triangles. Flipping cell
// diagonals changes vertex valence without changing the number of mesh edges.
fn triangle_diffusion(irregular: bool, component_major: bool) -> CsrMatrix<f64> {
    const WIDTH: usize = 128;
    let dof = |node, component| {
        if component_major {
            component * NODES + node
        } else {
            2 * node + component
        }
    };
    let mut entries = Vec::new();
    for row in 0..NODES / WIDTH - 1 {
        for col in 0..WIDTH - 1 {
            let a = row * WIDTH + col;
            let [b, c, d] = [a + 1, a + WIDTH, a + WIDTH + 1];
            let triangles = if irregular && (a * 7919 ^ (a >> 3)).count_ones() % 2 == 1 {
                [[a, b, c], [b, d, c]]
            } else {
                [[a, b, d], [a, d, c]]
            };
            for nodes in triangles {
                // Unit grid spacing, counterclockwise triangles of area 1/2.
                let grads = [0, 1, 2].map(|i| {
                    let (j, k) = (nodes[(i + 1) % 3], nodes[(i + 2) % 3]);
                    [
                        (j / WIDTH) as f64 - (k / WIDTH) as f64,
                        (k % WIDTH) as f64 - (j % WIDTH) as f64,
                    ]
                });
                for (i, &ni) in nodes.iter().enumerate() {
                    for (j, &nj) in nodes.iter().enumerate() {
                        let [x, y] = grads[i];
                        let [u, v] = grads[j];
                        let stiff = 0.5 * (x * (2.0 * u + 0.3 * v) + y * (0.3 * u + v));
                        for field in 0..2 {
                            for other in 0..2 {
                                let mass = if i == j && field == other { 4.0 } else { 0.0 };
                                let coupling = if field == other { 1.0 } else { 0.2 };
                                entries.push((
                                    dof(ni, field),
                                    dof(nj, other),
                                    coupling * stiff + mass,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    CsrMatrix::from_triplets(2 * NODES, 2 * NODES, entries)
}

fn mean_seconds(repeats: usize, mut action: impl FnMut()) -> f64 {
    action();
    let start = Instant::now();
    for _ in 0..repeats {
        action();
    }
    start.elapsed().as_secs_f64() / repeats as f64
}

fn scalar_forward(matrix: &CsrMatrix<f64>, rhs: &[f64]) -> Vec<f64> {
    matrix
        .row_ptrs
        .windows(2)
        .map(|bounds| {
            (bounds[0]..bounds[1])
                .map(|p| matrix.values[p] * rhs[matrix.col_indices[p]])
                .sum()
        })
        .collect()
}

fn verify(matrix: &CsrMatrix<f64>, plan: &SpmvPlan<f64>, rhs: &[f64]) -> f64 {
    let forward = scalar_forward(matrix, rhs);
    let actual = plan.apply(rhs);
    for (&actual, expected) in actual.iter().zip(forward) {
        assert!((actual - expected).abs() < 1.0e-12);
    }
    let mut transposed = vec![0.0; rhs.len()];
    for (row, bounds) in matrix.row_ptrs.windows(2).enumerate() {
        for p in bounds[0]..bounds[1] {
            transposed[matrix.col_indices[p]] += matrix.values[p] * rhs[row];
        }
    }
    let actual = plan.apply_transpose(rhs);
    for (&actual, expected) in actual.iter().zip(transposed) {
        assert!((actual - expected).abs() < 1.0e-12);
    }
    // Weighted graph stiffness with a dominant diagonal admits a short
    // Jacobi solve. Recompute the true residual using the scalar oracle.
    let mut x = vec![0.0; rhs.len()];
    let mut ax = vec![0.0; rhs.len()];
    let diagonal: Vec<_> = matrix
        .row_ptrs
        .windows(2)
        .enumerate()
        .map(|(i, r)| {
            let p = (r[0]..r[1]).find(|&p| matrix.col_indices[p] == i).unwrap();
            matrix.values[p]
        })
        .collect();
    for _ in 0..60 {
        plan.apply_into(&x, &mut ax);
        for i in 0..x.len() {
            x[i] += (rhs[i] - ax[i]) / diagonal[i];
        }
    }
    let residual = scalar_forward(matrix, &x)
        .iter()
        .zip(rhs)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    assert!(residual < 1.0e-12);
    residual
}

fn main() {
    println!(
        "fixture,order,requested_plan,selected_format,nnz,row_nnz_cv,bsr_padding,prep_us,forward_us,transpose_us,transpose_bytes,forward_gb_s,crossover_reuses,true_residual_inf"
    );
    for (fixture, build, irregular) in [
        (
            "anisotropic",
            matrix as fn(bool, bool) -> CsrMatrix<f64>,
            false,
        ),
        ("irregular-surrogate", matrix, true),
        ("P1-structured", triangle_diffusion, false),
        ("P1-irregular", triangle_diffusion, true),
    ] {
        for (order, component_major) in [("interleaved", false), ("component-major", true)] {
            let matrix = build(irregular, component_major);
            let bsr_padding =
                4 * BsrMatrix::<f64, 2>::from_csr(&matrix).nnz_blocks() - matrix.values.len();
            let x: Vec<_> = (0..matrix.num_rows)
                .map(|i| 0.25 + (i % 17) as f64 / 17.0)
                .collect();
            let mut y = vec![0.0; x.len()];
            let base_forward = mean_seconds(50, || {
                matrix.apply_into(black_box(&x), black_box(&mut y));
            });
            let base_transpose = mean_seconds(50, || {
                matrix.apply_transpose_into(black_box(&x), black_box(&mut y));
            });
            for (name, preference, prebake_transpose) in [
                ("CSR", SpmvPlanPreference::Csr, false),
                ("compact-CSR", SpmvPlanPreference::CompactCsrU32, false),
                (
                    "compact-CSR+transpose",
                    SpmvPlanPreference::CompactCsrU32,
                    true,
                ),
                ("BSR2", SpmvPlanPreference::Bsr2, false),
            ] {
                let config = SpmvPlanConfig {
                    preference,
                    prebake_transpose,
                    ..SpmvPlanConfig::default()
                };
                let prepare = mean_seconds(4, || {
                    black_box(matrix.spmv_plan(config.clone()));
                });
                let plan = matrix.spmv_plan(config);
                let residual = verify(&matrix, &plan, &x);
                let forward = mean_seconds(50, || {
                    plan.apply_into(black_box(&x), black_box(&mut y));
                });
                let transpose = mean_seconds(50, || {
                    plan.apply_transpose_into(black_box(&x), black_box(&mut y));
                });
                let report = plan.report();
                let transpose_bytes = if report.transpose_prebaked {
                    report.analysis.nnz * (size_of::<f64>() + size_of::<u32>())
                        + (matrix.num_cols + 1) * size_of::<u32>()
                } else {
                    0
                };
                let saving = base_forward + base_transpose - forward - transpose;
                let crossover = if saving > 0.0
                    && report.format != sonium_solvers_sparse::spmv_plan::SpmvPlanFormat::Csr
                {
                    (prepare / saving).ceil().to_string()
                } else {
                    String::from("none")
                };
                println!(
                    "{fixture},{order},{name},{:?},{},{:.3},{bsr_padding},{:.3},{:.3},{:.3},{transpose_bytes},{:.3},{crossover},{residual:.2e}",
                    report.format,
                    report.analysis.nnz,
                    report.analysis.row_nnz_cv,
                    prepare * 1.0e6,
                    forward * 1.0e6,
                    transpose * 1.0e6,
                    report.chosen_bytes_per_apply as f64 / forward / 1.0e9,
                );
            }
        }
    }
}
