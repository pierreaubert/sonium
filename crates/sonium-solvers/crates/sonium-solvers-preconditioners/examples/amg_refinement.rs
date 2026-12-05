//! Compare AMG hierarchies on rotated high-contrast diffusion and plane elasticity.
//! Export the assembled CSR operators for the independent pairwise reference.
// Rust guideline compliant 2026-10-09
use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_iterative::{GmresConfig, gmres_preconditioned};
use sonium_solvers_preconditioners::{AmgConfig, AmgPreconditioner, profile_amg_coarse};
use sonium_solvers_sparse::CsrMatrix;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

fn assemble(side: usize, elastic: bool) -> CsrMatrix<f64> {
    let fields = if elastic { 2 } else { 1 };
    let n = fields * side * side;
    let h = 1.0 / (side - 1) as f64;
    let mut entries = Vec::new();
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let a = y * side + x;
            let material = if x < side / 2 { 1.0 } else { 100.0 };
            for nodes in [[a, a + 1, a + side + 1], [a, a + side + 1, a + side]] {
                let gradients = [0, 1, 2].map(|i| {
                    let j = nodes[(i + 1) % 3];
                    let k = nodes[(i + 2) % 3];
                    [
                        (j / side) as f64 - (k / side) as f64,
                        (k % side) as f64 - (j % side) as f64,
                    ]
                });
                // Scaled element gradients cancel the element area h²/2.
                for (i, &ni) in nodes.iter().enumerate() {
                    for (j, &nj) in nodes.iter().enumerate() {
                        for row in 0..fields {
                            for col in 0..fields {
                                let g = gradients[i];
                                let f = gradients[j];
                                let stiff = if elastic {
                                    // Lamé lambda=mu=material, weak form of isotropic elasticity.
                                    let isotropic = if row == col {
                                        g[0] * f[0] + g[1] * f[1]
                                    } else {
                                        0.0
                                    };
                                    isotropic + g[row] * f[col] + g[col] * f[row]
                                } else {
                                    // Principal diffusivities 10 and 1, rotated by 45 degrees.
                                    5.5 * (g[0] * f[0] + g[1] * f[1])
                                        + 4.5 * (g[0] * f[1] + g[1] * f[0])
                                };
                                entries.push((
                                    fields * ni + row,
                                    fields * nj + col,
                                    0.5 * material * stiff,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let stiffness = CsrMatrix::from_triplets(n, n, entries);
    // Neumann elasticity has two rigid translations and an in-plane rotation.
    if elastic {
        for mode in 0..3 {
            let rigid: Vec<_> = (0..n)
                .map(|i| match (mode, i % 2) {
                    (0, 0) | (1, 1) => 1.0,
                    (2, 0) => -((i / 2 / side) as f64) * h,
                    (2, 1) => (i / 2 % side) as f64 * h,
                    _ => 0.0,
                })
                .collect();
            assert!(stiffness.apply(&rigid).into_iter().all(|v| v.abs() < 1e-10));
        }
    }
    // Positive elastic foundation/reaction keeps the free modes near null.
    let mut matrix = stiffness;
    for i in 0..n {
        let p = (matrix.row_ptrs[i]..matrix.row_ptrs[i + 1])
            .find(|&p| matrix.col_indices[p] == i)
            .unwrap();
        matrix.values[p] += h * h;
    }
    matrix
}
fn export(path: &Path, a: &CsrMatrix<f64>) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    writeln!(file, "%%MatrixMarket matrix coordinate real general")?;
    writeln!(file, "{} {} {}", a.num_rows, a.num_cols, a.nnz())?;
    for i in 0..a.num_rows {
        for (j, v) in a.row_entries(i) {
            writeln!(file, "{} {} {v:.17e}", i + 1, j + 1)?;
        }
    }
    file.flush()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("expected matrix export directory")?;
    std::fs::create_dir_all(&dir)?;
    let mut cases = 0usize;
    let mut misses = 0usize;
    println!(
        "fixture,side,strength,grid_complexity,operator_complexity,operator_bytes,setup_s,rhs,iterations,residual,convergence_factor,solve_s,coarse_s,status"
    );
    for side in [12, 24, 36] {
        let h = 1.0 / (side - 1) as f64;
        let coords: Vec<f64> = (0..side * side)
            .flat_map(|node| [(node % side) as f64 * h, (node / side) as f64 * h])
            .collect();
        for (fixture, elastic, use_coords) in [
            ("diffusion", false, false),
            ("elasticity", true, false),
            ("elasticity+rigid", true, true),
        ] {
            let matrix = assemble(side, elastic);
            if !use_coords {
                export(
                    &Path::new(&dir).join(format!("{fixture}-{side}.mtx")),
                    &matrix,
                )?;
            }
            for strength in [0.08, 0.25, 0.5] {
                let mut config = if elastic {
                    AmgConfig::for_elasticity(2)
                } else {
                    AmgConfig::for_aggregation()
                };
                config.strong_threshold = strength;
                let start = Instant::now();
                let amg = if use_coords {
                    AmgPreconditioner::try_from_csr_with_coordinates(&matrix, config, &coords)?
                } else {
                    AmgPreconditioner::try_from_csr(&matrix, config)?
                };
                let setup = start.elapsed().as_secs_f64();
                let bytes: usize = amg
                    .level_dims()
                    .iter()
                    .map(|(n, nnz)| {
                        (n + 1) * size_of::<usize>() + nnz * (size_of::<usize>() + size_of::<f64>())
                    })
                    .sum();
                for load in 0..4 {
                    let x: Vec<_> = (0..matrix.num_rows)
                        .map(|i| ((i + 1) as f64 * (load + 1) as f64 * 0.17).sin() + 0.2)
                        .collect();
                    let rhs = matrix.apply(&x);
                    let norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let start = Instant::now();
                    let (sol, coarse) = profile_amg_coarse(|| {
                        gmres_preconditioned(
                            &matrix,
                            &amg,
                            &rhs,
                            &GmresConfig {
                                restart: 30,
                                max_iterations: 50,
                                tolerance: 1e-8,
                                ..Default::default()
                            },
                        )
                    });
                    let elapsed = start.elapsed().as_secs_f64();
                    let residual = matrix
                        .apply(&sol.x)
                        .iter()
                        .zip(&rhs)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        / norm;
                    let missed = !sol.converged || residual > 1e-8;
                    cases += 1;
                    misses += usize::from(missed);
                    println!(
                        "{fixture},{side},{strength},{},{},{bytes},{setup},{load},{},{residual:e},{},{elapsed},{},{}",
                        amg.grid_complexity(),
                        amg.operator_complexity(),
                        sol.iterations,
                        residual.powf(1.0 / sol.iterations as f64),
                        coarse.elapsed.as_secs_f64(),
                        if missed { "missed" } else { "converged" }
                    );
                    if missed {
                        eprintln!(
                            "missed tolerance on {fixture}-{side}, strength={strength}, rhs={load}"
                        );
                    }
                }
            }
        }
    }
    eprintln!("summary: {misses} of {cases} cases missed tolerance 1e-8");
    // A tolerance miss is a failed run: keep it visible to exit-code gates.
    if misses > 0 {
        std::process::exit(1);
    }
    Ok(())
}
