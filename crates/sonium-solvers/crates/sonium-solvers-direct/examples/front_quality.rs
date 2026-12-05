//! Run with `cargo run --release -p sonium-solvers-direct --example front_quality`.
//! Each run reuses the symbolic tree across compression settings and four loads.
use num_complex::Complex64;
use sonium_solvers_direct::{BlrConfig, MultifrontalBlrFactorization, MultifrontalSymbolic};
use sonium_solvers_sparse::CsrMatrix;
use std::time::Instant;

fn fixture(width: usize, saddle: bool) -> CsrMatrix<Complex64> {
    let nodes = width.pow(3);
    let n = nodes + usize::from(saddle);
    let mut entries = Vec::new();
    for row in 0..nodes {
        // Discrete Dirichlet stiffness, or shifted damped Helmholtz with mixed row units.
        let scale = if saddle {
            1.0
        } else {
            10.0_f64.powi((row % 9) as i32 - 4)
        };
        let diagonal = if saddle {
            Complex64::new(6.0, 0.0)
        } else {
            Complex64::new(2.8, 0.15)
        };
        entries.push((row, row, diagonal * scale));
        for stride in [1, width, width * width] {
            let index = (row / stride) % width;
            for col in [
                (index > 0).then(|| row - stride),
                (index + 1 < width).then_some(row + stride),
            ]
            .into_iter()
            .flatten()
            {
                entries.push((row, col, Complex64::new(-scale, 0.0)));
            }
        }
    }
    if saddle {
        // One weak displacement constraint gives a small negative Schur complement.
        let weight = Complex64::new(1e-3, 0.0);
        entries.extend([(0, nodes, weight), (nodes, 0, weight)]);
    }
    CsrMatrix::from_triplets(n, n, entries)
}

fn error(matrix: &CsrMatrix<Complex64>, x: &[Complex64], b: &[Complex64]) -> (Vec<Complex64>, f64) {
    let residual: Vec<_> = matrix
        .matvec(x)
        .into_iter()
        .zip(b)
        .map(|(ax, b)| b - ax)
        .collect();
    let mut worst = 0.0_f64;
    for i in 0..b.len() {
        let denominator = (matrix.row_ptrs[i]..matrix.row_ptrs[i + 1])
            .fold(b[i].norm(), |sum, j| {
                sum + matrix.values[j].norm() * x[matrix.col_indices[j]].norm()
            });
        if denominator > 0.0 {
            worst = worst.max(residual[i].norm() / denominator);
        }
    }
    (residual, worst)
}

/// Export exactly the column and row ordering given to the multifrontal solver.
/// The companion SuperLU benchmark uses natural ordering on these matrices.
fn export_ordered(
    matrix: &CsrMatrix<Complex64>,
    order: &[usize],
    path: &std::path::Path,
) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(file, "%%MatrixMarket matrix coordinate complex general")?;
    writeln!(
        file,
        "{} {} {}",
        matrix.num_rows,
        matrix.num_cols,
        matrix.values.len()
    )?;
    let mut inverse = vec![0; order.len()];
    for (new, &old) in order.iter().enumerate() {
        inverse[old] = new;
    }
    for (i, &row) in order.iter().enumerate() {
        for p in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            let v = matrix.values[p];
            writeln!(
                file,
                "{} {} {:.17e} {:.17e}",
                i + 1,
                inverse[matrix.col_indices[p]] + 1,
                v.re,
                v.im
            )?;
        }
    }
    file.flush()
}

fn main() {
    let export_dir = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    if let Some(dir) = &export_dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    println!(
        "fixture,width,equilibrated,epsilon,fronts,rank,payload_bytes,input_nnz,growth,symbolic_us,numeric_us,rhs,solve_us,corrections,initial_error,final_error,attained"
    );
    let mut cases = 0usize;
    let mut misses = 0usize;
    for saddle in [false, true] {
        for width in [4usize, 6] {
            let matrix = fixture(width, saddle);
            for equilibrated in [false, true] {
                let mut factored_matrix = matrix.clone();
                let mut weights = vec![1.0; matrix.num_rows];
                if equilibrated {
                    for (i, weight) in weights.iter_mut().enumerate() {
                        let row =
                            &mut factored_matrix.values[matrix.row_ptrs[i]..matrix.row_ptrs[i + 1]];
                        *weight = row.iter().map(|v| v.norm()).fold(0.0, f64::max).recip();
                        for v in row {
                            *v *= *weight;
                        }
                    }
                }
                let largest = factored_matrix
                    .values
                    .iter()
                    .map(|x| x.norm())
                    .fold(0.0, f64::max);
                let mut config = BlrConfig {
                    block_size: 8,
                    min_block_size: 8,
                    amalgamation_threshold: 0,
                    ..Default::default()
                };
                let start = Instant::now();
                let symbolic = MultifrontalSymbolic::analyze(&matrix, &config).unwrap();
                let symbolic_time = start.elapsed().as_micros();
                let label = if saddle { "saddle" } else { "helmholtz" };
                if let Some(dir) = &export_dir {
                    export_ordered(
                        &factored_matrix,
                        symbolic.permutation(),
                        &dir.join(format!("{label}-{width}-{equilibrated}.mtx")),
                    )
                    .unwrap();
                }
                for epsilon in [0.0, 1e-6, 1e-3] {
                    config.epsilon = epsilon;
                    let start = Instant::now();
                    let factor = MultifrontalBlrFactorization::factorize_with_symbolic(
                        &factored_matrix,
                        &symbolic,
                        &config,
                    )
                    .unwrap();
                    let numeric_time = start.elapsed().as_micros();
                    let solve = |b: &[Complex64]| {
                        let scaled: Vec<_> = b.iter().zip(&weights).map(|(b, w)| b * w).collect();
                        factor.try_solve(&scaled).unwrap()
                    };
                    let growth = factor.max_upper_magnitude() / largest;
                    for rhs in 1..=4 {
                        let mut exact = vec![Complex64::default(); matrix.num_rows];
                        for (j, &row) in symbolic.permutation().iter().enumerate() {
                            exact[row] = Complex64::new(
                                ((j + 1) as f64 * rhs as f64).sin(),
                                (j as f64 / 3.).cos(),
                            );
                        }
                        let b = matrix.matvec(&exact);
                        let start = Instant::now();
                        let mut x = solve(&b);
                        let solve_time = start.elapsed().as_micros();
                        let (mut residual, initial_error) = error(&matrix, &x, &b);
                        let mut final_error = initial_error;
                        let mut corrections = 0;
                        while final_error > 1e-11 && corrections < 8 {
                            let dx = solve(&residual);
                            for (x, d) in x.iter_mut().zip(dx) {
                                *x += d;
                            }
                            (residual, final_error) = error(&matrix, &x, &b);
                            corrections += 1;
                        }
                        let attained = final_error <= 1e-11;
                        println!(
                            "{label},{width},{equilibrated},{epsilon},{},{:.2},{},{},{growth:.4e},{symbolic_time},{numeric_time},{rhs},{solve_time},{corrections},{initial_error:.3e},{final_error:.3e},{attained}",
                            factor.num_fronts(),
                            factor.average_rank(),
                            factor.factor_memory_bytes(),
                            matrix.values.len()
                        );
                        cases += 1;
                        misses += usize::from(!attained);
                        if epsilon == 0.0 {
                            assert!(attained, "uncompressed reference missed tolerance");
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "summary: {misses} of {cases} cases missed componentwise tolerance 1e-11 after 8 corrections"
    );
    // A missed componentwise tolerance is a failed run, not a data row only.
    if misses > 0 {
        std::process::exit(1);
    }
}
