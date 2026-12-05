//! Per-process 3D direct-solver ordering (ND vs COLAMD vs Natural) and
//! symbolic/numeric/reused-symbolic/solve study.
//!
//! Run one arm per process (under `/usr/bin/time -v` for independent peak RSS):
//! `cargo run --release -p sonium-solvers-direct --example ordering_rss_study -- <cholesky|lu|blr> <nd|colamd|natural> <width>`

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_solvers_direct::{
    BlrConfig, CholeskyOrdering, MultifrontalBlrFactorization, MultifrontalSymbolic,
    SparseCholeskyFactorization, SparseCholeskySymbolic, SparseLuFactorization,
};
use sonium_solvers_sparse::CsrMatrix;
use std::time::Instant;

fn laplacian_3d_real(width: usize) -> CsrMatrix<f64> {
    let n = width.pow(3);
    let mut triplets = Vec::with_capacity(7 * n);
    for row in 0..n {
        triplets.push((row, row, 6.0));
        for stride in [1, width, width * width] {
            let idx = (row / stride) % width;
            if idx > 0 {
                triplets.push((row, row - stride, -1.0));
            }
            if idx + 1 < width {
                triplets.push((row, row + stride, -1.0));
            }
        }
    }
    CsrMatrix::from_triplets(n, n, triplets)
}

fn helmholtz_3d_complex(width: usize) -> CsrMatrix<Complex64> {
    let n = width.pow(3);
    let mut triplets = Vec::with_capacity(7 * n);
    for row in 0..n {
        let scale = 10.0_f64.powi((row % 9) as i32 - 4);
        triplets.push((row, row, Complex64::new(2.8, 0.15) * scale));
        for stride in [1, width, width * width] {
            let idx = (row / stride) % width;
            if idx > 0 {
                triplets.push((row, row - stride, Complex64::new(-scale, 0.0)));
            }
            if idx + 1 < width {
                triplets.push((row, row + stride, Complex64::new(-scale, 0.0)));
            }
        }
    }
    CsrMatrix::from_triplets(n, n, triplets)
}

fn rel_err_f64(a: &CsrMatrix<f64>, x: &[f64], b: &[f64]) -> f64 {
    let ax = a.matvec(x);
    let num = ax
        .iter()
        .zip(b)
        .map(|(u, v)| (v - u).powi(2))
        .sum::<f64>()
        .sqrt();
    let den = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    num / den
}

fn rel_err_c64(a: &CsrMatrix<Complex64>, x: &[Complex64], b: &[Complex64]) -> f64 {
    let ax = a.matvec(x);
    let num = ax
        .iter()
        .zip(b)
        .map(|(u, v)| (v - u).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let den = b.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    num / den
}

fn peak_rss_kib() -> i64 {
    // Read VmHWM from /proc/self/status on Linux for exact process high-water mark.
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(val) = rest.split_whitespace().next()
                && let Ok(kib) = val.parse::<i64>()
            {
                return kib;
            }
        }
    }
    -1
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        eprintln!("usage: ordering_rss_study <cholesky|lu|blr> <nd|colamd|natural> <width>");
        std::process::exit(2);
    }
    let mode = args[0].as_str();
    let order_str = args[1].as_str();
    let width: usize = args[2].parse().expect("width");

    match mode {
        "cholesky" => {
            let ord = match order_str {
                "nd" => CholeskyOrdering::NestedDissection,
                "colamd" => CholeskyOrdering::Colamd,
                "natural" => CholeskyOrdering::Natural,
                other => panic!("unsupported ordering {other}"),
            };
            let a = laplacian_3d_real(width);
            let x_true: Vec<f64> = (0..a.num_rows)
                .map(|i| ((i + 1) as f64 * 0.13).sin())
                .collect();
            let b = a.matvec(&x_true);

            let t0 = Instant::now();
            let sym = SparseCholeskySymbolic::analyze(&a, ord).expect("symbolic");
            let sym_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac1 =
                SparseCholeskyFactorization::factorize_supernodal_with_symbolic(&a, &sym, false)
                    .expect("numeric 1");
            let num1_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac2 =
                SparseCholeskyFactorization::factorize_supernodal_with_symbolic(&a, &sym, false)
                    .expect("numeric 2");
            let num2_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let x = fac2.solve(&b).expect("cholesky solve");
            let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

            let err = rel_err_f64(&a, &x, &b);
            assert!(err < 1e-11, "cholesky error {err:e}");
            let fill = fac1.factor_nonzeros();
            let rss = peak_rss_kib();
            println!(
                "cholesky,{order_str},{width},{},{},{fill},{sym_ms:.3},{num1_ms:.3},{num2_ms:.3},{solve_ms:.3},{err:.3e},{rss}",
                a.num_rows,
                a.nnz()
            );
        }
        "lu" => {
            let a = laplacian_3d_real(width);
            let x_true: Vec<f64> = (0..a.num_rows)
                .map(|i| ((i + 1) as f64 * 0.13).sin())
                .collect();
            let b = a.matvec(&x_true);

            let t0 = Instant::now();
            let sym = match order_str {
                "colamd" => {
                    SparseLuFactorization::analyze_supernodal(&a).expect("lu colamd symbolic")
                }
                "nd" => {
                    let chol_sym =
                        SparseCholeskySymbolic::analyze(&a, CholeskyOrdering::NestedDissection)
                            .expect("nd perm");
                    SparseLuFactorization::analyze_supernodal_with_column_perm(
                        &a,
                        chol_sym.permutation().to_vec(),
                    )
                    .expect("lu nd symbolic")
                }
                "natural" => SparseLuFactorization::analyze_supernodal_with_column_perm(
                    &a,
                    (0..a.num_rows).collect(),
                )
                .expect("lu natural symbolic"),
                other => panic!("unsupported ordering {other}"),
            };
            let sym_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac1 = SparseLuFactorization::factorize_supernodal_with_symbolic(&a, &sym, 0.1)
                .expect("lu num 1");
            let num1_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac2 = SparseLuFactorization::factorize_supernodal_with_symbolic(&a, &sym, 0.1)
                .expect("lu num 2");
            let num2_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let x = fac2.solve(&b).expect("lu solve");
            let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

            let err = rel_err_f64(&a, &x, &b);
            assert!(err < 1e-11, "lu error {err:e}");
            let fill = fac1.factor_nonzeros();
            let rss = peak_rss_kib();
            println!(
                "lu,{order_str},{width},{},{},{fill},{sym_ms:.3},{num1_ms:.3},{num2_ms:.3},{solve_ms:.3},{err:.3e},{rss}",
                a.num_rows,
                a.nnz()
            );
        }
        "blr" => {
            assert_eq!(order_str, "nd", "MultifrontalBlr uses nested dissection");
            let a = helmholtz_3d_complex(width);
            let x_true: Vec<Complex64> = (0..a.num_rows)
                .map(|i| Complex64::new(((i + 1) as f64 * 0.13).sin(), (i as f64 / 3.0).cos()))
                .collect();
            let b = a.matvec(&x_true);
            let cfg = BlrConfig {
                epsilon: 0.0,
                block_size: 8,
                min_block_size: 8,
                amalgamation_threshold: 0,
                ..Default::default()
            };
            let t0 = Instant::now();
            let sym = MultifrontalSymbolic::analyze(&a, &cfg).expect("blr sym");
            let sym_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac1 = MultifrontalBlrFactorization::factorize_with_symbolic(&a, &sym, &cfg)
                .expect("blr num 1");
            let num1_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let fac2 = MultifrontalBlrFactorization::factorize_with_symbolic(&a, &sym, &cfg)
                .expect("blr num 2");
            let num2_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let x = fac2.try_solve(&b).expect("blr solve");
            let solve_ms = t0.elapsed().as_secs_f64() * 1e3;

            let err = rel_err_c64(&a, &x, &b);
            assert!(err < 1e-11, "blr error {err:e}");
            let rss = peak_rss_kib();
            println!(
                "blr,nd,{width},{},{},{},{sym_ms:.3},{num1_ms:.3},{num2_ms:.3},{solve_ms:.3},{err:.3e},{rss}",
                a.num_rows,
                a.nnz(),
                fac1.factor_memory_bytes()
            );
        }
        other => panic!("unsupported mode {other}"),
    }
}
