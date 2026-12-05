//! Clustered modes of three pinned rods with slightly different foundations.
//! The companion SciPy driver uses the same shifted stiffness and rod solves.
//! The requested mode count stays at the three clustered fundamentals while
//! the block width grows through `block_padding`, so `width` measures the
//! cost of padding the block, not of requesting more modes.
// Rust guideline compliant 2026-10-09
use sonium_solvers_core::traits::{LinearOperator, Preconditioner};
use sonium_solvers_eigen::{LobpcgConfig, lobpcg_preconditioned};
use sonium_solvers_sparse::CsrMatrix;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct RodInverse {
    diagonal: Vec<f64>,
    calls: AtomicUsize,
}
impl Preconditioner<f64> for RodInverse {
    fn apply_into(&self, rhs: &[f64], out: &mut [f64]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        out.copy_from_slice(rhs);
        for rod in out.chunks_exact_mut(self.diagonal.len()) {
            for i in 1..rod.len() {
                rod[i] += rod[i - 1] / self.diagonal[i - 1];
            }
            for i in (0..rod.len()).rev() {
                if i + 1 < rod.len() {
                    rod[i] += rod[i + 1];
                }
                rod[i] /= self.diagonal[i];
            }
        }
    }
}
fn main() {
    let n = 512;
    let first = 4.0 * (std::f64::consts::PI / (2 * (n + 1)) as f64).sin().powi(2);
    println!("gap_in_fundamentals,width,mode,lambda,residual,preconditioner_columns,seconds");
    for gap in [0.0, 0.001, 0.1] {
        let mut entries = Vec::new();
        for i in 0..3 * n {
            entries.push((i, i, 2.0 + (i / n) as f64 * gap * first));
            if i % n != 0 {
                entries.push((i, i - 1, -1.0));
                entries.push((i - 1, i, -1.0));
            }
        }
        let a = CsrMatrix::from_triplets(3 * n, 3 * n, entries);
        for width in [3, 6, 9] {
            // Pivots for Thomas elimination of the unshifted Dirichlet rod.
            let pre = RodInverse {
                diagonal: (1..=n).map(|i| 1.0 + 1.0 / i as f64).collect(),
                calls: AtomicUsize::new(0),
            };
            let start = Instant::now();
            let result = lobpcg_preconditioned(
                &a,
                &pre,
                &LobpcgConfig {
                    num_eigenvalues: 3,
                    block_padding: width - 3,
                    max_iterations: 250,
                    tolerance: 1e-8,
                },
            )
            .unwrap();
            let seconds = start.elapsed().as_secs_f64();
            for (j, &lambda) in result.eigenvalues.iter().enumerate() {
                let v = result.eigenvectors.column_to_vec(j);
                let residual = a
                    .apply(&v)
                    .iter()
                    .zip(&v)
                    .map(|(ax, x)| (ax - lambda * x).powi(2))
                    .sum::<f64>()
                    .sqrt();
                // Only the three clustered fundamentals are requested.
                let exact = first + j as f64 * first * gap;
                println!(
                    "{gap},{width},{j},{lambda:e},{residual:e},{},{seconds}",
                    pre.calls.load(Ordering::Relaxed)
                );
                assert!(
                    (lambda - exact).abs() < 1e-9 && residual < 1e-8,
                    "gap={gap} width={width} mode={j}"
                );
            }
            assert_eq!(result.eigenvalues.len(), 3);
        }
    }
}
