//! Phase 3 stateful proptests for direct factorizations
//! (20261217-testing.md §3, Phase 3).
//!
//! One LU factorization is driven through a generated sequence of
//! right-hand sides: every solve must satisfy the residual oracle,
//! `solve_many` must agree with the individual solves, transpose
//! solves must satisfy the transposed residual, and a wrong-length
//! right-hand side must fail without poisoning the factorization.

use proptest::prelude::*;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_direct::lu_factorize;

fn dominant_matrix(n: usize, seed: &[f64]) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(n, n, |row, column| {
        let value = seed[(row * n + column) % seed.len()];
        if row == column {
            value + n as f64
        } else {
            value
        }
    })
}

fn residual(matrix: &DenseMatrix<f64>, x: &[f64], rhs: &[f64], transpose: bool) -> f64 {
    let n = matrix.nrows();
    (0..n)
        .map(|row| {
            let ax: f64 = (0..n)
                .map(|column| {
                    let a = if transpose {
                        matrix[[column, row]]
                    } else {
                        matrix[[row, column]]
                    };
                    a * x[column]
                })
                .sum();
            (ax - rhs[row]).abs()
        })
        .fold(0.0_f64, f64::max)
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(128))]

    #[test]
    fn factorization_serves_a_sequence_of_solves(
        n in 2_usize..=8_usize,
        seed in prop::collection::vec(-1.0_f64..1.0, 64),
        rhs_set in prop::collection::vec(
            prop::collection::vec(-5.0_f64..5.0, 8),
            1..=5usize,
        ),
    ) {
        let matrix = dominant_matrix(n, &seed);
        let factor = lu_factorize(&matrix).expect("dominant matrix factorizes");

        // Wrong-length RHS fails cleanly and the factor stays usable.
        let bad = vec![0.0; n + 1];
        prop_assert!(factor.solve(&bad).is_err());

        for rhs_full in &rhs_set {
            let rhs = &rhs_full[..n];
            let solution = factor.solve(rhs).expect("solve after reuse");
            prop_assert!(residual(&matrix, &solution, rhs, false) <= 1e-9);
            let transposed = factor
                .solve_transpose(rhs)
                .expect("transpose solve after reuse");
            prop_assert!(residual(&matrix, &transposed, rhs, true) <= 1e-9);
        }

        // Batched solve (`n x nrhs` row-major: all RHS for a row are
        // contiguous) agrees with the per-RHS solves.
        let nrhs = rhs_set.len();
        let mut interleaved = vec![0.0; n * nrhs];
        for (rhs_index, rhs_full) in rhs_set.iter().enumerate() {
            for row in 0..n {
                interleaved[row * nrhs + rhs_index] = rhs_full[row];
            }
        }
        let batched = factor.solve_many(&interleaved, nrhs).expect("batched solve");
        for (rhs_index, rhs_full) in rhs_set.iter().enumerate() {
            let rhs = &rhs_full[..n];
            let single = factor.solve(rhs).expect("single solve");
            for row in 0..n {
                prop_assert!(
                    (batched[row * nrhs + rhs_index] - single[row]).abs() <= 1e-12
                );
            }
        }
    }
}
