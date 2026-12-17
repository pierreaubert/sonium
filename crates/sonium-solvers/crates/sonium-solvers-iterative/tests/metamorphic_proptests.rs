//! Metamorphic property tests for `sonium-solvers-iterative`.
//!
//! Known-solution, independent-residual, and congruence-scaling oracles for
//! CG, plus a port of the reviewed FGMRES family generator so CI exercises
//! the non-symmetric and singular families without cargo-fuzz.

// Rust guideline compliant 2026-12-15

use proptest::prelude::*;
use sonium_solvers_core::traits::{LinearOperator, SolverError, SolverStatus};
use sonium_solvers_iterative::{CgConfig, FgmresConfig, try_cg, try_fgmres};

/// Dense row-major operator with the four-method LinearOperator surface
/// (mirrors the ZeroOperator stub in tests/breakdown_matrix.rs).
struct DenseOperator {
    rows: Vec<Vec<f64>>,
}

impl LinearOperator<f64> for DenseOperator {
    fn num_rows(&self) -> usize {
        self.rows.len()
    }
    fn num_cols(&self) -> usize {
        self.rows.first().map_or(0, Vec::len)
    }
    fn apply_into(&self, input: &[f64], output: &mut [f64]) {
        for (row, out) in self.rows.iter().zip(output) {
            *out = row.iter().zip(input).map(|(a, x)| a * x).sum();
        }
    }
    fn apply_transpose_into(&self, input: &[f64], output: &mut [f64]) {
        for (j, out) in output.iter_mut().enumerate() {
            *out = (0..self.rows.len())
                .map(|i| self.rows[i][j] * input[i])
                .sum();
        }
    }
}

/// Independent dense traversal oracle: M · x.
fn dense_apply(rows: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|row| row.iter().zip(x).map(|(a, xi)| a * xi).sum())
        .collect()
}

/// Relative residual ‖b − A·x‖ / ‖b‖ computed independently of the solver.
fn relative_residual(rows: &[Vec<f64>], x: &[f64], b: &[f64]) -> f64 {
    let ax = dense_apply(rows, x);
    let num: f64 = ax
        .iter()
        .zip(b)
        .map(|(ax, b)| (ax - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    num / den
}

fn cg_config(n: usize) -> CgConfig<f64> {
    CgConfig {
        max_iterations: 4 * n + 100,
        tolerance: 1e-10,
        print_interval: 0,
    }
}

/// Build a random SPD operator A = L·Lᵀ + (n+1)·I (eigenvalues ≥ n+1 > 0)
/// from a byte stream, plus a known solution x with entries in (−½, ½).
fn spd_case(bytes: &[u8]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 255.0;
    let n = 1 + usize::from(bytes.first().copied().unwrap_or(0)) % 8;
    let mut lower = vec![vec![0.0_f64; n]; n];
    for (i, row) in lower.iter_mut().enumerate() {
        row[i] = 1.0;
        for (j, entry) in row.iter_mut().enumerate().take(i) {
            *entry = byte(8 + (i * 8 + j) % bytes.len().max(1)) - 0.5;
        }
    }
    let mut a = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut dot = f64::from(i == j) * (n as f64 + 1.0);
            for k in 0..=i.min(j) {
                dot += lower[i][k] * lower[j][k];
            }
            a[i][j] = dot;
        }
    }
    let x_exact: Vec<f64> = (0..n).map(|i| byte(24 + i) - 0.5).collect();
    (a, x_exact)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// CG on a random SPD system with a known solution must converge, and the
    /// reported residual must agree with an independent dense traversal.
    /// (The facade test checks convergence/residual bounds only; known-solution
    /// recovery and reported-vs-independent agreement are the non-duplicate
    /// oracles here.)
    #[test]
    fn cg_recovers_known_solution_of_random_spd_system(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        let (a, x_exact) = spd_case(&bytes);
        let n = a.len();
        let b = dense_apply(&a, &x_exact);
        prop_assume!(b.iter().any(|v| *v != 0.0));

        let solution = try_cg(&DenseOperator { rows: a.clone() }, &b, &cg_config(n))
            .expect("SPD system must solve");
        prop_assert!(solution.converged, "n={n}: status {:?}", solution.status);
        prop_assert!(solution.iterations <= cg_config(n).max_iterations);
        prop_assert!(solution.x.iter().all(|v| v.is_finite()));

        let independent = relative_residual(&a, &solution.x, &b);
        prop_assert!(independent <= 1e-8, "n={n}: independent residual {independent:e}");
        // Reported residual must agree with the independent recomputation
        // (same oracle pattern as fuzz/fuzz_targets/checked_fgmres.rs).
        prop_assert!(
            (solution.residual - independent).abs() < 1.0e-12 * independent.max(1.0),
            "n={n}: reported {} vs independent {independent}",
            solution.residual
        );
        for (u, v) in solution.x.iter().zip(&x_exact) {
            prop_assert!(
                (u - v).abs() <= 1e-6 * (1.0 + v.abs()),
                "n={n}: known solution missed: {u} vs {v}"
            );
        }
    }

    /// Congruence-scaling metamorphic relation: for a positive diagonal D,
    /// the congruence-scaled system (D·A·D)·y = D·b is still SPD and
    /// x = D·y solves A·x = b. Congruence preserves symmetry; LEFT row
    /// scaling D·A·x = D·b does NOT (it is nonsymmetric for distinct D and
    /// invalid for CG — it belongs to the FGMRES port below, which handles
    /// nonsymmetric systems).
    #[test]
    fn cg_is_invariant_under_congruence_scaling(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        let (a, x_exact) = spd_case(&bytes);
        let n = a.len();
        let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 255.0;
        let scales: Vec<f64> = (0..n).map(|i| 0.5 + byte(40 + i)).collect();

        let dad: Vec<Vec<f64>> = a
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, v)| v * scales[i] * scales[j])
                    .collect()
            })
            .collect();
        let b = dense_apply(&a, &x_exact);
        let db: Vec<f64> = b.iter().zip(&scales).map(|(v, s)| v * s).collect();

        let x_plain = try_cg(&DenseOperator { rows: a.clone() }, &b, &cg_config(n))
            .expect("plain solve")
            .x;
        let y_scaled = try_cg(&DenseOperator { rows: dad }, &db, &cg_config(n))
            .expect("congruence solve")
            .x;
        let x_from_scaled: Vec<f64> = y_scaled
            .iter()
            .zip(&scales)
            .map(|(yi, s)| yi * s)
            .collect();
        for (u, v) in x_from_scaled.iter().zip(&x_plain) {
            prop_assert!(
                (u - v).abs() <= 1e-6 * (1.0 + v.abs()),
                "congruence solve diverged: {u} vs {v}"
            );
        }
        // And the known solution is recovered by the plain solve.
        for (u, v) in x_plain.iter().zip(&x_exact) {
            prop_assert!(
                (u - v).abs() <= 1e-6 * (1.0 + v.abs()),
                "known solution missed: {u} vs {v}"
            );
        }
    }

    /// FGMRES on the non-symmetric / clustered / singular families, ported
    /// in-process from fuzz/fuzz_targets/checked_fgmres.rs so CI exercises
    /// them without cargo-fuzz. The facade test only covers easy DD families.
    /// If the port deviates from the fuzz target's math, the fuzz target
    /// wins — it is the reviewed reference.
    #[test]
    fn fgmres_families_have_residual_oracle(
        bytes in prop::collection::vec(any::<u8>(), 96),
    ) {
        const TOLERANCE: f64 = 1.0e-8;
        let byte = |index: usize| bytes.get(index).copied().unwrap_or_default();
        let n = 1 + usize::from(byte(0)) % 8;
        let family = byte(1) % 4;
        let incompatible = family == 3;
        let mut diagonal = vec![1.0; n];
        let mut lower = vec![0.0; n - 1];
        let mut upper = vec![0.0; n - 1];
        let spread = if family == 2 { 1.0e-5 } else { 1.0 };
        for (i, value) in diagonal.iter_mut().enumerate() {
            *value += spread * f64::from(byte(2 + i)) / 255.0;
        }
        for i in 0..n - 1 {
            let off_diagonal = if family == 2 { 1.0e-6 } else { 0.05 };
            lower[i] = off_diagonal * f64::from(byte(2 + n + i)) / 255.0;
            upper[i] = if family == 1 {
                -0.025 - 0.025 * f64::from(byte(2 + 2 * n + i)) / 255.0
            } else {
                lower[i]
            };
        }
        if incompatible {
            diagonal[n - 1] = 0.0;
            if n > 1 {
                lower[n - 2] = 0.0;
                upper[n - 2] = 0.0;
            }
        }

        // Dense oracle built from the same diagonal/sub/super arrays as the
        // fuzz target's independent traversal.
        let mut oracle = vec![vec![0.0; n]; n];
        for i in 0..n {
            oracle[i][i] = diagonal[i];
        }
        for i in 0..n - 1 {
            oracle[i][i + 1] = upper[i];
            oracle[i + 1][i] = lower[i];
        }
        let exact: Vec<f64> = (0..n)
            .map(|i| 0.125 + f64::from(byte(2 + 3 * n + i)) / 255.0)
            .collect();
        let mut rhs = dense_apply(&oracle, &exact);
        if incompatible {
            rhs[n - 1] = 1.0;
        }
        let rhs_norm: f64 = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();

        let config = FgmresConfig {
            max_iterations: 32,
            restart: n,
            tolerance: TOLERANCE,
            ..FgmresConfig::default()
        };
        let outcome = try_fgmres(&DenseOperator { rows: oracle.clone() }, &rhs, &config);

        if incompatible {
            // Family-3 contract: a breakdown error, or an explicitly
            // non-converged status — never Converged.
            match outcome {
                Err(SolverError::Breakdown { .. }) => {}
                Ok(result) => {
                    prop_assert_eq!(result.x.len(), n);
                    prop_assert!(
                        result.x.iter().all(|value| value.is_finite()),
                        "family {family}: non-finite solution"
                    );
                    prop_assert!(!result.converged);
                    prop_assert!(
                        matches!(
                            result.status,
                            SolverStatus::Breakdown
                                | SolverStatus::Stagnated
                                | SolverStatus::Diverged
                                | SolverStatus::MaxIterationsReached
                        ),
                        "family {family}: unexpected status {:?}",
                        result.status
                    );
                    let residual = relative_residual(&oracle, &result.x, &rhs);
                    prop_assert!(
                        (result.residual - residual).abs() < 1.0e-12 * residual.max(1.0),
                        "family {family}: reported {} vs oracle {residual}",
                        result.residual
                    );
                    // The zeroed last row cannot satisfy rhs[n-1] = 1.
                    prop_assert!(residual >= 1.0 / rhs_norm);
                }
                Err(error) => prop_assert!(
                    false,
                    "family {family} unexpectedly rejected with non-breakdown error: {error}"
                ),
            }
            return Ok(());
        }

        match outcome {
            Ok(result) => {
                prop_assert_eq!(result.x.len(), n);
                prop_assert!(
                    result.x.iter().all(|value| value.is_finite()),
                    "family {family}: non-finite solution"
                );
                let residual = relative_residual(&oracle, &result.x, &rhs);
                prop_assert!(
                    (result.residual - residual).abs() < 1.0e-12 * residual.max(1.0),
                    "family {family}: reported {} vs oracle {residual}, solution {:?}",
                    result.residual,
                    result.x
                );
                prop_assert!(
                    result.converged && result.status == SolverStatus::Converged,
                    "family {family}: expected convergence, got {:?} (residual {residual:e})",
                    result.status
                );
                prop_assert!(
                    residual <= TOLERANCE,
                    "family {family}: residual {residual:e} above tolerance"
                );
                prop_assert!(
                    result
                        .x
                        .iter()
                        .zip(&exact)
                        .all(|(x, e)| (x - e).abs() < 1.0e-7),
                    "family {family}: known solution missed"
                );
            }
            Err(error) => prop_assert!(
                false,
                "family {family} unexpectedly rejected: {error}"
            ),
        }
    }
}
