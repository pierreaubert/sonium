#![no_main]

// Rust guideline compliant 2026-10-09

use libfuzzer_sys::fuzz_target;
use sonium_solvers::sparse::FnOperator;
use sonium_solvers::{try_fgmres, FgmresConfig, SolverError, SolverStatus};

const TOLERANCE: f64 = 1.0e-8;

fuzz_target!(|bytes: &[u8]| {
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

    let operator = FnOperator::new(n, n, {
        let diagonal = diagonal.clone();
        let lower = lower.clone();
        let upper = upper.clone();
        move |x: &[f64]| {
            let mut y: Vec<_> = diagonal.iter().zip(x).map(|(d, x)| d * x).collect();
            for i in 0..n - 1 {
                y[i] += upper[i] * x[i + 1];
                y[i + 1] += lower[i] * x[i];
            }
            y
        }
    });

    // Use a dense independent traversal for both the RHS and fresh residual.
    let mut oracle = vec![vec![0.0; n]; n];
    for i in 0..n {
        oracle[i][i] = diagonal[i];
    }
    for i in 0..n - 1 {
        oracle[i][i + 1] = upper[i];
        oracle[i + 1][i] = lower[i];
    }
    let apply_oracle = |x: &[f64]| -> Vec<f64> {
        oracle
            .iter()
            .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
            .collect()
    };
    let exact: Vec<_> = (0..n)
        .map(|i| 0.125 + f64::from(byte(2 + 3 * n + i)) / 255.0)
        .collect();
    let mut rhs = apply_oracle(&exact);
    if incompatible {
        rhs[n - 1] = 1.0;
    }
    let config = FgmresConfig {
        max_iterations: 32,
        restart: n,
        tolerance: TOLERANCE,
        ..FgmresConfig::default()
    };
    let result = match try_fgmres(&operator, &rhs, &config) {
        Ok(result) => result,
        Err(SolverError::Breakdown { .. }) if incompatible => return,
        Err(error) => panic!("FGMRES family {family} unexpectedly rejected: {error}"),
    };
    assert_eq!(result.x.len(), n);
    assert!(result.x.iter().all(|value| value.is_finite()));
    let rhs_norm = rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
    let relative_residual = apply_oracle(&result.x)
        .iter()
        .zip(&rhs)
        .map(|(ax, b)| (ax - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / rhs_norm;
    assert!(
        (result.residual - relative_residual).abs() < 1.0e-12 * relative_residual.max(1.0),
        "family {family}: reported {}, oracle {relative_residual}, solution {:?}",
        result.residual,
        result.x
    );
    if incompatible {
        assert!(!result.converged);
        assert!(matches!(
            result.status,
            SolverStatus::Breakdown
                | SolverStatus::Stagnated
                | SolverStatus::Diverged
                | SolverStatus::MaxIterationsReached
        ));
        assert!(relative_residual >= 1.0 / rhs_norm);
    } else {
        assert!(result.converged && result.status == SolverStatus::Converged);
        assert!(relative_residual <= TOLERANCE);
        assert!(result
            .x
            .iter()
            .zip(exact)
            .all(|(x, exact)| (x - exact).abs() < 1.0e-7));
    }
});
