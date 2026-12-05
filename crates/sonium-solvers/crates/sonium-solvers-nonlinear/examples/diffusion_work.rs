//! Compare assembled tridiagonal Newton and matrix-free Newton–GMRES on nonlinear diffusion.
// Rust guideline compliant 2026-10-09

use sonium_solvers_nonlinear::{
    ForcingTerm, InexactNewtonConfig, NewtonConfig, newton_raphson, newton_raphson_continuation,
};
use std::{cell::Cell, time::Instant};

// Backward Euler with dt/h²=1, conductivity 1+u² and zero Dirichlet endpoints.
fn diffusion(field: &[f64], potential: impl Fn(usize) -> f64) -> Vec<f64> {
    (0..field.len())
        .map(|i| {
            let left = if i > 0 { potential(i - 1) } else { 0.0 };
            let right = if i + 1 < field.len() {
                potential(i + 1)
            } else {
                0.0
            };
            field[i] + 2.0 * potential(i) - left - right
        })
        .collect()
}

fn action(x: &[f64]) -> Vec<f64> {
    diffusion(x, |i| x[i] + x[i].powi(3) / 3.0)
}

fn jacobian(x: &[f64], v: &[f64]) -> Vec<f64> {
    diffusion(v, |i| (1.0 + x[i] * x[i]) * v[i])
}

fn assembled_solve(x: &[f64], rhs: &[f64]) -> Result<Vec<f64>, String> {
    let k: Vec<_> = x.iter().map(|u| 1.0 + u * u).collect();
    let mut diag: Vec<_> = k.iter().map(|d| 1.0 + 2.0 * d).collect();
    let mut y = rhs.to_vec();
    for i in 1..x.len() {
        let factor = -k[i - 1] / diag[i - 1];
        diag[i] += factor * k[i];
        y[i] -= factor * y[i - 1];
    }
    for i in (0..x.len()).rev() {
        if i + 1 < x.len() {
            y[i] += k[i + 1] * y[i + 1];
        }
        y[i] /= diag[i];
    }
    Ok(y)
}

fn main() {
    println!(
        "n,method,eta_max,residual_evals,inner_iterations,final_relative_residual,solution_error_inf,wall_ms,status"
    );
    let mut failures = 0;
    for n in [128, 1024, 8192] {
        let exact: Vec<_> = (0..n)
            .map(|i| (3.0 * std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64).sin())
            .collect();
        let load = action(&exact);
        let norm = load.iter().map(|b| b * b).sum::<f64>().sqrt();
        let direction: Vec<_> = (0..n).map(|i| (i as f64 * 1.3).cos()).collect();
        let perturbed = |h| {
            action(
                &exact
                    .iter()
                    .zip(&direction)
                    .map(|(x, v)| x + h * v)
                    .collect::<Vec<_>>(),
            )
        };
        let plus = perturbed(1e-5);
        let minus = perturbed(-1e-5);
        for ((a, b), jv) in plus.iter().zip(minus).zip(jacobian(&exact, &direction)) {
            assert!(((a - b) / 2e-5 - jv).abs() < 1e-8);
        }
        for cap in [0.0, 0.05, 0.25, 0.5] {
            let evaluated = Cell::new(0);
            let residual = |x: &[f64]| {
                evaluated.set(evaluated.get() + 1);
                action(x)
                    .into_iter()
                    .zip(&load)
                    .map(|(a, b)| a - b)
                    .collect()
            };
            let initial = vec![0.0; n];
            let config = NewtonConfig {
                relative_tolerance: 1e-9,
                absolute_tolerance: 0.0,
                ..Default::default()
            };
            let start = Instant::now();
            let (method, result) = if cap == 0.0 {
                (
                    "assembled",
                    newton_raphson(&initial, residual, assembled_solve, &config),
                )
            } else {
                (
                    "matrix-free",
                    newton_raphson_continuation(
                        &initial,
                        residual,
                        jacobian,
                        &InexactNewtonConfig {
                            newton: config,
                            forcing: ForcingTerm::EisenstatWalker {
                                eta_max: cap,
                                q: 2.0,
                            },
                            ..Default::default()
                        },
                    ),
                )
            };
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            match result {
                Ok(sol) => {
                    let rel = action(&sol.x)
                        .iter()
                        .zip(&load)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        / norm;
                    let error = sol
                        .x
                        .iter()
                        .zip(&exact)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    let ok = sol.converged && rel <= 1e-9 && error < 1e-7;
                    failures += usize::from(!ok);
                    println!(
                        "{n},{method},{cap},{},{},{rel:e},{error:e},{ms:.4},{ok}",
                        evaluated.get(),
                        sol.inner_iterations
                    );
                }
                Err(err) => {
                    failures += 1;
                    eprintln!("{method} n={n} eta={cap}: {err}");
                    println!("{n},{method},{cap},{},,,,{ms:.4},failed", evaluated.get());
                }
            }
        }
    }
    assert_eq!(failures, 0);
}
