//! Scale invariance of the Newton forcing tolerance and inner GMRES work.

// Rust guideline compliant 2026-10-09

use std::cell::RefCell;

use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_iterative::{GmresConfig, gmres};
use sonium_solvers_nonlinear::{
    ForcingTerm, InexactNewtonConfig, NewtonConfig, NewtonSolution, newton_raphson_continuation,
    newton_raphson_inexact,
};

const INITIAL: [f64; 2] = [1.1, 1.08];
const ETA_MAX: f64 = 0.5;

// Dimensionless displacement and temperature with mutual coupling and a known
// equilibrium at [1, 1]. The equations model nonlinear elasticity and heat balance.
fn residual(scale: f64, state: &[f64]) -> [f64; 2] {
    let displacement = state[0];
    let temperature_offset = state[1] - 1.0;
    [
        scale * (displacement * displacement - 1.0 + 0.2 * temperature_offset),
        scale
            * (0.2 * (displacement - 1.0) + 4.0 * temperature_offset + temperature_offset.powi(3)),
    ]
}

struct Jacobian {
    scale: f64,
    diagonal: [f64; 2],
}

impl Jacobian {
    fn at(scale: f64, state: &[f64]) -> Self {
        Self {
            scale,
            diagonal: [2.0 * state[0], 4.0 + 3.0 * (state[1] - 1.0).powi(2)],
        }
    }
}

impl LinearOperator<f64> for Jacobian {
    fn num_rows(&self) -> usize {
        2
    }

    fn num_cols(&self) -> usize {
        2
    }

    fn apply_into(&self, x: &[f64], y: &mut [f64]) {
        y[0] = self.scale * (self.diagonal[0] * x[0] + 0.2 * x[1]);
        y[1] = self.scale * (0.2 * x[0] + self.diagonal[1] * x[1]);
    }

    fn apply_transpose_into(&self, x: &[f64], y: &mut [f64]) {
        self.apply_into(x, y);
    }
}

#[derive(Debug)]
struct InnerSolve {
    state: [f64; 2],
    eta: f64,
    iterations: usize,
}

fn solve(scale: f64, config: &InexactNewtonConfig) -> (NewtonSolution<f64>, Vec<InnerSolve>) {
    let trace = RefCell::new(Vec::new());
    let result = newton_raphson_inexact(
        &INITIAL,
        |state| residual(scale, state).to_vec(),
        |state, rhs, eta| {
            let jacobian = Jacobian::at(scale, state);
            let inner = gmres(
                &jacobian,
                rhs,
                &GmresConfig {
                    tolerance: eta,
                    restart: 2,
                    ..Default::default()
                },
            );
            assert!(inner.converged, "GMRES must attain the requested tolerance");
            let mut applied = [0.0; 2];
            jacobian.apply_into(&inner.x, &mut applied);
            let error = (applied[0] - rhs[0]).hypot(applied[1] - rhs[1]);
            assert!(error <= (eta + 1e-15) * rhs[0].hypot(rhs[1]));
            trace.borrow_mut().push(InnerSolve {
                state: [state[0], state[1]],
                eta,
                iterations: inner.iterations,
            });
            Ok(inner.x)
        },
        config,
    )
    .unwrap();
    (result, trace.into_inner())
}

fn residual_rows(scales: [f64; 2], state: &[f64]) -> [f64; 2] {
    let base = residual(1.0, state);
    [scales[0] * base[0], scales[1] * base[1]]
}

struct JacobianRows {
    scales: [f64; 2],
    diagonal: [f64; 2],
}

impl LinearOperator<f64> for JacobianRows {
    fn num_rows(&self) -> usize {
        2
    }

    fn num_cols(&self) -> usize {
        2
    }

    fn apply_into(&self, x: &[f64], y: &mut [f64]) {
        y[0] = self.scales[0] * (self.diagonal[0] * x[0] + 0.2 * x[1]);
        y[1] = self.scales[1] * (0.2 * x[0] + self.diagonal[1] * x[1]);
    }

    fn apply_transpose_into(&self, x: &[f64], y: &mut [f64]) {
        // Row scaling breaks symmetry: (D J)^T = J D for symmetric J.
        y[0] = self.diagonal[0] * self.scales[0] * x[0] + 0.2 * self.scales[1] * x[1];
        y[1] = 0.2 * self.scales[0] * x[0] + self.diagonal[1] * self.scales[1] * x[1];
    }
}

fn solve_rows(
    scales: [f64; 2],
    config: &InexactNewtonConfig,
) -> (NewtonSolution<f64>, Vec<InnerSolve>) {
    let trace = RefCell::new(Vec::new());
    let result = newton_raphson_inexact(
        &INITIAL,
        |state| residual_rows(scales, state).to_vec(),
        |state, rhs, eta| {
            let jacobian = JacobianRows {
                scales,
                diagonal: [2.0 * state[0], 4.0 + 3.0 * (state[1] - 1.0).powi(2)],
            };
            let inner = gmres(
                &jacobian,
                rhs,
                &GmresConfig {
                    tolerance: eta,
                    restart: 2,
                    ..Default::default()
                },
            );
            assert!(inner.converged, "GMRES must attain the requested tolerance");
            trace.borrow_mut().push(InnerSolve {
                state: [state[0], state[1]],
                eta,
                iterations: inner.iterations,
            });
            Ok(inner.x)
        },
        config,
    )
    .unwrap();
    (result, trace.into_inner())
}

#[test]
fn disparate_row_scales_converge_with_comparable_work() {
    // Per-physics units: only one equation carries the 1e6 scale, unlike
    // the uniform rescaling above. Exact Newton directions are invariant
    // under row scaling, but the inexact stopping norm is not, so this
    // compares realized work instead of asserting identical traces.
    let config = InexactNewtonConfig {
        newton: NewtonConfig {
            absolute_tolerance: 0.0,
            relative_tolerance: 1e-8,
            ..Default::default()
        },
        forcing: ForcingTerm::EisenstatWalker {
            eta_max: ETA_MAX,
            q: 2.0,
        },
        ..Default::default()
    };
    let (unscaled, unscaled_trace) = solve_rows([1.0, 1.0], &config);
    let unscaled_inner: usize = unscaled_trace.iter().map(|step| step.iterations).sum();
    for scales in [[1.0, 1e6], [1e6, 1.0]] {
        let (scaled, trace) = solve_rows(scales, &config);
        assert!(scaled.converged, "row scales {scales:?} must converge");
        // The stopping norm is dominated by the heavily scaled equation,
        // so both components legitimately end looser than the unscaled
        // 1e-8 relative gate suggests (measured root errors up to 2.5e-4):
        // the solver converged in the norm it was given. Gate physical
        // root error at 1e-3 for both components.
        for (x, label) in scaled.x.iter().zip(["displacement", "temperature"]) {
            assert!(
                (x - 1.0).abs() < 1e-3,
                "{label} root error {} for row scales {scales:?}",
                (x - 1.0).abs()
            );
        }
        let inner: usize = trace.iter().map(|step| step.iterations).sum();
        assert!(
            scaled.iterations <= unscaled.iterations + 1,
            "outer iterations {} vs unscaled {} for row scales {scales:?} \
             (residual evaluations {} vs {}, inner iterations {inner} vs {unscaled_inner})",
            scaled.iterations,
            unscaled.iterations,
            scaled.residual_evaluations,
            unscaled.residual_evaluations,
        );
        assert!(
            inner <= 2 * unscaled_inner.max(1),
            "inner iterations {inner} vs unscaled {unscaled_inner} for row scales {scales:?}"
        );
        assert!(trace.iter().all(|step| step.eta <= ETA_MAX));
    }
}

#[test]
fn choice_two_preserves_requested_accuracy_and_work_under_scaling() {
    let config = InexactNewtonConfig {
        newton: NewtonConfig {
            absolute_tolerance: 0.0,
            relative_tolerance: 1e-8,
            ..Default::default()
        },
        forcing: ForcingTerm::EisenstatWalker {
            eta_max: ETA_MAX,
            q: 2.0,
        },
        ..Default::default()
    };
    let (unscaled, trace) = solve(1.0, &config);
    let (scaled, scaled_trace) = solve(1e6, &config);
    assert!(unscaled.converged && scaled.converged);
    assert_eq!(unscaled.iterations, scaled.iterations);
    assert_eq!(trace.len(), scaled_trace.len());
    assert!(trace.iter().any(|step| step.iterations == 1));
    assert!(trace.iter().any(|step| step.iterations == 2));
    assert!((trace[0].eta - ETA_MAX).abs() < f64::EPSILON);

    for (step, scaled_step) in trace.iter().zip(scaled_trace) {
        assert!((step.eta - scaled_step.eta).abs() < 1e-12);
        assert_eq!(step.iterations, scaled_step.iterations);
        for (x, scaled_x) in step.state.iter().zip(scaled_step.state) {
            assert!((x - scaled_x).abs() < 1e-12);
        }
    }
    for pair in trace.windows(2) {
        let [u, v] = residual(1.0, &pair[0].state);
        let [x, y] = residual(1.0, &pair[1].state);
        let ratio_squared = (x.hypot(y) / u.hypot(v)).powi(2);
        let bound = pair[0].eta.powi(2);
        let expected = if bound > 0.1 {
            ratio_squared.max(bound)
        } else {
            ratio_squared
        }
        .min(ETA_MAX);
        assert!((pair[1].eta - expected).abs() < 1e-12);
    }

    let inner_iterations: usize = trace.iter().map(|step| step.iterations).sum();
    // Run the matrix-free entry point with no pseudo-time shift so the
    // Jacobian and globalisation are equivalent to the callback solve.
    for (scale, expected) in [(1.0, unscaled), (1e6, scaled)] {
        let continuation = newton_raphson_continuation(
            &INITIAL,
            |state| residual(scale, state).to_vec(),
            |state, direction| {
                let mut out = vec![0.0; 2];
                Jacobian::at(scale, state).apply_into(direction, &mut out);
                out
            },
            &config,
        )
        .unwrap();
        assert!(continuation.converged);
        assert_eq!(continuation.iterations, expected.iterations);
        assert_eq!(continuation.inner_iterations, inner_iterations);
        for (x, matrix_free_x) in expected.x.iter().zip(continuation.x) {
            assert!((x - 1.0).abs() < 1e-8);
            assert!((x - matrix_free_x).abs() < 1e-12);
        }
    }
}
