//! Metamorphic property tests for `sonium-solvers-nonlinear`.
//!
//! Known-root Newton oracles for f(x) = x² − c, an equation-scaling
//! metamorphic relation (the tolerance-scaling bug class from
//! reviews/README.md priority 5: scaling the equation and Jacobian must not
//! change the reached root), and a known-fixed-point residual oracle for
//! Anderson acceleration on linear contractions.

// Rust guideline compliant 2026-12-15

use proptest::prelude::*;
use sonium_solvers_nonlinear::{
    AndersonConfig, NewtonConfig, anderson_acceleration, newton_raphson,
};

/// Solve callback for the scaled quadratic: J(x) = scale·2x, solved
/// componentwise. Works under either rhs sign convention because the
/// Newton update reduces to (x² + c)/(2x) either way.
fn scaled_sqrt_solve(scale: f64) -> impl Fn(&[f64], &[f64]) -> Result<Vec<f64>, String> {
    move |x, rhs| {
        let denom = scale * 2.0 * x[0];
        if !denom.is_finite() || denom == 0.0 {
            return Err(format!("zero or non-finite Jacobian at x = {x:?}"));
        }
        Ok(rhs.iter().map(|value| value / denom).collect())
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Newton on f(x) = x² − c for random c > 0 must recover the known root
    /// √c, with the true residual bounded independently of the solver's own
    /// reported metrics.
    #[test]
    fn newton_recovers_known_root_of_quadratic(
        bytes in prop::collection::vec(any::<u8>(), 4),
    ) {
        let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 255.0;
        let c = 0.05 + byte(0) * 19.95;
        let config = NewtonConfig {
            max_iterations: 200,
            ..NewtonConfig::default()
        };

        let result = newton_raphson(
            &[1.0_f64],
            move |x| vec![x[0] * x[0] - c],
            scaled_sqrt_solve(1.0),
            &config,
        );
        prop_assert!(result.is_ok(), "c={c:e}: Newton rejected a well-posed problem");
        let solution = result.expect("checked by prop_assert above");

        prop_assert!(solution.converged, "c={c:e}: status {:?}", solution.status);
        prop_assert!(solution.x.iter().all(|value| value.is_finite()));
        let root = c.sqrt();
        prop_assert!(
            (solution.x[0] - root).abs() <= 1e-6 * root,
            "c={c:e}: root {} vs {root:e}",
            solution.x[0]
        );
        let residual = (solution.x[0] * solution.x[0] - c).abs();
        prop_assert!(
            residual <= 1e-6 * c,
            "c={c:e}: true residual {residual:e} above 1e-6·c"
        );
    }

    /// Equation-scaling metamorphic relation: solving (s·f, s·J) for
    /// s ∈ {1e-6, 1, 1e6} must reach the SAME root as the unscaled problem.
    /// The absolute tolerance is pinned to zero so convergence is governed
    /// by the scale-invariant relative criterion (s cancels in ‖F‖/‖F₀‖);
    /// a solver that let the equation scale leak into the effective
    /// tolerance would diverge here (reviews/README.md priority 5). The
    /// agreement bound absorbs the rare race where two scales cross the
    /// relative threshold one quadratic step apart. Asserts root agreement,
    /// not internal tolerance equality.
    #[test]
    fn newton_roots_agree_under_equation_scaling(
        bytes in prop::collection::vec(any::<u8>(), 4),
    ) {
        let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 255.0;
        let c = 0.05 + byte(0) * 19.95;
        let root = c.sqrt();
        let config = NewtonConfig {
            max_iterations: 200,
            absolute_tolerance: 0.0,
            relative_tolerance: 1e-8,
            ..NewtonConfig::default()
        };

        let mut roots = Vec::with_capacity(3);
        for scale in [1.0e-6_f64, 1.0, 1.0e6] {
            let result = newton_raphson(
                &[1.0_f64],
                move |x| vec![scale * (x[0] * x[0] - c)],
                scaled_sqrt_solve(scale),
                &config,
            );
            prop_assert!(
                result.is_ok(),
                "scale {scale:e}: Newton rejected the scaled problem"
            );
            let solution = result.expect("checked by prop_assert above");
            prop_assert!(
                solution.converged,
                "scale {scale:e}: status {:?}",
                solution.status
            );
            prop_assert!(
                (solution.x[0] - root).abs() <= 1e-6 * root,
                "scale {scale:e}: root {} vs {root:e}",
                solution.x[0]
            );
            roots.push(solution.x[0]);
        }

        // Pairwise agreement: the three scales must land on the same root.
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            prop_assert!(
                (roots[a] - roots[b]).abs() <= 1e-6 * root,
                "scales disagree: {} vs {}",
                roots[a],
                roots[b]
            );
        }
    }

    /// Anderson acceleration on a linear contraction g(x) = α·x + β with
    /// |α| ≤ 0.9 must recover the known fixed point β/(1−α), verified by an
    /// independently computed fixed-point residual ‖g(x) − x‖.
    #[test]
    fn anderson_recovers_known_fixed_point_of_linear_contraction(
        bytes in prop::collection::vec(any::<u8>(), 4),
    ) {
        let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 255.0;
        let alpha = -0.9 + 1.8 * byte(0);
        let beta = -10.0 + 20.0 * byte(1);
        let initial = vec![-1.0 + 2.0 * byte(2)];
        let fixed_point = beta / (1.0 - alpha);

        let config = AndersonConfig {
            depth: 3,
            mixing: 1.0,
            max_iterations: 2000,
            absolute_tolerance: 1.0e-12,
            relative_tolerance: 1.0e-12,
            safeguarding: true,
            ..AndersonConfig::default()
        };
        let result = anderson_acceleration(&initial, move |x| vec![alpha * x[0] + beta], &config);
        prop_assert!(result.is_ok(), "contraction unexpectedly rejected");
        let solution = result.expect("checked by prop_assert above");

        prop_assert!(solution.converged, "alpha={alpha:e}: status {:?}", solution.status);
        prop_assert!(solution.x.iter().all(|value| value.is_finite()));
        let residual = (alpha * solution.x[0] + beta - solution.x[0]).abs();
        prop_assert!(
            residual <= 1e-9,
            "alpha={alpha:e}: fixed-point residual {residual:e}"
        );
        prop_assert!(
            (solution.x[0] - fixed_point).abs() <= 1e-6 * fixed_point.abs().max(1.0),
            "alpha={alpha:e}: fixed point {} vs {fixed_point:e}",
            solution.x[0]
        );
    }
}
