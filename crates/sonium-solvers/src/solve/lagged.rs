//! Lagged (reused) AMG preconditioner sessions for matrix sequences.
//!
//! Frequency sweeps, time stepping, and optimization loops solve a
//! sequence of closely related systems. The stateless facade entry
//! points in the parent module rebuild the AMG hierarchy on every
//! call; stored performance records put that setup at 60–90% of a
//! solve (Phase B3). This session keeps one AMG preconditioner
//! across solves and refreshes it only when the reuse policy says
//! the old one can no longer be trusted:
//!
//! - the CSR sparsity pattern changed,
//! - the matrix values drifted from the build matrix beyond the
//!   configured relative Frobenius-norm tolerance,
//! - the previous solve's iteration count grew beyond the
//!   configured fraction over the first (fresh-build) baseline, or
//! - the previous solve failed to converge — including one in-call
//!   retry with a freshly built preconditioner, so a stale
//!   preconditioner costs at most one extra solve, never a wrong
//!   answer. Convergence is certified exactly as in the facade:
//!   by an independently recomputed true relative residual.
//!
//! Only GMRES+AMG is offered: a preconditioner built for an earlier
//! matrix is still a fixed linear operator, which standard GMRES
//! accepts, while PCG additionally needs it to stay SPD for the
//! *current* matrix — a property reuse cannot promise.

use num_traits::{FromPrimitive, ToPrimitive};

use crate::CsrMatrix;
use crate::preconditioners::AmgPreconditioner;
use crate::traits::{AccuracyStatus, ComplexField, SolverStatus};

use super::{
    LinearSolveBackendProvenance, LinearSolveConfig, LinearSolveError, LinearSolveResult,
    LinearSolverType, LinearSystemAssumption, amg_config_for_dispatch, assumption_provenance,
    gmres_config_for_solve, gmres_variant_for_dispatch, run_gmres_dispatch,
    spmv_plan_config_for_solve, true_backward_error, true_relative_residual,
    try_amg_preconditioner, validate_amg_system, validate_linear_inputs,
};

/// When a cached AMG preconditioner must be rebuilt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreconditionerReusePolicy {
    /// Refresh when a solve takes more than
    /// `best * (1 + max_iteration_growth_fraction)` iterations (and
    /// at least `best + 2`), where `best` is the fewest iterations
    /// observed on the current build. The best-observed baseline —
    /// not the first, usually cold-start, solve — is what bounds
    /// slow iteration creep as the matrix drifts from the build
    /// point (measured: a cold baseline of 22 never fired while
    /// warm iterations crept 13 → 28, making reuse a net loss).
    pub max_iteration_growth_fraction: f64,
    /// Refresh when the relative Frobenius-norm drift from the
    /// build matrix exceeds this fraction. `f64::INFINITY` disables
    /// the drift check (iteration growth still applies).
    pub max_relative_value_drift: f64,
    /// Hard cap on consecutive reuses of one build.
    pub max_reuses: usize,
}

impl Default for PreconditionerReusePolicy {
    fn default() -> Self {
        Self {
            max_iteration_growth_fraction: 0.5,
            max_relative_value_drift: 0.25,
            max_reuses: usize::MAX,
        }
    }
}

/// Why a preconditioner build happened, or that the cache was reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreconditionerAction {
    /// First build in this session.
    InitialBuild,
    /// CSR pattern (dimensions, row pointers, column indices) changed.
    PatternChanged,
    /// Value drift from the build matrix exceeded the policy bound.
    ValueDrift,
    /// Previous iteration count grew beyond the policy bound.
    IterationGrowth,
    /// Previous solve failed to converge (or this solve's reused
    /// attempt did, and the in-call retry rebuilt).
    NonConvergence,
    /// The policy reuse cap was reached.
    ReuseLimit,
    /// The cached preconditioner was reused as-is.
    Reused,
}

/// Cumulative session statistics for setup-amortization reporting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaggedSolveStats {
    /// Total AMG builds performed.
    pub builds: usize,
    /// Solves served by a reused preconditioner (including a solve
    /// whose reused attempt failed and retried fresh in-call).
    pub reused_solves: usize,
    /// Total completed solves.
    pub solves: usize,
}

/// Result of one lagged-session solve.
#[derive(Debug, Clone)]
pub struct LaggedSolveOutcome<T: ComplexField> {
    /// The facade solve result (true-residual certified).
    pub result: LinearSolveResult<T>,
    /// What happened to the preconditioner for this solve.
    pub preconditioner_action: PreconditionerAction,
    /// True when the accepted solution came from the in-call fresh
    /// retry after a reused preconditioner failed to converge.
    pub retried_fresh: bool,
}

/// Cheap identity summary of a CSR matrix for reuse decisions.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MatrixFingerprint {
    pattern_hash: u64,
    frobenius_norm: f64,
}

fn matrix_fingerprint<T: ComplexField>(matrix: &CsrMatrix<T>) -> MatrixFingerprint {
    // FxHash-style fold over the pattern only; values enter through
    // the Frobenius norm so smooth value drift is a graded signal,
    // not a binary hash change.
    const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
    let mut hash = SEED;
    let mut mix = |value: u64| {
        hash = (hash.rotate_left(5) ^ value).wrapping_mul(SEED);
    };
    mix(matrix.num_rows as u64);
    mix(matrix.num_cols as u64);
    for &ptr in &matrix.row_ptrs {
        mix(ptr as u64);
    }
    for &col in &matrix.col_indices {
        mix(col as u64);
    }
    let frobenius_norm = matrix
        .values
        .iter()
        .map(|value| value.norm_sqr().to_f64().unwrap_or(f64::INFINITY))
        .sum::<f64>()
        .sqrt();
    MatrixFingerprint {
        pattern_hash: hash,
        frobenius_norm,
    }
}

/// Decision-only preconditioner-reuse state machine.
///
/// Drivers with their own Krylov loops and preconditioner kinds
/// (for example the room-acoustics FEM sweep, which builds
/// shifted-Laplacian ILUT/AMG/Schwarz variants) cannot adopt
/// [`LaggedAmgSession`] wholesale, but they face the identical
/// question on every step: rebuild, or reuse? This controller owns
/// that decision — build fingerprint, best-observed iteration
/// baseline, reuse cap, pending refresh reasons — while the driver
/// keeps building and applying its own preconditioner. The
/// session below is itself implemented on this controller, so both
/// paths share one measured policy instead of divergent ad-hoc
/// heuristics (a trailing-median spike test, for instance, follows
/// slow iteration creep and never fires; the best-observed
/// baseline here does).
#[derive(Debug, Clone)]
pub struct PreconditionerReuseController {
    policy: PreconditionerReusePolicy,
    has_build: bool,
    build_fingerprint: Option<MatrixFingerprint>,
    best_iterations: Option<usize>,
    reuses: usize,
    pending_refresh: Option<PreconditionerAction>,
    builds: usize,
}

impl Default for PreconditionerReuseController {
    fn default() -> Self {
        Self::new()
    }
}

impl PreconditionerReuseController {
    /// New controller with the default reuse policy.
    pub fn new() -> Self {
        Self::with_policy(PreconditionerReusePolicy::default())
    }

    /// New controller with an explicit reuse policy.
    pub fn with_policy(policy: PreconditionerReusePolicy) -> Self {
        Self {
            policy,
            has_build: false,
            build_fingerprint: None,
            best_iterations: None,
            reuses: 0,
            pending_refresh: None,
            builds: 0,
        }
    }

    /// The controller's reuse policy.
    pub fn policy(&self) -> PreconditionerReusePolicy {
        self.policy
    }

    /// Total builds recorded (the setup count being amortized).
    pub fn builds(&self) -> usize {
        self.builds
    }

    /// Solves served by the current build beyond its first.
    pub fn reuses(&self) -> usize {
        self.reuses
    }

    /// Fewest iterations observed on the current build.
    pub fn best_iterations(&self) -> Option<usize> {
        self.best_iterations
    }

    /// Decide for the next solve, checking `matrix` against the
    /// build fingerprint (pattern change, value drift) in addition
    /// to controller state.
    pub fn decide<T: ComplexField>(&self, matrix: &CsrMatrix<T>) -> PreconditionerAction {
        if !self.has_build {
            return PreconditionerAction::InitialBuild;
        }
        if let Some(build) = &self.build_fingerprint {
            let fingerprint = matrix_fingerprint(matrix);
            if build.pattern_hash != fingerprint.pattern_hash {
                return PreconditionerAction::PatternChanged;
            }
            if build.frobenius_norm > 0.0 && fingerprint.frobenius_norm.is_finite() {
                let drift = (fingerprint.frobenius_norm - build.frobenius_norm).abs()
                    / build.frobenius_norm;
                if drift > self.policy.max_relative_value_drift {
                    return PreconditionerAction::ValueDrift;
                }
            }
        }
        self.decide_state()
    }

    /// Decide from controller state alone (pending refresh, reuse
    /// cap), for drivers whose matrix pattern is fixed for the
    /// whole sequence and whose values drift by construction.
    pub fn decide_state(&self) -> PreconditionerAction {
        if !self.has_build {
            return PreconditionerAction::InitialBuild;
        }
        if let Some(reason) = self.pending_refresh {
            return reason;
        }
        if self.reuses >= self.policy.max_reuses {
            return PreconditionerAction::ReuseLimit;
        }
        PreconditionerAction::Reused
    }

    /// Record that a fresh preconditioner was just built.
    /// `matrix` fingerprints the build point when supplied.
    pub fn record_build<T: ComplexField>(&mut self, matrix: Option<&CsrMatrix<T>>) {
        self.has_build = true;
        self.build_fingerprint = matrix.map(matrix_fingerprint);
        self.best_iterations = None;
        self.reuses = 0;
        self.pending_refresh = None;
        self.builds += 1;
    }

    /// Record one completed solve under `action`.
    ///
    /// Updates the best-observed baseline and arms the next
    /// refresh on iteration growth beyond the policy bound or on
    /// non-convergence.
    pub fn observe_solve(
        &mut self,
        action: PreconditionerAction,
        iterations: usize,
        converged: bool,
    ) {
        if action == PreconditionerAction::Reused {
            self.reuses += 1;
        }
        if !converged {
            self.pending_refresh = Some(PreconditionerAction::NonConvergence);
            return;
        }
        match self.best_iterations {
            Some(best) if iterations >= best => {
                let limit = ((best as f64 * (1.0 + self.policy.max_iteration_growth_fraction))
                    .ceil() as usize)
                    .max(best + 2);
                if iterations > limit {
                    self.pending_refresh = Some(PreconditionerAction::IterationGrowth);
                }
            }
            _ => self.best_iterations = Some(iterations),
        }
    }

    /// Drop all build state; the next decision is `InitialBuild`.
    pub fn invalidate(&mut self) {
        self.has_build = false;
        self.build_fingerprint = None;
        self.best_iterations = None;
        self.reuses = 0;
        self.pending_refresh = None;
    }
}

/// Stateful GMRES+AMG solver that reuses one AMG build across a
/// sequence of related systems under a [`PreconditionerReusePolicy`].
pub struct LaggedAmgSession<T: ComplexField> {
    controller: PreconditionerReuseController,
    cached: Option<AmgPreconditioner<T>>,
    stats: LaggedSolveStats,
}

impl<T: ComplexField> std::fmt::Debug for LaggedAmgSession<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaggedAmgSession")
            .field("policy", &self.controller.policy())
            .field("has_cached_preconditioner", &self.cached.is_some())
            .field("stats", &self.stats)
            .finish()
    }
}

impl<T: ComplexField> Default for LaggedAmgSession<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ComplexField> LaggedAmgSession<T>
where
    T::Real: FromPrimitive + Sync + Send,
{
    /// New session with the default reuse policy.
    pub fn new() -> Self {
        Self::with_policy(PreconditionerReusePolicy::default())
    }

    /// New session with an explicit reuse policy.
    pub fn with_policy(policy: PreconditionerReusePolicy) -> Self {
        Self {
            controller: PreconditionerReuseController::with_policy(policy),
            cached: None,
            stats: LaggedSolveStats::default(),
        }
    }

    /// The session's reuse policy.
    pub fn policy(&self) -> PreconditionerReusePolicy {
        self.controller.policy()
    }

    /// The reuse controller driving this session's decisions.
    pub fn controller(&self) -> &PreconditionerReuseController {
        &self.controller
    }

    /// Cumulative build/reuse statistics.
    pub fn stats(&self) -> LaggedSolveStats {
        self.stats
    }

    /// Fraction of solves that paid an AMG build (setup share proxy:
    /// with reuse this tends to `1 / solves` instead of `1`).
    pub fn build_fraction(&self) -> f64 {
        if self.stats.solves == 0 {
            0.0
        } else {
            self.stats.builds as f64 / self.stats.solves as f64
        }
    }

    /// Drop the cached preconditioner; the next solve rebuilds.
    pub fn invalidate(&mut self) {
        self.cached = None;
        self.controller.invalidate();
    }

    fn build_fresh(&mut self, matrix: &CsrMatrix<T>) -> Result<(), LinearSolveError> {
        let amg_config = amg_config_for_dispatch(LinearSolverType::GmresAmg);
        let preconditioner = try_amg_preconditioner(matrix, amg_config)?;
        self.cached = Some(preconditioner);
        self.controller.record_build(Some(matrix));
        self.stats.builds += 1;
        Ok(())
    }

    /// Solve `A x = b` with GMRES+AMG, reusing the cached AMG build
    /// when the policy allows.
    ///
    /// `config.solver` must resolve to the GMRES family; the AMG
    /// preconditioner is supplied by the session regardless of the
    /// specific GMRES variant requested. Convergence is certified by
    /// the same independently recomputed true residual as the
    /// stateless facade, so a stale preconditioner can only cost
    /// iterations (or one in-call fresh retry), never accuracy.
    pub fn solve(
        &mut self,
        matrix: &CsrMatrix<T>,
        rhs: &[T],
        x0: Option<&[T]>,
        config: &LinearSolveConfig,
        assumption: LinearSystemAssumption,
    ) -> Result<LaggedSolveOutcome<T>, LinearSolveError> {
        validate_linear_inputs(matrix, rhs, x0, config)?;
        validate_amg_system(matrix, LinearSolverType::GmresAmg, assumption)?;
        let gmres_config = gmres_config_for_solve(config)?;
        let operator = matrix.spmv_plan(spmv_plan_config_for_solve(config));
        let gmres_variant = gmres_variant_for_dispatch(config.solver, matrix, config);

        let mut action = self.controller.decide(matrix);
        if action != PreconditionerAction::Reused {
            self.build_fresh(matrix)?;
        }

        let mut retried_fresh = false;
        let (x, iterations, certified_residual) = loop {
            let preconditioner = self
                .cached
                .as_ref()
                .expect("preconditioner built or cached before solve");
            let run = run_gmres_dispatch(
                &operator,
                preconditioner,
                rhs,
                x0,
                &gmres_config,
                gmres_variant,
            );
            let residual = true_relative_residual(matrix, rhs, &run.x)?;
            if residual <= config.tolerance {
                break (run.x, run.iterations, residual);
            }
            if action == PreconditionerAction::Reused && !retried_fresh {
                // One in-call retry with a fresh build: a stale
                // preconditioner must not fail a solve that a fresh
                // one would pass.
                self.build_fresh(matrix)?;
                action = PreconditionerAction::NonConvergence;
                retried_fresh = true;
                continue;
            }
            self.controller.observe_solve(action, run.iterations, false);
            return Err(LinearSolveError::NotConverged {
                iterations: run.iterations,
                residual,
            });
        };

        self.controller.observe_solve(action, iterations, true);
        if action == PreconditionerAction::Reused || retried_fresh {
            self.stats.reused_solves += 1;
        }
        self.stats.solves += 1;

        let result = LinearSolveResult {
            backward_error: true_backward_error(matrix, rhs, &x)?,
            x,
            iterations,
            residual: certified_residual,
            converged: true,
            status: SolverStatus::Converged,
            attainable_accuracy: AccuracyStatus::Attained,
            assumption,
            assumption_provenance: assumption_provenance(
                matrix,
                LinearSolverType::GmresAmg,
                assumption,
            ),
            backend: LinearSolveBackendProvenance::cpu(),
            saddle_assumptions: None,
        };
        result.validate_contract()?;
        Ok(LaggedSolveOutcome {
            result,
            preconditioner_action: action,
            retried_fresh,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::{LinearSolverType, solve_real_with_guess};

    /// 2-D Poisson Laplacian (5-point) with a scalar diagonal shift,
    /// standing in for a Helmholtz-style matrix sequence.
    fn shifted_poisson(n_side: usize, shift: f64) -> CsrMatrix<f64> {
        let n = n_side * n_side;
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for i in 0..n_side {
            for j in 0..n_side {
                let idx = i * n_side + j;
                rows[idx].push((idx, 4.0 + shift));
                if i > 0 {
                    rows[idx].push((idx - n_side, -1.0));
                }
                if i + 1 < n_side {
                    rows[idx].push((idx + n_side, -1.0));
                }
                if j > 0 {
                    rows[idx].push((idx - 1, -1.0));
                }
                if j + 1 < n_side {
                    rows[idx].push((idx + 1, -1.0));
                }
            }
        }
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptrs.push(0);
        for row in &rows {
            let mut sorted = row.clone();
            sorted.sort_by_key(|(col, _)| *col);
            for (col, value) in sorted {
                col_indices.push(col);
                values.push(value);
            }
            row_ptrs.push(col_indices.len());
        }
        CsrMatrix::from_raw_parts(n, n, row_ptrs, col_indices, values)
    }

    fn config() -> LinearSolveConfig {
        LinearSolveConfig {
            solver: LinearSolverType::GmresAmg,
            tolerance: 1e-9,
            max_iterations: 300,
            restart: 30,
            ..LinearSolveConfig::default()
        }
    }

    #[test]
    fn lagged_session_reuses_across_smooth_sequence_and_matches_fresh_solves() {
        // Ten solves with a slowly drifting shift: one build must
        // serve the whole sequence, and every solution must match
        // the stateless fresh-build facade solve.
        let mut session = LaggedAmgSession::<f64>::new();
        let mut x0 = vec![0.0; 12 * 12];
        for step in 0..10 {
            let matrix = shifted_poisson(12, 0.01 * step as f64);
            let rhs: Vec<f64> = (0..matrix.num_rows)
                .map(|i| 1.0 + (i % 7) as f64 * 0.1)
                .collect();
            let outcome = session
                .solve(
                    &matrix,
                    &rhs,
                    Some(&x0),
                    &config(),
                    LinearSystemAssumption::General,
                )
                .expect("lagged solve");
            assert!(outcome.result.residual <= 1e-9);
            if step == 0 {
                assert_eq!(
                    outcome.preconditioner_action,
                    PreconditionerAction::InitialBuild
                );
            } else {
                assert_eq!(
                    outcome.preconditioner_action,
                    PreconditionerAction::Reused,
                    "step {step} should reuse"
                );
            }
            let fresh = solve_real_with_guess(&matrix, &rhs, &x0, &config())
                .expect("stateless facade solve");
            let diff = outcome
                .result
                .x
                .iter()
                .zip(fresh.x.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let scale = fresh
                .x
                .iter()
                .map(|v| v.powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-30);
            assert!(
                diff / scale < 1e-6,
                "step {step}: rel diff {}",
                diff / scale
            );
            x0 = outcome.result.x.clone();
        }
        let stats = session.stats();
        assert_eq!(stats.builds, 1, "one AMG build for the sequence");
        assert_eq!(stats.solves, 10);
        assert_eq!(stats.reused_solves, 9);
        assert!(session.build_fraction() <= 0.15);
    }

    #[test]
    fn lagged_session_refreshes_on_pattern_change_and_value_drift() {
        let mut session = LaggedAmgSession::<f64>::with_policy(PreconditionerReusePolicy {
            max_relative_value_drift: 0.05,
            ..PreconditionerReusePolicy::default()
        });
        let rhs12: Vec<f64> = vec![1.0; 144];
        let first = session
            .solve(
                &shifted_poisson(12, 0.0),
                &rhs12,
                None,
                &config(),
                LinearSystemAssumption::General,
            )
            .expect("initial solve");
        assert_eq!(
            first.preconditioner_action,
            PreconditionerAction::InitialBuild
        );

        // Large shift: Frobenius drift far beyond 5%.
        let drifted = session
            .solve(
                &shifted_poisson(12, 3.0),
                &rhs12,
                None,
                &config(),
                LinearSystemAssumption::General,
            )
            .expect("drifted solve");
        assert_eq!(
            drifted.preconditioner_action,
            PreconditionerAction::ValueDrift
        );

        // Different grid: pattern change.
        let rhs10: Vec<f64> = vec![1.0; 100];
        let repatterned = session
            .solve(
                &shifted_poisson(10, 3.0),
                &rhs10,
                None,
                &config(),
                LinearSystemAssumption::General,
            )
            .expect("repatterned solve");
        assert_eq!(
            repatterned.preconditioner_action,
            PreconditionerAction::PatternChanged
        );
        assert_eq!(session.stats().builds, 3);
    }

    #[test]
    fn controller_arms_refresh_on_slow_iteration_creep() {
        // The measured failure mode of trailing-median spike tests:
        // iterations creep 13 -> 28 while the median follows them
        // up. The best-observed baseline must arm a refresh once
        // growth exceeds 1.5x the best (13 -> limit 20).
        let mut controller = PreconditionerReuseController::new();
        assert_eq!(
            controller.decide_state(),
            PreconditionerAction::InitialBuild
        );
        controller.record_build::<f64>(None);
        controller.observe_solve(PreconditionerAction::InitialBuild, 22, true);
        for iterations in [13usize, 16, 19] {
            assert_eq!(controller.decide_state(), PreconditionerAction::Reused);
            controller.observe_solve(PreconditionerAction::Reused, iterations, true);
        }
        controller.observe_solve(PreconditionerAction::Reused, 21, true);
        assert_eq!(
            controller.decide_state(),
            PreconditionerAction::IterationGrowth,
            "creep beyond 1.5x best (13) must arm a refresh"
        );
        controller.record_build::<f64>(None);
        assert_eq!(controller.builds(), 2);
        assert_eq!(controller.decide_state(), PreconditionerAction::Reused);
        // Non-convergence arms an immediate refresh.
        controller.observe_solve(PreconditionerAction::Reused, 300, false);
        assert_eq!(
            controller.decide_state(),
            PreconditionerAction::NonConvergence
        );
    }

    #[test]
    fn fingerprint_distinguishes_pattern_from_values() {
        let a = shifted_poisson(6, 0.0);
        let b = shifted_poisson(6, 1.0);
        let c = shifted_poisson(7, 0.0);
        assert_eq!(
            matrix_fingerprint(&a).pattern_hash,
            matrix_fingerprint(&b).pattern_hash,
            "same pattern, different values"
        );
        assert_ne!(
            matrix_fingerprint(&a).frobenius_norm,
            matrix_fingerprint(&b).frobenius_norm
        );
        assert_ne!(
            matrix_fingerprint(&a).pattern_hash,
            matrix_fingerprint(&c).pattern_hash
        );
    }
}
