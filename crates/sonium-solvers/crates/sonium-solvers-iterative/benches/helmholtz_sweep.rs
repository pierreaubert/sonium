//! Compare restarted Krylov solves and ILUT refresh through a damped Helmholtz sweep.
//!
//! Run with `cargo bench -p sonium-solvers-iterative --bench helmholtz_sweep`.
//! Each row reports solve work and a residual from an independent CSR traversal.
//! Add `--features krylov-profiling` to measure orthogonalization and live basis
//! scalar capacity, including retained/replacement overlap. Projected matrices,
//! temporary work vectors, and allocator overhead are excluded.
//!
//! The fixture is a 16x16 finite-difference grid (N=256), not an FEM assembly:
//! the diagonal shift sweeps 0.14..0.23 against fixed damping 0.015i. The
//! material contrast jumps 1.0 -> 2.5 at step 4 while the shift is held at
//! step 3's value, so the discontinuity effect is isolated from the shift.
//! Per-method sequence totals and a subspace-retention verdict go to stderr.
//! ILUT `setup_us` charges a rejected fixed-pattern refresh its full rebuild;
//! `refresh_outcome` distinguishes `accepted` from `rejected-rebuilt`.

#![expect(
    deprecated,
    reason = "comparison includes the historical recycled method"
)]

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_solvers_core::traits::{LinearOperator, Preconditioner};
use sonium_solvers_iterative::{
    GcroDrConfig, GcroDrSubspace, GmresConfig, GmresSolution, RecycledSubspace, gmres_with_guess,
    try_gcro_dr, try_gmres_recycled,
};
use sonium_solvers_preconditioners::{IlutConfig, IlutPreconditioner};
use sonium_solvers_sparse::CsrMatrix;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

const SIDE: usize = 16;
const N: usize = SIDE * SIDE;
const RESTART: usize = 20;
const RECYCLE: usize = 5;
const TOLERANCE: f64 = 1.0e-8;

fn helmholtz(shift: f64, contrast: f64) -> CsrMatrix<Complex64> {
    let mut entries = Vec::with_capacity(5 * N);
    for row in 0..N {
        let i = row % SIDE;
        let j = row / SIDE;
        let mut stiffness = f64::from(i == 0 || i + 1 == SIDE) + f64::from(j == 0 || j + 1 == SIDE);
        for next in [
            (i > 0).then(|| row - 1),
            (i + 1 < SIDE).then_some(row + 1),
            (j > 0).then(|| row - SIDE),
            (j + 1 < SIDE).then_some(row + SIDE),
        ]
        .into_iter()
        .flatten()
        {
            // Contrast material occupies the left half: an edge takes the
            // contrast weight when its midpoint column lies left of center.
            // The midpoint test is symmetric in (row, next), keeping the
            // stiffness part symmetric.
            let weight = if i + next % SIDE < SIDE {
                contrast
            } else {
                1.0
            };
            stiffness += weight;
            entries.push((row, next, Complex64::new(-weight, 0.0)));
        }
        entries.push((row, row, Complex64::new(stiffness - shift, 0.015)));
    }
    CsrMatrix::from_triplets(N, N, entries)
}

struct TimedOperator<'a> {
    matrix: &'a CsrMatrix<Complex64>,
    calls: AtomicUsize,
    time: AtomicU64,
}

impl LinearOperator<Complex64> for TimedOperator<'_> {
    fn num_rows(&self) -> usize {
        self.matrix.num_rows
    }
    fn num_cols(&self) -> usize {
        self.matrix.num_cols
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        let start = Instant::now();
        self.matrix.apply_into(x, y);
        self.calls.fetch_add(1, Relaxed);
        self.time
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.matrix.apply_transpose_into(x, y);
    }
}

struct TimedFactor<'a> {
    factor: &'a IlutPreconditioner<Complex64>,
    time: AtomicU64,
}

impl Preconditioner<Complex64> for TimedFactor<'_> {
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        let start = Instant::now();
        self.factor.apply_into(x, y);
        self.time
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn verify(
    matrix: &CsrMatrix<Complex64>,
    rhs: &[Complex64],
    result: &GmresSolution<Complex64>,
) -> f64 {
    let squared_residual: f64 = matrix
        .row_ptrs
        .windows(2)
        .zip(rhs)
        .map(|(range, b)| {
            let ax: Complex64 = (range[0]..range[1])
                .map(|i| matrix.values[i] * result.x[matrix.col_indices[i]])
                .sum();
            (*b - ax).norm_sqr()
        })
        .sum();
    let rhs_norm = rhs.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    let relative = squared_residual.sqrt() / rhs_norm;
    assert!((relative - result.residual).abs() < 1.0e-12);
    assert_eq!(result.converged, relative <= TOLERANCE);
    relative
}

#[allow(
    deprecated,
    reason = "comparison includes the historical recycled method"
)]
fn main() {
    let config = GmresConfig {
        max_iterations: 100,
        restart: RESTART,
        tolerance: TOLERANCE,
        ..GmresConfig::default()
    };
    let rhs: Vec<_> = (0..N)
        .map(|i| Complex64::new(if i == N / 2 + SIDE / 2 { 1.0 } else { 0.0 }, 0.0))
        .collect();
    let mut previous_x = None;
    let mut recycled = RecycledSubspace::new(RECYCLE);
    let mut recycled_reset = RecycledSubspace::new(RECYCLE);
    let mut gcro = GcroDrSubspace::new(RECYCLE);
    let mut gcro_reset = GcroDrSubspace::new(RECYCLE);
    let mut previous_matrix = None;
    let mut factors: [Option<IlutPreconditioner<Complex64>>; 2] = [None, None];
    // (method, setup+solve ms, matvecs, non-converged steps, recycle_setup ms, recycle_update ms, recycle_updates)
    let mut totals: Vec<(String, f64, usize, usize, f64, f64, usize)> = Vec::new();
    println!(
        "step,shift,contrast,method,setup_us,solve_us,matvec_us,matvecs,iterations,restarts,dot_reductions,basis_budget_bytes,basis_traffic_bytes,orthogonalization_us,recycle_setup_us,recycle_update_us,recycle_updates,peak_basis_capacity_bytes,preconditioner_us,factor_bytes,pivots,refresh_outcome,converged,true_residual"
    );
    // Step 4 repeats step 3's shift: only the contrast changes there.
    for (step, shift) in [0.14, 0.155, 0.17, 0.185, 0.185, 0.20, 0.215, 0.23]
        .into_iter()
        .enumerate()
    {
        let contrast = if step < 4 { 1.0 } else { 2.5 };
        let matrix = helmholtz(shift, contrast);
        let mut report = |method: &str,
                          factor: Option<&IlutPreconditioner<Complex64>>,
                          setup: Duration,
                          vectors: usize,
                          refresh: &str| {
            let operator = TimedOperator {
                matrix: &matrix,
                calls: AtomicUsize::new(0),
                time: AtomicU64::new(0),
            };
            let start = Instant::now();
            let mut preconditioner_time = Duration::ZERO;
            let solve = || match method {
                "cold" => gmres_with_guess(&operator, &rhs, None, &config),
                "previous-solution" => {
                    gmres_with_guess(&operator, &rhs, previous_x.as_deref(), &config)
                }
                "recycled" => try_gmres_recycled(&operator, &rhs, None, &mut recycled, &config)
                    .expect("recycled solve"),
                "recycled-reset" => {
                    if step == 4 {
                        recycled_reset.reset();
                    }
                    try_gmres_recycled(&operator, &rhs, None, &mut recycled_reset, &config)
                        .expect("recycled reset solve")
                }
                "gcro-dr" => try_gcro_dr(
                    &operator,
                    &rhs,
                    None,
                    &mut gcro,
                    &GcroDrConfig::from_gmres(&config),
                )
                .expect("GCRO-DR solve"),
                "gcro-dr-reset" => {
                    if step == 4 {
                        gcro_reset.reset();
                    }
                    try_gcro_dr(
                        &operator,
                        &rhs,
                        None,
                        &mut gcro_reset,
                        &GcroDrConfig::from_gmres(&config),
                    )
                    .expect("GCRO-DR reset solve")
                }
                _ => {
                    let precond = TimedFactor {
                        factor: factor.expect("ILUT arm"),
                        time: AtomicU64::new(0),
                    };
                    let result = sonium_solvers_iterative::try_gmres_preconditioned(
                        &operator, &precond, &rhs, &config,
                    )
                    .expect("ILUT solve");
                    preconditioner_time = Duration::from_nanos(precond.time.load(Relaxed));
                    result
                }
            };
            #[cfg(feature = "krylov-profiling")]
            let (result, profile) = sonium_solvers_iterative::profile_krylov(solve);
            #[cfg(not(feature = "krylov-profiling"))]
            let result = {
                let mut solve = solve;
                solve()
            };
            let elapsed = start.elapsed();
            #[cfg(feature = "krylov-profiling")]
            let (
                orthogonalization_us,
                recycle_setup_us,
                recycle_update_us,
                recycle_updates_str,
                peak_basis_capacity_bytes,
                rec_setup_ms,
                rec_update_ms,
                rec_updates,
            ) = (
                format!("{:.3}", profile.orthogonalization.as_secs_f64() * 1.0e6),
                format!("{:.3}", profile.recycle_setup.as_secs_f64() * 1.0e6),
                format!("{:.3}", profile.recycle_update.as_secs_f64() * 1.0e6),
                profile.recycle_updates.to_string(),
                profile.peak_basis_bytes.to_string(),
                profile.recycle_setup.as_secs_f64() * 1.0e3,
                profile.recycle_update.as_secs_f64() * 1.0e3,
                profile.recycle_updates,
            );
            #[cfg(not(feature = "krylov-profiling"))]
            let (
                orthogonalization_us,
                recycle_setup_us,
                recycle_update_us,
                recycle_updates_str,
                peak_basis_capacity_bytes,
                rec_setup_ms,
                rec_update_ms,
                rec_updates,
            ) = ("", "", "", "", "", 0.0, 0.0, 0usize);
            let residual = verify(&matrix, &rhs, &result);
            let (storage, pivots) = factor.map_or((0, 0), |value| {
                let diagnostics = value.diagnostics();
                (
                    diagnostics.estimated_storage_bytes,
                    diagnostics.regularized_pivots,
                )
            });
            println!(
                "{step},{shift},{contrast},{method},{:.3},{:.3},{:.3},{},{},{},{},{},{},{orthogonalization_us},{recycle_setup_us},{recycle_update_us},{recycle_updates_str},{peak_basis_capacity_bytes},{:.3},{storage},{pivots},{refresh},{},{residual:.3e}",
                setup.as_secs_f64() * 1.0e6,
                elapsed.as_secs_f64() * 1.0e6,
                Duration::from_nanos(operator.time.load(Relaxed)).as_secs_f64() * 1.0e6,
                operator.calls.load(Relaxed),
                result.iterations,
                result.restarts,
                result.op_counts.dot_reductions,
                vectors * N * size_of::<Complex64>(),
                result.op_counts.basis_bytes_touched,
                preconditioner_time.as_secs_f64() * 1.0e6,
                result.converged
            );
            let index = totals
                .iter()
                .position(|(name, ..)| name == method)
                .unwrap_or_else(|| {
                    totals.push((method.to_string(), 0.0, 0, 0, 0.0, 0.0, 0));
                    totals.len() - 1
                });
            totals[index].1 += (setup + elapsed).as_secs_f64() * 1.0e3;
            totals[index].2 += operator.calls.load(Relaxed);
            totals[index].3 += usize::from(!result.converged);
            totals[index].4 += rec_setup_ms;
            totals[index].5 += rec_update_ms;
            totals[index].6 += rec_updates;
            if method == "previous-solution" {
                previous_x = result.converged.then_some(result.x);
            }
        };
        for (method, vectors) in [
            ("cold", RESTART + 1),
            ("previous-solution", RESTART + 1),
            ("recycled", RESTART + 1 + RECYCLE),
            ("recycled-reset", RESTART + 1 + RECYCLE),
            ("gcro-dr", RESTART + 1 + 2 * RECYCLE),
            ("gcro-dr-reset", RESTART + 1 + 2 * RECYCLE),
        ] {
            report(method, None, Duration::ZERO, vectors, "-");
        }
        for (index, (drop, fill, fresh_name, reuse_name)) in [
            (1.0e-3, 2, "fresh-ilut-2", "refresh-ilut-2"),
            (1.0e-4, 4, "fresh-ilut-4", "refresh-ilut-4"),
        ]
        .into_iter()
        .enumerate()
        {
            let ilut = IlutConfig::new(drop, fill, 1.0e-12);
            let start = Instant::now();
            let fresh =
                IlutPreconditioner::try_from_csr_with_config(&matrix, &ilut).expect("fresh ILUT");
            report(
                fresh_name,
                Some(&fresh),
                start.elapsed(),
                RESTART + 1,
                "fresh",
            );
            let start = Instant::now();
            let outcome = match (&previous_matrix, &mut factors[index]) {
                (Some(previous), Some(factor)) => {
                    match factor.try_refactor_fixed_pattern(previous, &matrix, &ilut) {
                        Ok(()) => "accepted",
                        Err(_) => {
                            *factor = IlutPreconditioner::try_from_csr_with_config(&matrix, &ilut)
                                .expect("ILUT rebuild");
                            "rejected-rebuilt"
                        }
                    }
                }
                _ => {
                    factors[index] = Some(
                        IlutPreconditioner::try_from_csr_with_config(&matrix, &ilut)
                            .expect("initial ILUT"),
                    );
                    "initial"
                }
            };
            report(
                reuse_name,
                factors[index].as_ref(),
                start.elapsed(),
                RESTART + 1,
                outcome,
            );
        }
        previous_matrix = Some(matrix);
    }
    eprintln!(
        "method,total_setup_solve_ms,total_matvecs,non_converged_steps,recycle_setup_ms,recycle_update_ms,recycle_updates"
    );
    for (method, ms, matvecs, failed, r_setup, r_update, r_updates) in &totals {
        eprintln!("{method},{ms:.3},{matvecs},{failed},{r_setup:.3},{r_update:.3},{r_updates}");
    }
    // Retain a stale subspace only while verified time-to-tolerance improves:
    // a recycled arm must converge at every step and beat both cold and
    // previous-solution totals (setup charged) to justify retention.
    let total = |name: &str| totals.iter().find(|(m, ..)| m == name);
    if let (Some((_, cold_ms, _, cold_failed, ..)), Some((_, prev_ms, _, _, ..))) =
        (total("cold"), total("previous-solution"))
    {
        for name in ["recycled", "recycled-reset", "gcro-dr", "gcro-dr-reset"] {
            if let Some((_, ms, _, failed, r_setup, r_update, _)) = total(name) {
                let justified = *failed == 0 && *cold_failed == 0 && ms < cold_ms && ms < prev_ms;
                let recycle_share = if *ms > 0.0 {
                    100.0 * (r_setup + r_update) / ms
                } else {
                    0.0
                };
                eprintln!(
                    "verdict: {name} retention justified={justified} \
                     (total {ms:.1} ms vs cold {cold_ms:.1} ms, previous-solution {prev_ms:.1} ms; \
                     recycle setup+update {:.1} ms = {recycle_share:.1}%; non-converged steps {failed})",
                    r_setup + r_update
                );
            }
        }
    }
}
