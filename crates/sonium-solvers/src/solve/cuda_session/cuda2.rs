//! Explicit CUDA2 execution inside the existing certified session lifecycle.

// Rust guideline compliant 2026-02-21
use super::*;
use sonium_compute::ReductionMode;
use sonium_compute::cuda::{CudaPcgPrepared, CudaResidualNorm};
use sonium_compute::gmres::cuda_resident::{CudaGmresTermination, CudaGmresWorkspace};
use std::any::TypeId;

enum Execution<'a, T: DeviceScalar> {
    Pcg(Box<CudaPcgPrepared<'a, T>>),
    Gmres(Box<CudaGmresWorkspace<T>>),
}

// Only the measured small-system regime is admitted by the public opt-in.
const MAX_CUDA2_ROWS: usize = 1024;

pub(super) struct Cuda2Execution<'a, T: DeviceScalar> {
    execution: Execution<'a, T>,
    pub(super) output: Buffer<T, CudaBackend>,
    guess: Buffer<T, CudaBackend>,
    residual: Buffer<T, CudaBackend>,
    certifier: CudaResidualNorm<T>,
}

impl<'a, T> CudaLinearSolveSession<'a, T>
where
    T: ComplexField + DeviceScalar<Real = <T as ComplexField>::Real>,
    <T as ComplexField>::Real: FromPrimitive + Sync + Send,
{
    /// Explicitly prepare CUDA2 kernels, retaining checked standard fallback.
    ///
    /// Returns true when enabled, or false when the scalar/strategy is unsupported.
    /// A false result leaves the existing standard execution selected. This is an
    /// opt-in experiment: small tested workloads can improve, while larger shapes
    /// can regress. No automatic size threshold or universal speedup is implied.
    /// At most 1024 rows are admitted: f64 identity CG, f64/c64 identity GMRES,
    /// and c64 ILU-GMRES. Other actions retain standard execution. Existing SPD,
    /// native-preconditioner and physical-residual certification remain in force.
    /// Periodic exact-residual checks retain standard execution; only interval0
    /// is admitted. CG uses device control without graph replay and owns an additional
    /// CSR copy; quota/setup costs include it.
    /// Enabling clears published output and warm-start availability.
    ///
    /// # Errors
    /// Propagates preparation, compilation, capture and quota failures. Failure
    /// keeps standard execution available but invalidates published/warm output.
    pub fn try_enable_cuda2(&mut self) -> Result<bool, LinearSolveError> {
        self.published = false;
        self.warm_start_available = false;
        let real = TypeId::of::<T>() == TypeId::of::<f64>();
        let complex = TypeId::of::<T>() == TypeId::of::<num_complex::Complex64>();
        let cg = self.config.solver == LinearSolverType::Cg;
        let admitted = (cg && real)
            || (self.config.solver == LinearSolverType::Gmres && (real || complex))
            || (self.config.solver == LinearSolverType::GmresIlu && complex);
        if !admitted
            || self.host_matrix.num_rows > MAX_CUDA2_ROWS
            || self.preconditioner.is_prepared()
            || self.config.exact_residual_check_interval != 0
        {
            self.cuda2 = None;
            return Ok(false);
        }
        if !self.numeric_ready {
            return Err(LinearSolveError::InvalidConfig(
                "complete numeric refresh before enabling CUDA2".into(),
            ));
        }
        // Re-enabling is idempotent: do not temporarily double the retained
        // workspace or fail solely because its existing quota is occupied.
        if self.cuda2.is_some() {
            return Ok(true);
        }
        let n = self.host_matrix.num_rows;
        let execution = if cg {
            let canonical = coalesced_csr(&self.host_matrix);
            let matrix = PersistentDeviceCsr::try_from_host_csr_ref(
                self.pool.backend(),
                canonical.as_host_csr_ref(),
            )
            .map_err(backend_error)?;
            Execution::Pcg(Box::new(
                CudaPcgPrepared::try_new(
                    self.pool,
                    matrix,
                    &vec![<T as DeviceScalar>::one(); n],
                    self.config.tolerance,
                    self.config.max_iterations,
                    false,
                )
                .map_err(backend_error)?,
            ))
        } else {
            Execution::Gmres(Box::new(
                CudaGmresWorkspace::try_new(
                    self.pool,
                    n,
                    self.config.restart.min(self.config.max_iterations),
                )
                .map_err(backend_error)?,
            ))
        };
        let prepared = Cuda2Execution {
            execution,
            output: self.pool.try_alloc(n).map_err(backend_error)?,
            guess: self.pool.try_alloc(n).map_err(backend_error)?,
            residual: self.pool.try_alloc(n).map_err(backend_error)?,
            certifier: CudaResidualNorm::try_new(self.pool, n).map_err(backend_error)?,
        };
        self.cuda2 = Some(prepared);
        Ok(true)
    }

    /// Return whether this session uses the explicit CUDA2 candidate.
    #[must_use]
    pub fn cuda2_enabled(&self) -> bool {
        self.cuda2.is_some()
    }

    /// Restore standard execution and release candidate storage.
    ///
    /// Published output and previous-solution availability are invalidated.
    pub fn disable_cuda2(&mut self) {
        self.published = false;
        self.warm_start_available = false;
        self.cuda2 = None;
    }
}

impl<T> Cuda2Execution<'_, T>
where
    T: ComplexField + DeviceScalar<Real = <T as ComplexField>::Real>,
    <T as ComplexField>::Real: FromPrimitive + Sync + Send,
{
    pub(super) fn refresh(&mut self, values: &[T], n: usize) -> Result<(), LinearSolveError> {
        if let Execution::Pcg(execution) = &mut self.execution {
            execution
                .try_refresh(values, &vec![<T as DeviceScalar>::one(); n])
                .map_err(backend_error)?;
        }
        Ok(())
    }

    pub(super) fn solve(
        &mut self,
        backend: &CudaBackend,
        matrix: &PersistentDeviceCsr<CudaBackend, T>,
        preconditioner: &dyn DevicePreconditioner<CudaBackend, T>,
        rhs: &CudaBuffer<T>,
        initial: DeviceInitialGuess,
        config: &LinearSolveConfig,
    ) -> Result<(usize, f64, bool), LinearSolveError> {
        let warm = initial == DeviceInitialGuess::PreviousSolution;
        if warm {
            backend
                .try_copy_d2d(self.output.raw(), self.guess.raw_mut())
                .map_err(backend_error)?;
        }
        let guess = warm.then(|| self.guess.raw());
        let (iterations, converged) = match &mut self.execution {
            Execution::Pcg(execution) => {
                execution
                    .try_reset_device(rhs, guess)
                    .map_err(backend_error)?;
                let status = execution.try_solve().map_err(backend_error)?;
                if status.status == 1 {
                    execution
                        .try_copy_solution_into(self.output.raw_mut())
                        .map_err(backend_error)?;
                }
                (status.iterations, status.status == 1)
            }
            Execution::Gmres(execution) => {
                let status = execution
                    .try_solve(
                        matrix,
                        preconditioner,
                        rhs,
                        guess,
                        self.output.raw_mut(),
                        config.max_iterations,
                        config.tolerance,
                    )
                    .map_err(backend_error)?;
                (
                    status.iterations,
                    status.termination == CudaGmresTermination::Converged,
                )
            }
        };
        if !converged {
            return Ok((iterations, f64::INFINITY, false));
        }
        // Fresh vendor action and a distinct scaled residual/norm kernel do not
        // reuse the solver recurrence. Host solves additionally certify by CPU CSR.
        matrix
            .try_apply(backend, self.output.raw(), self.residual.raw_mut())
            .map_err(backend_error)?;
        self.certifier
            .try_update(backend, rhs, self.residual.raw_mut())
            .map_err(backend_error)?;
        let mut norm = [0.0_f64];
        backend
            .try_copy_d2h(self.certifier.norm(), &mut norm)
            .map_err(backend_error)?;
        let residual = norm[0];
        let rhs_norm = backend
            .try_nrm2_with_mode(ReductionMode::Fast, rhs)
            .map_err(backend_error)?
            .to_f64()
            .unwrap_or(f64::INFINITY);
        let relative = if !residual.is_finite() || !rhs_norm.is_finite() {
            f64::INFINITY
        } else if rhs_norm == 0.0 {
            residual
        } else {
            residual / rhs_norm
        };
        Ok((
            iterations,
            relative,
            relative.is_finite()
                && rhs_norm.is_finite()
                && relative <= config.tolerance
                && (config.tolerance > 0.0 || residual == 0.0),
        ))
    }
}
