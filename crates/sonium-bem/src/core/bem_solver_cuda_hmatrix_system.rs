//! Resident CUDA solves for caller-assembled compressed BEM systems.
//!
//! The caller owns assembly and physical boundary conditions. This session
//! uploads that exact H-matrix, retains its operator and Krylov workspace,
//! and accepts arbitrary host right-hand sides from the same discretization.

// Rust guideline compliant 2026-10-09
use super::*;

/// Solves caller-assembled H-matrix systems with retained CUDA storage.
///
/// The compressed operator, block inverse, right-hand side, and GMRES
/// workspace remain on CUDA between solves. Host assembly, RHS generation,
/// solution download, and independent physical residual checks remain the
/// caller's responsibility.
pub struct CudaHMatrixSystemSession<'a> {
    pool: &'a MemoryPool<CudaBackend>,
    operator: Option<CudaHMatrixC64>,
    preconditioner: Option<Inverse>,
    krylov: DeviceGmresSession<'a, CudaBackend, Complex64>,
    rhs: Buffer<Complex64, CudaBackend>,
    controls: BackendKrylovConfig<f64>,
}

impl std::fmt::Debug for CudaHMatrixSystemSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaHMatrixSystemSession")
            .field("dofs", &self.rhs.len())
            .field("prepared", &self.operator.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a> CudaHMatrixSystemSession<'a> {
    /// Upload a caller-assembled compressed system and reserve its Krylov cycle.
    ///
    /// The input matrix must already represent the caller's physical boundary
    /// problem. Its spatial self-blocks must be invertible and cover every DOF.
    ///
    /// # Errors
    /// Returns admission, dimension, inverse, allocation, or CUDA upload errors.
    pub fn try_new(
        hmatrix: &HMatrix,
        pool: &'a MemoryPool<CudaBackend>,
        preconditioner: CudaHMatrixPreconditioner,
        controls: BackendKrylovConfig<f64>,
    ) -> Result<Self, BemError> {
        admit_cuda_gmres(pool.backend())?;
        if hmatrix.num_dofs == 0 {
            return Err(failed("H-matrix system must have at least one DOF"));
        }
        let inverse = inverse_blocks(hmatrix, preconditioner)?;
        let operator = hmatrix.try_to_cuda_batched(pool.clone()).map_err(failed)?;
        let device_preconditioner = Inverse(
            PersistentDeviceCsr::try_from_host_csr_ref(pool.backend(), inverse.as_host_csr_ref())
                .map_err(failed)?,
        );
        let mut krylov = DeviceGmresSession::try_new(pool, hmatrix.num_dofs).map_err(failed)?;
        krylov.try_reserve_cycle(controls.restart).map_err(failed)?;
        pool.backend()
            .try_reserve_krylov_reductions::<Complex64>(
                controls.restart.min(controls.max_iterations),
            )
            .map_err(failed)?;
        Ok(Self {
            pool,
            operator: Some(operator),
            preconditioner: Some(device_preconditioner),
            krylov,
            rhs: pool.try_alloc(hmatrix.num_dofs).map_err(failed)?,
            controls,
        })
    }

    /// Replace the frequency-dependent operator while retaining Krylov storage.
    ///
    /// Prior operator and inverse allocations are released before uploading
    /// replacements. A failed refresh leaves the session unprepared.
    ///
    /// # Errors
    /// Returns dimension, inverse, allocation, or CUDA upload errors.
    pub fn refresh_hmatrix(
        &mut self,
        hmatrix: &HMatrix,
        preconditioner: CudaHMatrixPreconditioner,
    ) -> Result<(), BemError> {
        self.operator = None;
        self.preconditioner = None;
        if hmatrix.num_dofs != self.rhs.len() {
            return Err(failed("refreshed H-matrix has a different dimension"));
        }
        let inverse = inverse_blocks(hmatrix, preconditioner)?;
        self.operator = Some(
            hmatrix
                .try_to_cuda_batched(self.pool.clone())
                .map_err(failed)?,
        );
        self.preconditioner = Some(Inverse(
            PersistentDeviceCsr::try_from_host_csr_ref(
                self.pool.backend(),
                inverse.as_host_csr_ref(),
            )
            .map_err(failed)?,
        ));
        Ok(())
    }

    /// Solve one host RHS and download the certified compressed solution.
    ///
    /// RHS transfer and solution download are included in this operation.
    /// The returned residual is recomputed against the resident compressed
    /// operator; callers may additionally check the original physical system.
    ///
    /// # Errors
    /// Rejects invalid RHS values, unavailable operator, nonconvergence,
    /// and backend or transfer failures.
    pub fn solve_host_rhs(
        &mut self,
        rhs: &[Complex64],
    ) -> Result<(Vec<Complex64>, CudaHMatrixSolveReport), BemError> {
        if rhs.len() != self.rhs.len()
            || !rhs
                .iter()
                .all(|value| value.re.is_finite() && value.im.is_finite())
        {
            return Err(failed(
                "H-matrix RHS has wrong dimension or non-finite values",
            ));
        }
        let backend = self.pool.backend();
        backend
            .try_require_no_capture("cuda_hmatrix_system_solve")
            .map_err(failed)?;
        backend
            .try_copy_h2d(rhs, self.rhs.raw_mut())
            .map_err(failed)?;
        let status = self
            .krylov
            .solve(
                self.operator
                    .as_ref()
                    .ok_or_else(|| failed("H-matrix system has no prepared operator"))?,
                self.preconditioner
                    .as_ref()
                    .ok_or_else(|| failed("H-matrix system has no prepared inverse"))?,
                self.rhs.raw(),
                DeviceInitialGuess::Zero,
                &self.controls,
                None,
            )
            .map_err(failed)?;
        if !status.converged {
            return Err(failed(format!(
                "compressed GMRES did not converge: {status:?}"
            )));
        }
        let mut solution = vec![Complex64::default(); rhs.len()];
        backend
            .try_copy_d2h(
                self.krylov
                    .solution()
                    .ok_or_else(|| failed("missing certified H-matrix iterate"))?,
                &mut solution,
            )
            .map_err(failed)?;
        Ok((
            solution,
            CudaHMatrixSolveReport {
                iterations: status.iterations,
                compressed_relative_residual: status.true_residual,
                exact_relative_residual: None,
            },
        ))
    }
}
