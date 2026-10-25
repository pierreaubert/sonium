//! Explicit prepared CUDA FGMRES with device CGS2 and small-matrix control.
//!
//! This experimental workspace supports f64/c64 and a fixed restart capacity.
//! Both projection passes, normalization, Givens rotations, and the triangular
//! solve stay on device. One two-integer observation follows each Arnoldi step;
//! no coefficients or Hessenberg entries are read by the host. The complete
//! flexible preconditioned basis is retained for changing preconditioners.
//!
//! Operator/preconditioner execution remains the caller's native-residency
//! responsibility. This workspace does not capture arbitrary actions or change
//! their capability claims. Host callbacks must use the existing generic path.

// Rust guideline compliant 2026-02-21
use crate::cuda::{CudaBackend, CudaBuffer};
use crate::pool::Buffer;
use crate::{
    Backend, BackendError, BackendResult, BufferElement, DeviceBufferLike, DeviceOperator,
    DevicePreconditioner, DeviceScalar, MemoryPool,
};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use num_complex::Complex64;
use std::any::TypeId;
use std::sync::Arc;

const OP: &str = "cuda_resident_gmres";
const BLOCK: u32 = 256;

/// Certified termination reason for prepared CUDA GMRES.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGmresTermination {
    /// A freshly recomputed operator residual met the requested tolerance.
    Converged,
    /// The total iteration budget was exhausted.
    MaxIterations,
    /// Arnoldi or the triangular solve broke down before certification.
    Breakdown,
    /// A norm or recurrence became nonfinite.
    Nonfinite,
}

/// Prepared GMRES outcome with a freshly recomputed operator residual.
#[derive(Debug, Clone)]
pub struct CudaGmresStatus {
    /// Number of completed Arnoldi steps across all restarts.
    pub iterations: usize,
    /// Final independently reapplied operator residual, relative to RHS norm.
    ///
    /// Zero RHS uses the absolute residual norm instead. This is independent
    /// of the Arnoldi recurrence, but not a separate CPU/reference verifier.
    pub true_relative_residual: f64,
    /// Certified termination reason.
    pub termination: CudaGmresTermination,
}

struct Kernels {
    reset: CudaFunction,
    residual: CudaFunction,
    norm: CudaFunction,
    observe: CudaFunction,
    initialize: CudaFunction,
    project: CudaFunction,
    update: CudaFunction,
    rotate: CudaFunction,
    normalize: CudaFunction,
    backsolve: CudaFunction,
    combine: CudaFunction,
}

/// Quota-accounted restart storage for explicit CUDA GMRES experiments.
///
/// Preparation fixes dimension, scalar type, restart capacity, and stream.
/// Warm solves allocate no workspace device buffers. Numeric/operator changes
/// are accepted through fresh actions on each call; there are no hidden cached
/// matrix descriptors or captured dependencies to invalidate. All solver state
/// is reset for every solve, including after an error or a previous zero RHS.
/// f32/c32 and other types return `Unsupported` before allocation.
///
/// Norms use max-rescaled double accumulation. Projection sums use ordinary
/// double arithmetic and report nonfinite recurrence rather than hiding it.
/// The caller must certify the returned solution independently before promotion.
pub struct CudaGmresWorkspace<T: DeviceScalar> {
    pool: MemoryPool<CudaBackend>,
    n: u32,
    restart: u32,
    kernels: Kernels,
    v: Buffer<T, CudaBackend>,
    z: Buffer<T, CudaBackend>,
    w: Buffer<T, CudaBackend>,
    basis: Buffer<T, CudaBackend>,
    saved_z: Buffer<T, CudaBackend>,
    coefficients: Buffer<T, CudaBackend>,
    h: Buffer<T, CudaBackend>,
    cs: Buffer<f64, CudaBackend>,
    sn: Buffer<T, CudaBackend>,
    g: Buffer<T, CudaBackend>,
    y: Buffer<T, CudaBackend>,
    norms: Buffer<f64, CudaBackend>,
    control: Buffer<i32, CudaBackend>,
    cycle: Buffer<i32, CudaBackend>,
}

impl<T: DeviceScalar> std::fmt::Debug for CudaGmresWorkspace<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGmresWorkspace")
            .field("dimension", &self.n)
            .field("restart", &self.restart)
            .finish_non_exhaustive()
    }
}

fn invalid(reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument {
        operation: OP,
        reason: reason.into(),
    }
}
fn failed(reason: impl std::fmt::Debug) -> BackendError {
    BackendError::OperationFailed {
        operation: OP,
        reason: format!("{reason:?}"),
    }
}
fn raw<T: BufferElement>(buffer: &CudaBuffer<T>) -> &CudaSlice<u8> {
    buffer.raw().expect("validated nonempty CUDA allocation")
}
fn raw_mut<T: BufferElement>(buffer: &mut CudaBuffer<T>) -> &mut CudaSlice<u8> {
    buffer
        .raw_mut()
        .expect("validated nonempty CUDA allocation")
}
fn vectors(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(BLOCK), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn blocks(count: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn single() -> LaunchConfig {
    LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    }
}

macro_rules! launch {
    ($backend:expr, $kernel:expr, $config:expr $(, $arg:expr)* $(,)?) => {{
        $backend.try_custom_kernel_preflight()?;
        $backend.record_custom_kernel_launch();
        // SAFETY: Prepared private buffers have checked extents, scalar ABI,
        // stream identity, and disjoint mutable ownership. External buffers are
        // admitted at the solve boundary. Every kernel uses in-bounds indices,
        // and reductions synchronize only within their single owning CTA.
        unsafe { $backend.stream().launch_builder($kernel)$(.arg($arg))*
            .launch($config).map_err(|error| $backend.custom_kernel_error(OP, format!("{error:?}")))?; }
    }};
}

impl<T: DeviceScalar> CudaGmresWorkspace<T> {
    /// Allocate a fixed restart window and compile its native kernels.
    ///
    /// `restart` is independent of the total iteration budget passed to solve.
    /// Preparation is forbidden during capture. No SDK beyond existing NVRTC
    /// dynamic loading is required. The restart matrix uses checked u32 indexing.
    ///
    /// # Errors
    /// Rejects unsupported types, zero/overflowing shapes, active capture,
    /// pending backend errors, quota exhaustion, or JIT/driver failures.
    pub fn try_new(
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        restart: usize,
    ) -> BackendResult<Self> {
        let suffix = if TypeId::of::<T>() == TypeId::of::<f64>() {
            "f64"
        } else if TypeId::of::<T>() == TypeId::of::<Complex64>() {
            "c64"
        } else {
            return Err(BackendError::Unsupported {
                backend: "cuda",
                operation: OP,
                scalar: std::any::type_name::<T>(),
            });
        };
        if n == 0 || n > i32::MAX as usize || restart == 0 || restart >= i32::MAX as usize {
            return Err(invalid(
                "nonzero dimension and restart must fit positive i32",
            ));
        }
        let basis_len = n
            .checked_mul(restart + 1)
            .ok_or_else(|| invalid("basis size overflow"))?;
        let z_len = n
            .checked_mul(restart)
            .ok_or_else(|| invalid("preconditioned basis size overflow"))?;
        let h_len = restart
            .checked_mul(restart + 1)
            .filter(|&length| length <= u32::MAX as usize)
            .ok_or_else(|| invalid("Hessenberg indexing exceeds u32"))?;
        let backend = pool.backend();
        backend.check_pending_error()?;
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid("prepare GMRES before graph capture"));
        }
        let ptx = crate::backend::catch_backend_panic(OP, || {
            compile_ptx(include_str!("kernels/gmres_resident.cu"))
        })?
        .map_err(failed)?;
        let module = backend.context().load_module(ptx).map_err(failed)?;
        let load = |name| {
            module
                .load_function(&format!("gmres_{name}_{suffix}"))
                .map_err(failed)
        };
        let kernels = Kernels {
            reset: load("reset")?,
            residual: load("residual")?,
            norm: load("norm")?,
            observe: load("observe")?,
            initialize: load("initialize")?,
            project: load("project")?,
            update: load("update")?,
            rotate: load("rotate")?,
            normalize: load("normalize")?,
            backsolve: load("backsolve")?,
            combine: load("combine")?,
        };
        Ok(Self {
            pool: pool.clone(),
            n: n as u32,
            restart: restart as u32,
            kernels,
            v: pool.try_alloc(n)?,
            z: pool.try_alloc(n)?,
            w: pool.try_alloc(n)?,
            basis: pool.try_alloc(basis_len)?,
            saved_z: pool.try_alloc(z_len)?,
            coefficients: pool.try_alloc(restart)?,
            h: pool.try_alloc(h_len)?,
            cs: pool.try_alloc(restart)?,
            sn: pool.try_alloc(restart)?,
            g: pool.try_alloc(restart + 1)?,
            y: pool.try_alloc(restart)?,
            norms: pool.try_alloc(2)?,
            control: pool.try_alloc(4)?,
            cycle: pool.try_alloc(2)?,
        })
    }

    /// Return the fixed dimension and restart capacity.
    pub fn shape(&self) -> (usize, usize) {
        (self.n as usize, self.restart as usize)
    }

    /// Solve with device CGS2 and true-residual certification at restart boundaries.
    ///
    /// This is right-preconditioned flexible GMRES: each action's actual result
    /// is retained, so fixed or variable preconditioners are valid. `max_iterations`
    /// counts all Arnoldi steps across restarts; it never changes restart capacity.
    /// `None` starts from zero, including when output contains NaNs from an earlier
    /// failed solve. Zero RHS uses an absolute norm stopping rule. No observer or
    /// cancellation callback is accepted; use the generic path when one is required.
    ///
    /// # Errors
    /// Rejects invalid controls, dimensions, foreign streams, or capture. Returns
    /// operator/preconditioner/backend failures without publishing a successful
    /// status. Numerical breakdown/nonfinite arithmetic returns an explicit status.
    pub fn try_solve<A, P>(
        &mut self,
        a: &A,
        preconditioner: &P,
        b: &CudaBuffer<T>,
        x0: Option<&CudaBuffer<T>>,
        out: &mut CudaBuffer<T>,
        max_iterations: usize,
        tolerance: f64,
    ) -> BackendResult<CudaGmresStatus>
    where
        A: DeviceOperator<CudaBackend, T> + ?Sized,
        P: DevicePreconditioner<CudaBackend, T> + ?Sized,
    {
        if max_iterations > i32::MAX as usize || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(invalid(
                "finite nonnegative tolerance and i32 iteration budget required",
            ));
        }
        let pool = self.pool.clone();
        let backend = pool.backend();
        backend.check_pending_error()?;
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(
                "host-observed GMRES solve cannot run inside capture",
            ));
        }
        if a.n() != self.n as usize {
            return Err(invalid("operator dimension changed"));
        }
        for buffer in [Some(b), Some(&*out), x0].into_iter().flatten() {
            if buffer.len() != self.n as usize
                || buffer.len().checked_mul(std::mem::size_of::<T>())
                    != buffer.raw().map(CudaSlice::len)
                || !buffer
                    .raw()
                    .is_some_and(|slice| Arc::ptr_eq(slice.stream(), backend.stream()))
            {
                return Err(invalid("invalid buffer extent or foreign CUDA stream"));
            }
        }
        let n = self.n;
        let ld = self.restart + 1;
        let budget = max_iterations as i32;
        let zero = i32::from(x0.is_none());
        launch!(
            backend,
            &self.kernels.reset,
            vectors(n),
            &n,
            raw_mut(out),
            raw_mut(self.control.raw_mut()),
            raw_mut(self.cycle.raw_mut()),
            &zero
        );
        if let Some(initial) = x0 {
            backend.try_copy_d2d(initial, out)?;
        }
        a.try_apply(backend, out, self.w.raw_mut())?;
        launch!(
            backend,
            &self.kernels.residual,
            vectors(n),
            &n,
            raw(b),
            raw_mut(self.w.raw_mut())
        );
        let rhs_slot = 0u32;
        let residual_slot = 1u32;
        launch!(
            backend,
            &self.kernels.norm,
            blocks(1),
            &n,
            raw(b),
            raw_mut(self.norms.raw_mut()),
            &rhs_slot
        );
        launch!(
            backend,
            &self.kernels.norm,
            blocks(1),
            &n,
            raw(self.w.raw()),
            raw_mut(self.norms.raw_mut()),
            &residual_slot
        );
        let initial = 1i32;
        launch!(
            backend,
            &self.kernels.observe,
            single(),
            raw(self.norms.raw()),
            raw_mut(self.g.raw_mut()),
            raw_mut(self.control.raw_mut()),
            raw_mut(self.cycle.raw_mut()),
            &tolerance,
            &budget,
            &initial
        );
        let mut control = [0i32; 4];
        backend.try_copy_d2h(self.control.raw(), &mut control)?;
        while control[0] == 0 {
            launch!(
                backend,
                &self.kernels.initialize,
                vectors(n),
                &n,
                raw(self.w.raw()),
                raw_mut(self.v.raw_mut()),
                raw_mut(self.basis.raw_mut()),
                raw(self.norms.raw()),
                raw(self.control.raw())
            );
            let mut active = 0u32;
            for j in 0..self.restart {
                preconditioner.try_apply(backend, self.v.raw(), self.z.raw_mut())?;
                a.try_apply(backend, self.z.raw(), self.w.raw_mut())?;
                for pass in 0..2i32 {
                    launch!(
                        backend,
                        &self.kernels.project,
                        blocks(j + 1),
                        &n,
                        &j,
                        &ld,
                        raw(self.basis.raw()),
                        raw(self.w.raw()),
                        raw_mut(self.coefficients.raw_mut()),
                        raw_mut(self.h.raw_mut()),
                        raw(self.control.raw()),
                        raw(self.cycle.raw()),
                        &pass
                    );
                    launch!(
                        backend,
                        &self.kernels.update,
                        vectors(n),
                        &n,
                        &j,
                        raw(self.basis.raw()),
                        raw(self.coefficients.raw()),
                        raw_mut(self.w.raw_mut()),
                        raw(self.z.raw()),
                        raw_mut(self.saved_z.raw_mut()),
                        raw(self.control.raw()),
                        raw(self.cycle.raw()),
                        &pass
                    );
                }
                launch!(
                    backend,
                    &self.kernels.norm,
                    blocks(1),
                    &n,
                    raw(self.w.raw()),
                    raw_mut(self.norms.raw_mut()),
                    &residual_slot
                );
                launch!(
                    backend,
                    &self.kernels.rotate,
                    single(),
                    &j,
                    &ld,
                    raw_mut(self.h.raw_mut()),
                    raw_mut(self.cs.raw_mut()),
                    raw_mut(self.sn.raw_mut()),
                    raw_mut(self.g.raw_mut()),
                    raw(self.norms.raw()),
                    raw_mut(self.control.raw_mut()),
                    raw_mut(self.cycle.raw_mut()),
                    &tolerance,
                    &budget
                );
                launch!(
                    backend,
                    &self.kernels.normalize,
                    vectors(n),
                    &n,
                    &j,
                    raw(self.w.raw()),
                    raw_mut(self.v.raw_mut()),
                    raw_mut(self.basis.raw_mut()),
                    raw(self.norms.raw()),
                    raw(self.control.raw()),
                    raw(self.cycle.raw())
                );
                let mut observation = [0i32; 2];
                backend.try_copy_d2h(self.cycle.raw(), &mut observation)?;
                active = j + 1;
                if observation[0] != 0 {
                    break;
                }
            }
            launch!(
                backend,
                &self.kernels.backsolve,
                single(),
                &active,
                &ld,
                raw(self.h.raw()),
                raw(self.g.raw()),
                raw_mut(self.y.raw_mut()),
                raw_mut(self.control.raw_mut()),
                raw_mut(self.cycle.raw_mut())
            );
            launch!(
                backend,
                &self.kernels.combine,
                vectors(n),
                &n,
                &active,
                raw(self.saved_z.raw()),
                raw(self.y.raw()),
                raw_mut(out),
                raw(self.control.raw())
            );
            a.try_apply(backend, out, self.w.raw_mut())?;
            launch!(
                backend,
                &self.kernels.residual,
                vectors(n),
                &n,
                raw(b),
                raw_mut(self.w.raw_mut())
            );
            launch!(
                backend,
                &self.kernels.norm,
                blocks(1),
                &n,
                raw(self.w.raw()),
                raw_mut(self.norms.raw_mut()),
                &residual_slot
            );
            let initial = 0i32;
            launch!(
                backend,
                &self.kernels.observe,
                single(),
                raw(self.norms.raw()),
                raw_mut(self.g.raw_mut()),
                raw_mut(self.control.raw_mut()),
                raw_mut(self.cycle.raw_mut()),
                &tolerance,
                &budget,
                &initial
            );
            backend.try_copy_d2h(self.control.raw(), &mut control)?;
        }
        let mut norms = [0.0f64; 2];
        backend.try_copy_d2h(self.norms.raw(), &mut norms)?;
        let scale = if norms[0] == 0.0 { 1.0 } else { norms[0] };
        let termination = match control[0] {
            1 => CudaGmresTermination::Converged,
            4 => CudaGmresTermination::MaxIterations,
            2 => CudaGmresTermination::Breakdown,
            _ => CudaGmresTermination::Nonfinite,
        };
        Ok(CudaGmresStatus {
            iterations: control[1] as usize,
            true_relative_residual: norms[1] / scale,
            termination,
        })
    }
}

#[cfg(test)]
#[path = "gmres_resident_tests.rs"]
mod tests;
