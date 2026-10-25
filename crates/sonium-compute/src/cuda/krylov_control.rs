//! Prepared CUDA norm observation with monotonic Krylov termination state.

// Rust guideline compliant 2026-02-21
use super::*;

/// Prepared control kernels for explicitly resident Krylov implementations.
///
/// Preparation compiles and loads kernels and must precede graph capture.
/// Control uses caller-owned, quota-accounted `i32` storage with four entries:
/// `[status, completed_iterations, first_failure_iteration, first_failure_stage]`.
/// Reset it to `[0, 0, -1, -1]` before each solve, outside capture. Status is
/// 0 running, 1 converged, 2 breakdown, 3 nonfinite, or 4 iteration limit.
/// Terminal status is immutable until the caller explicitly resets storage.
///
/// This type owns kernel handles, not solver buffers or replay resources.
/// Every solver kernel must independently guard state before mutation; a norm
/// observation alone does not make a graph or an arbitrary backend path safe.
pub struct CudaKrylovKernels {
    stream: Arc<CudaStream>,
    norm_f32: CudaFunction,
    norm_f64: CudaFunction,
}

impl std::fmt::Debug for CudaKrylovKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaKrylovKernels")
            .finish_non_exhaustive()
    }
}

impl CudaBackend {
    /// Compile and load Krylov control kernels before capture or timing.
    ///
    /// No persistent device scratch is allocated. Control and scalar storage
    /// remain caller-owned and must be obtained through a memory pool.
    ///
    /// # Errors
    /// Returns pending backend failures or unavailable compiler/driver errors.
    pub fn try_prepare_krylov_kernels(&self) -> BackendResult<CudaKrylovKernels> {
        const OP: &str = "prepare_krylov_kernels";
        self.check_pending_error()?;
        let failure = |reason| BackendError::OperationFailed {
            operation: OP,
            reason,
        };
        let ptx =
            compile_native_ptx(None, include_str!("kernels/krylov_control.cu")).map_err(failure)?;
        let module = self
            .context()
            .load_module(ptx)
            .map_err(|error| failure(format!("{error:?}")))?;
        Ok(CudaKrylovKernels {
            stream: self.stream.clone(),
            norm_f32: module
                .load_function("sonium_krylov_check_norm_f32")
                .map_err(|error| failure(format!("{error:?}")))?,
            norm_f64: module
                .load_function("sonium_krylov_check_norm_f64")
                .map_err(|error| failure(format!("{error:?}")))?,
        })
    }

    /// Observe one resident norm and optionally complete an iteration.
    ///
    /// Accepts `f32` or `f64` norm magnitudes, including norms of complex
    /// vectors. `tolerance` is an absolute norm threshold, not its square.
    /// The reduction producing it must use a separately certified overflow
    /// policy; this kernel never squares a norm. A negative norm is breakdown;
    /// NaN or infinity is nonfinite termination. Convergence takes precedence
    /// over reaching the iteration limit on the same completed iteration.
    ///
    /// The single-thread launch performs no allocation, transfer, or
    /// synchronization and is eligible for capture after preparation. The
    /// caller must guard later update kernels using the same status record.
    /// Read control only at an intentional host observation boundary.
    ///
    /// # Errors
    /// Rejects unsupported types, invalid extents/parameters, foreign streams,
    /// pending errors, injected failures, and CUDA launch failures.
    #[allow(clippy::too_many_arguments)]
    pub fn try_krylov_check_norm<T: BufferElement>(
        &self,
        kernels: &CudaKrylovKernels,
        norms: &CudaBuffer<T>,
        norm_index: usize,
        control: &mut CudaBuffer<i32>,
        tolerance: f64,
        max_iterations: i32,
        complete_iteration: bool,
        stage: i32,
    ) -> BackendResult<()> {
        const OP: &str = "krylov_check_norm";
        let invalid = |reason: &str| BackendError::InvalidArgument {
            operation: OP,
            reason: reason.into(),
        };
        self.check_pending_error()?;
        if !tolerance.is_finite() || tolerance < 0.0 || max_iterations < 0 || stage < 0 {
            return Err(invalid(
                "invalid tolerance, iteration budget, or failure stage",
            ));
        }
        if control.len() != 4 || norm_index >= norms.len() || norm_index > u32::MAX as usize {
            return Err(invalid("invalid control length or norm index"));
        }
        fn valid<T: BufferElement>(buffer: &CudaBuffer<T>, stream: &Arc<CudaStream>) -> bool {
            buffer.raw().is_some_and(|raw| {
                buffer.len().checked_mul(std::mem::size_of::<T>()) == Some(raw.len())
                    && Arc::ptr_eq(raw.stream(), stream)
            })
        }
        if !Arc::ptr_eq(&kernels.stream, &self.stream)
            || !valid(norms, &self.stream)
            || !valid(control, &self.stream)
        {
            return Err(invalid("invalid allocation or foreign stream"));
        }
        let function = if TypeId::of::<T>() == TypeId::of::<f32>() {
            &kernels.norm_f32
        } else if TypeId::of::<T>() == TypeId::of::<f64>() {
            &kernels.norm_f64
        } else {
            return Err(BackendError::Unsupported {
                backend: "cuda",
                operation: OP,
                scalar: std::any::type_name::<T>(),
            });
        };
        self.try_custom_kernel_preflight()?;
        let index = norm_index as u32;
        let complete = i32::from(complete_iteration);
        let norm_raw = norms.raw().ok_or_else(|| invalid("missing norms"))?;
        let control_raw = control
            .raw_mut()
            .ok_or_else(|| invalid("missing control"))?;
        self.record_custom_kernel_launch();
        // SAFETY: TypeId selects the norm ABI; both buffers have checked byte
        // extents on this stream, with one thread accessing four control ints
        // and one in-bounds norm. Mutable control access prevents safe aliasing.
        unsafe {
            self.stream
                .launch_builder(function)
                .arg(norm_raw)
                .arg(&index)
                .arg(control_raw)
                .arg(&tolerance)
                .arg(&max_iterations)
                .arg(&complete)
                .arg(&stage)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|error| self.custom_kernel_error(OP, format!("{error:?}")))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryPoolConfig;

    #[test]
    fn krylov_control_terminal_states_and_capture() {
        let backend = match CudaBackend::new_default() {
            Ok(backend) => backend,
            Err(error) => {
                assert!(
                    std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                    "{error}"
                );
                eprintln!("SKIP krylov_control_terminal_states_and_capture: {error}");
                return;
            }
        };
        let pool = MemoryPool::new(backend, MemoryPoolConfig::default()).unwrap();
        let backend = pool.backend();
        let kernels = backend.try_prepare_krylov_kernels().unwrap();
        let mut norms = pool.try_alloc::<f64>(2).unwrap();
        let mut control = pool.try_alloc::<i32>(4).unwrap();
        for (norm, initial, complete, budget, expected) in [
            (0.0, [0, 0, -1, -1], false, 10, [1, 0, -1, -1]),
            (1.0, [0, 0, -1, -1], true, 10, [0, 1, -1, -1]),
            (1.0, [0, 9, -1, -1], true, 10, [4, 10, -1, -1]),
            (0.0, [0, 9, -1, -1], true, 10, [1, 10, -1, -1]),
            (1.0, [0, 0, -1, -1], false, 0, [4, 0, -1, -1]),
            (f64::NAN, [0, 0, -1, -1], true, 10, [3, 1, 1, 7]),
            (f64::INFINITY, [0, 0, -1, -1], false, 10, [3, 0, 0, 7]),
            (-1.0, [0, 0, -1, -1], true, 10, [2, 1, 1, 7]),
            (f64::MAX, [0, 0, -1, -1], false, 10, [0, 0, -1, -1]),
            (f64::MIN_POSITIVE, [0, 0, -1, -1], false, 10, [1, 0, -1, -1]),
            (0.0, [2, 3, 3, 4], true, 10, [2, 3, 3, 4]),
            (f64::NAN, [1, 3, -1, -1], true, 10, [1, 3, -1, -1]),
            (0.0, [4, 10, -1, -1], true, 10, [4, 10, -1, -1]),
        ] {
            backend
                .try_copy_h2d(&[123.0, norm], norms.raw_mut())
                .unwrap();
            backend.try_copy_h2d(&initial, control.raw_mut()).unwrap();
            backend
                .try_krylov_check_norm(
                    &kernels,
                    norms.raw(),
                    1,
                    control.raw_mut(),
                    0.5,
                    budget,
                    complete,
                    7,
                )
                .unwrap();
            let mut observed = [0; 4];
            backend.try_copy_d2h(control.raw(), &mut observed).unwrap();
            assert_eq!(observed, expected, "norm={norm:?}, initial={initial:?}");
        }
        let mut small_norm = pool.try_alloc::<f32>(1).unwrap();
        backend
            .try_copy_h2d(&[0.25f32], small_norm.raw_mut())
            .unwrap();
        backend
            .try_copy_h2d(&[0, 0, -1, -1], control.raw_mut())
            .unwrap();
        let graph = backend
            .try_capture_graph_checked(|backend| {
                backend.try_krylov_check_norm(
                    &kernels,
                    small_norm.raw(),
                    0,
                    control.raw_mut(),
                    0.5,
                    10,
                    true,
                    2,
                )
            })
            .unwrap();
        graph.launch().unwrap();
        graph.launch().unwrap();
        let mut observed = [0; 4];
        backend.try_copy_d2h(control.raw(), &mut observed).unwrap();
        assert_eq!(observed, [1, 1, -1, -1]);
        assert!(
            backend
                .try_krylov_check_norm(
                    &kernels,
                    norms.raw(),
                    2,
                    control.raw_mut(),
                    0.5,
                    10,
                    true,
                    2
                )
                .is_err()
        );
        assert!(
            backend
                .try_krylov_check_norm(
                    &kernels,
                    norms.raw(),
                    0,
                    control.raw_mut(),
                    f64::NAN,
                    10,
                    true,
                    2
                )
                .is_err()
        );
    }
}
