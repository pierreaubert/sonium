//! Explicit prepared real Jacobi PCG with resident scalars and guarded replay.
//!
//! The candidate retains cuSPARSE SpMV and standard PCG recurrences. A replay
//! covers only custom phases after ordinary cuSPARSE SpMV submission; only
//! the four-word control record is observed by the
//! host. Dot accumulation is f64 for both supported vector types. Euclidean norms
//! use scaled sum-of-squares reductions; unrepresentable dot products terminate instead
//! of silently reporting convergence. This is an opt-in experiment, not dispatch.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::operator::PersistentDeviceCsr;

/// Termination from the prepared PCG candidate.
#[derive(Clone, Debug)]
pub struct CudaPcgOutcome {
    /// Shared control status: converged=1, breakdown=2, nonfinite=3, limit=4.
    pub status: i32,
    /// Number of completed iterate/residual updates.
    pub iterations: usize,
    /// Recurrence residual norm; independently certify before accepting a solve.
    pub residual_norm: f64,
    /// Right-hand-side norm, with zero RHS using an absolute stopping rule.
    pub rhs_norm: f64,
    /// First failure iteration and stage, or -1 for successful/limited solves.
    pub first_failure: [i32; 2],
}

struct Kernels {
    vectors: CudaFunction,
    dot: CudaFunction,
    direction: CudaFunction,
    finalize: CudaFunction,
}

// Raw addresses never escape this owner or its private captured graph. Buffer
// event guards are acquired/dropped on the ordinary backend stream beforehand;
// capture receives only values, so cudarc cannot add cross-stream dependencies.
struct GraphPointers {
    b: u64,
    x: u64,
    r: u64,
    z: u64,
    p: u64,
    q: u64,
    inverse: u64,
    partial: u64,
    scalars: u64,
    control: u64,
}

/// Prepared CUDA PCG iteration for a fixed real SPD matrix and diagonal action.
///
/// The caller admits a symmetric positive-definite physical operator. Positive,
/// finite inverse diagonal entries are checked at preparation/refresh; curvature
/// is checked on device at every iteration. Complex and custom scalar types are
/// explicitly rejected. All new device scratch uses the supplied pool.
///
/// This owns its matrix, RHS, solution and scratch. Graphs are private, dropped
/// before their referenced storage, and replay requires mutable access. New RHS
/// and guesses reset all solver state; numeric refresh drops and rebuilds replay.
/// Capture uses an unexposed preparation stream and raw private-buffer addresses.
/// Vendor SpMV remains outside the graph on the ordinary backend stream, which
/// also runs replay and uploads; unrelated safe pool submissions cannot be captured.
/// Dot accumulation is widened for f32 and must be labeled separately in timing.
pub struct CudaPcgPrepared<'a, T: DeviceScalar> {
    // Drop graph before every dependency. Never export it independently.
    graph: Option<CudaGraphReplay>,
    matrix: PersistentDeviceCsr<CudaBackend, T>,
    pool: &'a MemoryPool<CudaBackend>,
    kernels: Kernels,
    b: Buffer<T, CudaBackend>,
    x: Buffer<T, CudaBackend>,
    r: Buffer<T, CudaBackend>,
    z: Buffer<T, CudaBackend>,
    p: Buffer<T, CudaBackend>,
    q: Buffer<T, CudaBackend>,
    inverse: Buffer<T, CudaBackend>,
    partial: Buffer<f64, CudaBackend>,
    scalars: Buffer<f64, CudaBackend>,
    control: Buffer<i32, CudaBackend>,
    tolerance: f64,
    maximum: i32,
    replay: bool,
    numeric_ready: bool,
    reset_ready: bool,
    solution_available: bool,
}

impl<T: DeviceScalar> std::fmt::Debug for CudaPcgPrepared<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaPcgPrepared")
            .field("dimension", &self.matrix.n())
            .field("replay", &self.replay)
            .field("numeric_ready", &self.numeric_ready)
            .finish_non_exhaustive()
    }
}

fn invalid(reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument {
        operation: "cuda_pcg_prepared",
        reason: reason.into(),
    }
}

impl<'a, T: DeviceScalar> CudaPcgPrepared<'a, T> {
    /// Allocate and prepare a fixed real Jacobi PCG execution.
    ///
    /// `inverse` contains the positive inverse diagonal (ones admit identity).
    /// `replay=false` runs the same fused/device-scalar arithmetic without graphs,
    /// allowing an isolated graph-replay comparison. Preparation includes vendor
    /// preprocessing and optional private custom-segment graph construction, never
    /// timed as warm solve. Vendor SpMV is submitted separately on every iteration;
    /// it is not captured or rebound to the unexposed preparation stream.
    ///
    /// # Errors
    /// Rejects unsupported types, shape/stream mismatch, invalid controls or
    /// inverse entries, and propagates pool, compiler, vendor and capture errors.
    pub fn try_new(
        pool: &'a MemoryPool<CudaBackend>,
        matrix: PersistentDeviceCsr<CudaBackend, T>,
        inverse: &[T],
        tolerance: f64,
        max_iterations: usize,
        replay: bool,
    ) -> BackendResult<Self> {
        let suffix = if TypeId::of::<T>() == TypeId::of::<f32>() {
            "f32"
        } else if TypeId::of::<T>() == TypeId::of::<f64>() {
            "f64"
        } else {
            return Err(BackendError::Unsupported {
                backend: "cuda",
                operation: "cuda_pcg_prepared",
                scalar: std::any::type_name::<T>(),
            });
        };
        let n = matrix.n();
        if n == 0
            || matrix.m() != n
            || n > i32::MAX as usize
            || inverse.len() != n
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || tolerance >= 1.0
        {
            return Err(invalid(
                "nonempty square matrix, matching inverse, and tolerance in (0,1) required",
            ));
        }
        Self::validate_inverse(inverse)?;
        let maximum =
            i32::try_from(max_iterations).map_err(|_| invalid("iteration budget exceeds i32"))?;
        let backend = pool.backend();
        // Matrix admission checks the concrete allocations before any capture.
        let storage = matrix.matrix();
        if !valid_buffer(backend, &storage.row_ptr)
            || !valid_buffer(backend, &storage.col_idx)
            || !valid_buffer(backend, &storage.values)
        {
            return Err(invalid("matrix belongs to a foreign stream"));
        }
        let failure = |error| BackendError::OperationFailed {
            operation: "cuda_pcg_prepare",
            reason: error,
        };
        let ptx = compile_native_ptx(None, include_str!("kernels/pcg_fused.cu"))
            .map_err(|e| failure(format!("{e:?}")))?;
        let module = backend
            .context()
            .load_module(ptx)
            .map_err(|e| failure(format!("{e:?}")))?;
        let kernels = Kernels {
            vectors: module
                .load_function(&format!("pcg_vectors_{suffix}"))
                .map_err(|e| failure(format!("{e:?}")))?,
            dot: module
                .load_function(&format!("pcg_dot_{suffix}"))
                .map_err(|e| failure(format!("{e:?}")))?,
            direction: module
                .load_function(&format!("pcg_direction_{suffix}"))
                .map_err(|e| failure(format!("{e:?}")))?,
            finalize: module
                .load_function("pcg_finalize_kernel")
                .map_err(|e| failure(format!("{e:?}")))?,
        };
        let mut prepared = Self {
            graph: None,
            matrix,
            pool,
            kernels,
            b: pool.try_alloc(n)?,
            x: pool.try_alloc(n)?,
            r: pool.try_alloc(n)?,
            z: pool.try_alloc(n)?,
            p: pool.try_alloc(n)?,
            q: pool.try_alloc(n)?,
            inverse: pool.try_alloc(n)?,
            partial: pool.try_alloc(n.div_ceil(256) * 3)?,
            scalars: pool.try_alloc(6)?,
            control: pool.try_alloc(4)?,
            tolerance,
            maximum,
            replay,
            numeric_ready: false,
            reset_ready: false,
            solution_available: false,
        };
        backend.try_copy_h2d(inverse, prepared.inverse.raw_mut())?;
        prepared.prepare_graph()?;
        prepared.numeric_ready = true;
        Ok(prepared)
    }

    fn validate_inverse(inverse: &[T]) -> BackendResult<()> {
        if inverse.iter().any(|v| {
            !v.is_finite()
                || (v as &dyn std::any::Any)
                    .downcast_ref::<f32>()
                    .map(|v| *v as f64)
                    .or_else(|| (v as &dyn std::any::Any).downcast_ref::<f64>().copied())
                    .is_none_or(|v| v <= 0.0)
        }) {
            return Err(invalid("inverse diagonal must be finite and positive"));
        }
        Ok(())
    }

    fn prepare_graph(&mut self) -> BackendResult<()> {
        let backend = self.pool.backend();
        // Warm retained cuSPARSE preprocessing only on its ordinary backend
        // stream. Vendor handles are never rebound or used inside private capture.
        self.matrix
            .try_apply(backend, self.p.raw(), self.q.raw_mut())?;
        backend.try_synchronize()?;
        if self.replay {
            let pointers = self.graph_pointers()?;
            // SAFETY: pointers were extent/type/context checked before capture.
            // The closure launches only custom kernels on its unexposed stream,
            // with raw u64 arguments (no allocation, vendor call or slice event
            // tracking). This owner keeps every allocation/function alive, drops
            // graph first and permits replay/mutation only through &mut self.
            // Replay and allocation retirement use the original backend stream.
            self.graph = Some(unsafe {
                backend.try_capture_private_graph_checked(|stream| {
                    self.enqueue_private_custom_iteration(stream, &pointers)
                })?
            });
        }
        Ok(())
    }

    /// Reset the RHS, initial guess, controls and initial true residual.
    ///
    /// A missing initial guess means zero. Zero RHS uses `||r|| <= tolerance`.
    /// Upload/initialization is explicit and outside the warm iteration timing.
    ///
    /// # Errors
    /// Rejects failed numeric refresh, invalid dimensions/nonfinite inputs and
    /// propagates checked backend failures. Failure leaves solving disabled.
    pub fn try_reset(&mut self, rhs: &[T], guess: Option<&[T]>) -> BackendResult<()> {
        self.reset_ready = false;
        self.solution_available = false;
        if !self.numeric_ready {
            return Err(invalid("numeric refresh incomplete"));
        }
        let n = self.matrix.n();
        if rhs.len() != n
            || guess.is_some_and(|v| v.len() != n)
            || rhs.iter().any(|v| !v.is_finite())
            || guess.is_some_and(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("invalid RHS or initial guess"));
        }
        let backend = self.pool.backend();
        backend.try_copy_h2d(rhs, self.b.raw_mut())?;
        if let Some(guess) = guess {
            backend.try_copy_h2d(guess, self.x.raw_mut())?;
        } else {
            if !backend.try_zero_native(self.x.raw_mut())? {
                return Err(invalid("native zero unavailable"));
            }
        }
        self.initialize()
    }

    /// Reset from resident buffers without uploading the RHS or initial guess.
    ///
    /// Nonfinite device inputs terminate with nonfinite status at the initial
    /// reduction. No changing numeric input is assumed valid because of capture.
    ///
    /// # Errors
    /// Rejects failed numeric refresh, mismatched extents/streams and propagates
    /// checked copy/initialization failures. Missing guess means a native zero.
    pub fn try_reset_device(
        &mut self,
        rhs: &CudaBuffer<T>,
        guess: Option<&CudaBuffer<T>>,
    ) -> BackendResult<()> {
        self.reset_ready = false;
        self.solution_available = false;
        if !self.numeric_ready
            || rhs.len() != self.matrix.n()
            || !valid_buffer(self.pool.backend(), rhs)
            || guess.is_some_and(|g| {
                g.len() != self.matrix.n() || !valid_buffer(self.pool.backend(), g)
            })
        {
            return Err(invalid(
                "numeric state or device input shape/stream invalid",
            ));
        }
        let backend = self.pool.backend();
        backend.try_copy_d2d(rhs, self.b.raw_mut())?;
        if let Some(guess) = guess {
            backend.try_copy_d2d(guess, self.x.raw_mut())?;
        } else if !backend.try_zero_native(self.x.raw_mut())? {
            return Err(invalid("native zero unavailable"));
        }
        self.initialize()
    }

    fn initialize(&mut self) -> BackendResult<()> {
        let backend = self.pool.backend();
        backend.try_copy_h2d(&[0, 0, -1, -1], self.control.raw_mut())?;
        backend.try_copy_h2d(&[0.0; 6], self.scalars.raw_mut())?;
        self.matrix
            .try_apply(backend, self.x.raw(), self.q.raw_mut())?;
        self.enqueue_vectors(1)?;
        self.enqueue_finalize(0)?;
        backend.try_synchronize()?;
        self.reset_ready = true;
        Ok(())
    }

    /// Run to termination, observing only control once per complete iteration.
    ///
    /// The fused iteration performs no allocations, transfers or host scalar
    /// reductions. One four-i32 status download occurs per iteration. The final
    /// scalar download is outside the inner iteration. No observer callbacks are
    /// supported; callers requiring them must retain the existing checked path.
    ///
    /// # Errors
    /// Rejects missing/failed reset and propagates checked execution failures.
    /// Breakdown/nonfinite/iteration-limit outcomes are returned as statuses.
    pub fn try_solve(&mut self) -> BackendResult<CudaPcgOutcome> {
        if !self.numeric_ready || !self.reset_ready {
            return Err(invalid("successful reset required before solve"));
        }
        // A failure or second invocation must not expose stale successful state.
        self.reset_ready = false;
        let backend = self.pool.backend();
        let mut control = [0; 4];
        backend.try_copy_d2h(self.control.raw(), &mut control)?;
        while control[0] == 0 {
            if let Some(graph) = &self.graph {
                // The shared vendor handle stays on its ordinary stream. Graph
                // replay targets that same stream, ordering q before custom dot.
                self.matrix
                    .try_apply(backend, self.p.raw(), self.q.raw_mut())?;
                graph.try_launch()?;
            } else {
                self.enqueue_iteration()?;
            }
            backend.try_copy_d2h(self.control.raw(), &mut control)?;
        }
        let mut scalars = [0.0; 6];
        backend.try_copy_d2h(self.scalars.raw(), &mut scalars)?;
        self.solution_available = true;
        Ok(CudaPcgOutcome {
            status: control[0],
            iterations: control[1] as usize,
            residual_norm: scalars[3],
            rhs_norm: scalars[4],
            first_failure: [control[2], control[3]],
        })
    }

    /// Download the current solution into caller-owned storage.
    ///
    /// # Errors
    /// Rejects output length mismatch and propagates backend copy failures.
    pub fn try_download_solution(&self, output: &mut [T]) -> BackendResult<()> {
        if !self.solution_available {
            return Err(invalid("completed solve required before download"));
        }
        if output.len() != self.matrix.n() {
            return Err(invalid("output dimension mismatch"));
        }
        self.pool.backend().try_copy_d2h(self.x.raw(), output)
    }

    /// Copy the completed solution into an existing resident output buffer.
    ///
    /// # Errors
    /// Rejects missing results, shape/stream mismatch and propagates copy errors.
    pub fn try_copy_solution_into(&self, output: &mut CudaBuffer<T>) -> BackendResult<()> {
        if !self.solution_available
            || output.len() != self.matrix.n()
            || !valid_buffer(self.pool.backend(), output)
        {
            return Err(invalid("completed solve and compatible output required"));
        }
        self.pool.backend().try_copy_d2d(self.x.raw(), output)
    }

    /// Refresh fixed-pattern numeric values and the inverse diagonal together.
    ///
    /// Graphs are discarded before mutation. Any failure disables solving until
    /// a complete refresh succeeds. Structure changes require a new preparation.
    ///
    /// # Errors
    /// Rejects invalid inverse/values and propagates numeric upload, preprocessing
    /// and capture failures. A successful refresh still requires a new reset.
    pub fn try_refresh(&mut self, values: &[T], inverse: &[T]) -> BackendResult<()> {
        self.graph = None;
        self.numeric_ready = false;
        self.reset_ready = false;
        self.solution_available = false;
        if inverse.len() != self.matrix.n() {
            return Err(invalid("inverse dimension mismatch"));
        }
        Self::validate_inverse(inverse)?;
        self.matrix
            .try_copy_values_from_host(self.pool.backend(), values)?;
        self.pool
            .backend()
            .try_copy_h2d(inverse, self.inverse.raw_mut())?;
        self.prepare_graph()?;
        self.numeric_ready = true;
        Ok(())
    }

    fn graph_pointers(&self) -> BackendResult<GraphPointers> {
        let backend = self.pool.backend();
        let n = self.matrix.n();
        Ok(GraphPointers {
            b: graph_pointer(backend, self.b.raw(), n)?,
            x: graph_pointer(backend, self.x.raw(), n)?,
            r: graph_pointer(backend, self.r.raw(), n)?,
            z: graph_pointer(backend, self.z.raw(), n)?,
            p: graph_pointer(backend, self.p.raw(), n)?,
            q: graph_pointer(backend, self.q.raw(), n)?,
            inverse: graph_pointer(backend, self.inverse.raw(), n)?,
            partial: graph_pointer(backend, self.partial.raw(), n.div_ceil(256) * 3)?,
            scalars: graph_pointer(backend, self.scalars.raw(), 6)?,
            control: graph_pointer(backend, self.control.raw(), 4)?,
        })
    }

    fn enqueue_private_custom_iteration(
        &self,
        stream: &Arc<CudaStream>,
        v: &GraphPointers,
    ) -> BackendResult<()> {
        let backend = self.pool.backend();
        let n = self.matrix.n() as u32;
        let blocks = n.div_ceil(256);
        let initial = 0i32;
        let scalar_max = if TypeId::of::<T>() == TypeId::of::<f32>() {
            f32::MAX as f64
        } else {
            f64::MAX
        };
        let vector_config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scalar_config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the only caller holds this owner's private allocation addresses
        // after exact extent/stream checks. Constructor TypeId admission fixes
        // vector ABIs; scalar/control layouts are six f64/four i32 entries. The
        // callback's temporary stream is not retained/exposed. Passing pointer
        // values avoids slice event tracking and cross-stream capture edges.
        unsafe {
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            stream
                .launch_builder(&self.kernels.dot)
                .arg(&n)
                .arg(&v.p)
                .arg(&v.q)
                .arg(&v.control)
                .arg(&v.partial)
                .launch(vector_config)
                .map_err(|e| backend.custom_kernel_error("pcg_private_dot", format!("{e:?}")))?;
            let phase = 1i32;
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            stream
                .launch_builder(&self.kernels.finalize)
                .arg(&blocks)
                .arg(&v.partial)
                .arg(&v.scalars)
                .arg(&v.control)
                .arg(&self.tolerance)
                .arg(&self.maximum)
                .arg(&phase)
                .arg(&scalar_max)
                .launch(scalar_config)
                .map_err(|e| backend.custom_kernel_error("pcg_private_alpha", format!("{e:?}")))?;
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            stream
                .launch_builder(&self.kernels.vectors)
                .arg(&n)
                .arg(&v.b)
                .arg(&v.x)
                .arg(&v.r)
                .arg(&v.z)
                .arg(&v.p)
                .arg(&v.q)
                .arg(&v.inverse)
                .arg(&v.scalars)
                .arg(&v.control)
                .arg(&v.partial)
                .arg(&initial)
                .launch(vector_config)
                .map_err(|e| {
                    backend.custom_kernel_error("pcg_private_vectors", format!("{e:?}"))
                })?;
            let phase = 2i32;
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            stream
                .launch_builder(&self.kernels.finalize)
                .arg(&blocks)
                .arg(&v.partial)
                .arg(&v.scalars)
                .arg(&v.control)
                .arg(&self.tolerance)
                .arg(&self.maximum)
                .arg(&phase)
                .arg(&scalar_max)
                .launch(scalar_config)
                .map_err(|e| backend.custom_kernel_error("pcg_private_beta", format!("{e:?}")))?;
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            stream
                .launch_builder(&self.kernels.direction)
                .arg(&n)
                .arg(&v.z)
                .arg(&v.p)
                .arg(&v.scalars)
                .arg(&v.control)
                .launch(vector_config)
                .map_err(|e| {
                    backend.custom_kernel_error("pcg_private_direction", format!("{e:?}"))
                })?;
        }
        Ok(())
    }

    fn enqueue_iteration(&mut self) -> BackendResult<()> {
        self.matrix
            .try_apply(self.pool.backend(), self.p.raw(), self.q.raw_mut())?;
        self.enqueue_dot()?;
        self.enqueue_finalize(1)?;
        self.enqueue_vectors(0)?;
        self.enqueue_finalize(2)?;
        self.enqueue_direction()
    }

    fn enqueue_vectors(&mut self, initial: i32) -> BackendResult<()> {
        let backend = self.pool.backend();
        backend.try_custom_kernel_preflight()?;
        let n = self.matrix.n() as u32;
        backend.record_custom_kernel_launch();
        // SAFETY: private pool-owned buffers share a stream and n entries; T was
        // admitted by TypeId. Separate mutable buffers prevent vector aliasing.
        unsafe {
            backend
                .stream
                .launch_builder(&self.kernels.vectors)
                .arg(&n)
                .arg(self.b.raw().raw().unwrap())
                .arg(self.x.raw_mut().raw_mut().unwrap())
                .arg(self.r.raw_mut().raw_mut().unwrap())
                .arg(self.z.raw_mut().raw_mut().unwrap())
                .arg(self.p.raw_mut().raw_mut().unwrap())
                .arg(self.q.raw().raw().unwrap())
                .arg(self.inverse.raw().raw().unwrap())
                .arg(self.scalars.raw().raw().unwrap())
                .arg(self.control.raw().raw().unwrap())
                .arg(self.partial.raw_mut().raw_mut().unwrap())
                .arg(&initial)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| backend.custom_kernel_error("pcg_vectors", format!("{e:?}")))?;
        }
        Ok(())
    }

    fn enqueue_dot(&mut self) -> BackendResult<()> {
        let backend = self.pool.backend();
        backend.try_custom_kernel_preflight()?;
        let n = self.matrix.n() as u32;
        backend.record_custom_kernel_launch();
        // SAFETY: private n-entry vectors and ceil(n/256)*3 partial storage;
        // TypeId fixes the ABI and every block uses exactly 256 threads.
        unsafe {
            backend
                .stream
                .launch_builder(&self.kernels.dot)
                .arg(&n)
                .arg(self.p.raw().raw().unwrap())
                .arg(self.q.raw().raw().unwrap())
                .arg(self.control.raw().raw().unwrap())
                .arg(self.partial.raw_mut().raw_mut().unwrap())
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| backend.custom_kernel_error("pcg_dot", format!("{e:?}")))?;
        }
        Ok(())
    }

    fn enqueue_finalize(&mut self, phase: i32) -> BackendResult<()> {
        let backend = self.pool.backend();
        backend.try_custom_kernel_preflight()?;
        let blocks = self.matrix.n().div_ceil(256) as u32;
        let scalar_max = if TypeId::of::<T>() == TypeId::of::<f32>() {
            f32::MAX as f64
        } else {
            f64::MAX
        };
        backend.record_custom_kernel_launch();
        // SAFETY: one thread reduces initialized partials and exclusively updates
        // six scalar slots and the shared four-word control ABI in stream order.
        unsafe {
            backend
                .stream
                .launch_builder(&self.kernels.finalize)
                .arg(&blocks)
                .arg(self.partial.raw().raw().unwrap())
                .arg(self.scalars.raw_mut().raw_mut().unwrap())
                .arg(self.control.raw_mut().raw_mut().unwrap())
                .arg(&self.tolerance)
                .arg(&self.maximum)
                .arg(&phase)
                .arg(&scalar_max)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| backend.custom_kernel_error("pcg_finalize", format!("{e:?}")))?;
        }
        Ok(())
    }

    fn enqueue_direction(&mut self) -> BackendResult<()> {
        let backend = self.pool.backend();
        backend.try_custom_kernel_preflight()?;
        let n = self.matrix.n() as u32;
        backend.record_custom_kernel_launch();
        // SAFETY: private n-entry vectors, six scalar slots and four control
        // entries on the same stream; every write checks the terminal status.
        unsafe {
            backend
                .stream
                .launch_builder(&self.kernels.direction)
                .arg(&n)
                .arg(self.z.raw().raw().unwrap())
                .arg(self.p.raw_mut().raw_mut().unwrap())
                .arg(self.scalars.raw().raw().unwrap())
                .arg(self.control.raw().raw().unwrap())
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| backend.custom_kernel_error("pcg_direction", format!("{e:?}")))?;
        }
        Ok(())
    }
}

fn valid_buffer<T: BufferElement>(backend: &CudaBackend, buffer: &CudaBuffer<T>) -> bool {
    buffer
        .raw()
        .is_some_and(|raw| Arc::ptr_eq(raw.stream(), &backend.stream))
        || buffer.len() == 0
}

// Pointer extraction happens outside capture and only on the owning stream.
// No CudaSlice/SyncOnDrop guard enters the private capture callback. All graph
// execution, later accesses and CudaSlice async retirement remain stream-ordered.
fn graph_pointer<T: BufferElement>(
    backend: &CudaBackend,
    buffer: &CudaBuffer<T>,
    expected: usize,
) -> BackendResult<u64> {
    let raw = buffer
        .raw()
        .ok_or_else(|| invalid("missing graph allocation"))?;
    if buffer.len() != expected
        || expected.checked_mul(std::mem::size_of::<T>()) != Some(raw.len())
        || !Arc::ptr_eq(raw.stream(), &backend.stream)
    {
        return Err(invalid("invalid graph allocation extent/stream"));
    }
    let (pointer, guard) = raw.device_ptr(&backend.stream);
    drop(guard);
    Ok(pointer)
}
