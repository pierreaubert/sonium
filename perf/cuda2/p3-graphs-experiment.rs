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
use crate::cuda::{CudaBackend, CudaBuffer, CudaGraphReplay};
use crate::pool::Buffer;
use crate::{
    Backend, BackendError, BackendResult, BufferElement, DeviceBufferLike, DeviceOperator,
    DevicePreconditioner, DeviceScalar, MemoryPool,
};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use num_complex::Complex64;
use std::any::TypeId;
use std::sync::Arc;
use std::time::Instant;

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
    advance_index: CudaFunction,
}

/// Prepared internal Arnoldi graph layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGmresGraphMode {
    /// One graph per active basis index, with exact-size projection grids.
    PerIndex,
    /// One fixed-capacity graph, with a guarded device index and masked blocks.
    Masked,
}

/// Preparation evidence for private internal Arnoldi graphs.
#[derive(Debug, Clone)]
pub struct CudaGmresGraphPreparation {
    /// Graph layout requested by the caller.
    pub mode: CudaGmresGraphMode,
    /// Number of retained executable graphs.
    pub graph_count: usize,
    /// Number of captured arithmetic kernels across retained graphs.
    ///
    /// Driver event/dependency nodes are not included in this count.
    pub arithmetic_kernel_nodes: usize,
    /// Capture, instantiate, upload, and synchronization wall time.
    pub preparation_ms: f64,
    /// Free device memory before preparation, when the driver reports it.
    pub free_device_bytes_before: Option<usize>,
    /// Free device memory after preparation, when the driver reports it.
    ///
    /// Driver graph metadata is opaque and separate from pooled buffers.
    /// This snapshot is not a claim that all metadata lives in device memory.
    pub free_device_bytes_after: Option<usize>,
    /// Whether an identical prepared cache was reused without recapture.
    pub reused: bool,
}

// Stable raw addresses are extracted outside capture. Every allocation remains
// private, on the original execution stream, and is retained after graph drop.
struct ArnoldiPointers {
    v: u64,
    z: u64,
    w: u64,
    basis: u64,
    saved_z: u64,
    coefficients: u64,
    h: u64,
    cs: u64,
    sn: u64,
    g: u64,
    norms: u64,
    control: u64,
    cycle: u64,
    index: u64,
}

struct ArnoldiGraphs {
    entries: Vec<CudaGraphReplay>,
    mode: CudaGmresGraphMode,
    tolerance_bits: u64,
    max_iterations: usize,
    preparation: CudaGmresGraphPreparation,
}

/// Quota-accounted restart storage for explicit CUDA GMRES experiments.
///
/// Preparation fixes dimension, scalar type, restart capacity, and stream.
/// Warm solves allocate no workspace device buffers. Numeric/operator changes
/// are accepted through fresh actions on each call; there are no hidden cached
/// matrix descriptors. Optional private Arnoldi graphs retain only this storage
/// and exact stopping controls, with checked uncaptured fallback on mismatch. All solver state
/// is reset for every solve, including after an error or a previous zero RHS.
/// f32/c32 and other types return `Unsupported` before allocation.
///
/// Norms use max-rescaled double accumulation. Projection sums use ordinary
/// double arithmetic and report nonfinite recurrence rather than hiding it.
/// The caller must certify the returned solution independently before promotion.
pub struct CudaGmresWorkspace<T: DeviceScalar> {
    // Drop graph handles before every referenced kernel, stream, and buffer.
    graphs: Option<ArnoldiGraphs>,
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
    active_index: Buffer<u32, CudaBackend>,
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

macro_rules! launch_segment {
    ($backend:expr, $stream:expr, $kernel:expr, $config:expr $(, $arg:expr)* $(,)?) => {{
        $backend.try_custom_kernel_preflight()?;
        $backend.record_custom_kernel_launch();
        // SAFETY: All pointer arguments are private workspace addresses checked
        // and extracted before capture. Shapes and scalar ABI are fixed. The
        // isolated capture stream sees only these custom kernels; replay uses
        // the original stream, ordering external actions and later observations.
        unsafe { $stream.launch_builder($kernel)$(.arg($arg))*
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
            compile_ptx(include_str!("p3-graphs-kernels.cu"))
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
            project: load("project_indexed")?,
            update: load("update_indexed")?,
            rotate: load("rotate_indexed")?,
            normalize: load("normalize_indexed")?,
            backsolve: load("backsolve")?,
            combine: load("combine")?,
            advance_index: module
                .load_function("gmres_advance_index")
                .map_err(failed)?,
        };
        Ok(Self {
            graphs: None,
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
            active_index: pool.try_alloc(1)?,
        })
    }

    /// Return the fixed dimension and restart capacity.
    pub fn shape(&self) -> (usize, usize) {
        (self.n as usize, self.restart as usize)
    }

    /// Capture and upload private Arnoldi segments for repeated solves.
    ///
    /// Only internal workspace buffers are captured. Operator, preconditioner,
    /// RHS, output, and status observation remain outside every graph. Call this
    /// on an isolated private capture stream, so concurrent users of the
    /// backend stream cannot inject foreign work into these graphs. Replay
    /// executes on the original backend stream. No graph handle escapes.
    ///
    /// Captured tolerance and total budget must match a solve exactly. Changed
    /// controls use the checked uncaptured path, preserving any exact-key cache.
    /// RHS, initial guesses, and operator/preconditioner numeric changes can
    /// reuse graphs because those external actions are not captured. Different
    /// dimensions or restart capacity require a new workspace.
    ///
    /// `graph_limit` bounds opaque driver graph handles before any capture.
    /// All explicit scratch is pooled (including one four-byte active index).
    /// Driver graph metadata is measured separately and is not falsely reported
    /// as pooled buffer memory. Graphs drop before every referenced resource.
    ///
    /// # Errors
    /// Rejects invalid controls, insufficient graph-count budget, nested capture,
    /// and pending failures. Propagates capture/upload/driver errors. Cache
    /// publication is transactional; a failed rebuild publishes no partial set.
    pub fn try_prepare_arnoldi_graphs(
        &mut self,
        mode: CudaGmresGraphMode,
        max_iterations: usize,
        tolerance: f64,
        graph_limit: usize,
    ) -> BackendResult<CudaGmresGraphPreparation> {
        if max_iterations > i32::MAX as usize || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(invalid("invalid graph stopping controls"));
        }
        let count = if mode == CudaGmresGraphMode::PerIndex {
            self.restart as usize
        } else {
            1
        };
        if count > graph_limit {
            return Err(invalid(
                "Arnoldi graph count exceeds explicit preparation budget",
            ));
        }
        let pool = self.pool.clone();
        let backend = pool.backend();
        backend.check_pending_error()?;
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid("prepare Arnoldi graphs outside capture"));
        }
        if let Some(graphs) = &self.graphs
            && graphs.mode == mode
            && graphs.max_iterations == max_iterations
            && graphs.tolerance_bits == tolerance.to_bits()
        {
            let mut reused = graphs.preparation.clone();
            reused.reused = true;
            reused.preparation_ms = 0.0;
            return Ok(reused);
        }
        backend.try_synchronize()?;
        let before = backend.context().mem_get_info().ok().map(|pair| pair.0);
        let begin = Instant::now();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|error| BackendError::Allocation {
                reason: format!("Arnoldi graph handle reservation: {error}"),
            })?;
        let masked = mode == CudaGmresGraphMode::Masked;
        let pointers = self.arnoldi_pointers(backend);
        for slot in 0..count {
            let j = if masked { u32::MAX } else { slot as u32 };
            // SAFETY: Only validated private raw addresses enter capture; the
            // graph handles stay private and drop before buffers/kernel handles.
            // No buffer can resize, and &mut self serializes preparation/replay.
            let graph = unsafe {
                backend.try_capture_private_graph_checked(|stream| {
                    self.enqueue_arnoldi_segment(
                        backend,
                        stream,
                        &pointers,
                        j,
                        tolerance,
                        max_iterations as i32,
                        masked,
                    )
                })?
            };
            graph.try_upload()?;
            entries.push(graph);
        }
        backend.try_synchronize()?;
        let after = backend.context().mem_get_info().ok().map(|pair| pair.0);
        let preparation = CudaGmresGraphPreparation {
            mode,
            graph_count: count,
            arithmetic_kernel_nodes: count * if masked { 8 } else { 7 },
            preparation_ms: begin.elapsed().as_secs_f64() * 1000.0,
            free_device_bytes_before: before,
            free_device_bytes_after: after,
            reused: false,
        };
        self.graphs = Some(ArnoldiGraphs {
            entries,
            mode,
            tolerance_bits: tolerance.to_bits(),
            max_iterations,
            preparation: preparation.clone(),
        });
        Ok(preparation)
    }

    /// Release captured graphs while retaining ordinary prepared solver storage.
    pub fn clear_arnoldi_graphs(&mut self) {
        self.graphs = None;
    }

    fn arnoldi_pointers(&self, backend: &CudaBackend) -> ArnoldiPointers {
        fn address<T: BufferElement>(buffer: &CudaBuffer<T>, backend: &CudaBackend) -> u64 {
            let (pointer, guard) = raw(buffer).device_ptr(backend.stream());
            // Record the ordinary access event outside capture. All later raw
            // graph uses and frees remain ordered on this same execution stream.
            drop(guard);
            pointer
        }
        ArnoldiPointers {
            v: address(self.v.raw(), backend),
            z: address(self.z.raw(), backend),
            w: address(self.w.raw(), backend),
            basis: address(self.basis.raw(), backend),
            saved_z: address(self.saved_z.raw(), backend),
            coefficients: address(self.coefficients.raw(), backend),
            h: address(self.h.raw(), backend),
            cs: address(self.cs.raw(), backend),
            sn: address(self.sn.raw(), backend),
            g: address(self.g.raw(), backend),
            norms: address(self.norms.raw(), backend),
            control: address(self.control.raw(), backend),
            cycle: address(self.cycle.raw(), backend),
            index: address(self.active_index.raw(), backend),
        }
    }

    fn enqueue_arnoldi_segment(
        &self,
        backend: &CudaBackend,
        stream: &Arc<CudaStream>,
        pointers: &ArnoldiPointers,
        j: u32,
        tolerance: f64,
        budget: i32,
        masked: bool,
    ) -> BackendResult<()> {
        let n = self.n;
        let ld = self.restart + 1;
        let residual_slot = 1u32;
        for pass in 0..2i32 {
            launch_segment!(
                backend,
                stream,
                &self.kernels.project,
                blocks(if masked { self.restart } else { j + 1 }),
                &n,
                &j,
                &ld,
                &pointers.basis,
                &pointers.w,
                &pointers.coefficients,
                &pointers.h,
                &pointers.control,
                &pointers.cycle,
                &pass,
                &pointers.index,
                &self.restart
            );
            launch_segment!(
                backend,
                stream,
                &self.kernels.update,
                vectors(n),
                &n,
                &j,
                &pointers.basis,
                &pointers.coefficients,
                &pointers.w,
                &pointers.z,
                &pointers.saved_z,
                &pointers.control,
                &pointers.cycle,
                &pass,
                &pointers.index,
                &self.restart
            );
        }
        launch_segment!(
            backend,
            stream,
            &self.kernels.norm,
            blocks(1),
            &n,
            &pointers.w,
            &pointers.norms,
            &residual_slot
        );
        launch_segment!(
            backend,
            stream,
            &self.kernels.rotate,
            single(),
            &j,
            &ld,
            &pointers.h,
            &pointers.cs,
            &pointers.sn,
            &pointers.g,
            &pointers.norms,
            &pointers.control,
            &pointers.cycle,
            &tolerance,
            &budget,
            &pointers.index,
            &self.restart
        );
        launch_segment!(
            backend,
            stream,
            &self.kernels.normalize,
            vectors(n),
            &n,
            &j,
            &pointers.w,
            &pointers.v,
            &pointers.basis,
            &pointers.norms,
            &pointers.control,
            &pointers.cycle,
            &pointers.index,
            &self.restart
        );

        if masked {
            launch_segment!(
                backend,
                stream,
                &self.kernels.advance_index,
                single(),
                &pointers.index,
                &pointers.control,
                &pointers.cycle,
                &self.restart
            );
        }
        Ok(())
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
        let pointers = self.arnoldi_pointers(backend);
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
                raw(self.control.raw()),
                raw_mut(self.active_index.raw_mut())
            );
            let mut active = 0u32;
            for j in 0..self.restart {
                preconditioner.try_apply(backend, self.v.raw(), self.z.raw_mut())?;
                a.try_apply(backend, self.z.raw(), self.w.raw_mut())?;
                let compatible = self.graphs.as_ref().is_some_and(|graphs| {
                    graphs.tolerance_bits == tolerance.to_bits()
                        && graphs.max_iterations == max_iterations
                });
                if compatible {
                    let graphs = self.graphs.as_ref().expect("checked graph cache");
                    let slot = if graphs.mode == CudaGmresGraphMode::Masked {
                        0
                    } else {
                        j as usize
                    };
                    graphs.entries[slot].try_launch()?;
                } else {
                    self.enqueue_arnoldi_segment(
                        backend,
                        backend.stream(),
                        &pointers,
                        j,
                        tolerance,
                        budget,
                        false,
                    )?;
                }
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
#[path = "p3-graphs-tests.rs"]
mod tests;

#[cfg(test)]
#[path = "p3-graphs-bench.rs"]
mod benchmark;
