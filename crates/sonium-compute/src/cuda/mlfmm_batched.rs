//! Prepared target-owned native block actions for an explicitly selected hierarchy.

// Rust guideline compliant 2026-02-21
use super::*;
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

const OP: &str = "cuda_mlfmm_batched";
const THREADS: u32 = 128;
// Match the small register RHS tile in kernels/mlfmm_batched.cu.
const RHS_TILE: usize = 4;

fn failed(error: impl std::fmt::Debug) -> BackendError {
    BackendError::OperationFailed {
        operation: OP,
        reason: format!("{error:?}"),
    }
}
fn raw<T: BufferElement>(buffer: &Buffer<T, CudaBackend>) -> BackendResult<&CudaSlice<u8>> {
    buffer
        .raw()
        .raw()
        .ok_or_else(|| invalid(OP, "missing prepared array storage"))
}
fn configuration(rows: usize, rhs: usize) -> BackendResult<LaunchConfig> {
    let count = rows
        .checked_mul(rhs.div_ceil(RHS_TILE))
        .ok_or_else(|| invalid(OP, "launch extent overflow"))?;
    let blocks = count.div_ceil(THREADS as usize);
    let blocks = u32::try_from(blocks).map_err(|_| invalid(OP, "launch grid exceeds u32"))?;
    // CUDA's portable x-grid bound; avoid relying on a wrapping driver cast.
    if blocks > i32::MAX as u32 {
        return Err(invalid(OP, "launch grid exceeds CUDA bound"));
    }
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn host_rows<T>(count: usize) -> BackendResult<Vec<Vec<T>>> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(failed)?;
    result.resize_with(count, Vec::new);
    Ok(result)
}
fn append<T: Copy>(target: &mut Vec<T>, values: &[T]) -> BackendResult<()> {
    target
        .len()
        .checked_add(values.len())
        .ok_or_else(|| invalid(OP, "host arena length overflow"))?;
    target.try_reserve(values.len()).map_err(failed)?;
    target.extend_from_slice(values);
    Ok(())
}
fn task(target: &mut Vec<Task>, value: Task) -> BackendResult<()> {
    target.try_reserve(1).map_err(failed)?;
    target.push(value);
    Ok(())
}

struct RowPlan {
    offsets: Buffer<usize, CudaBackend>,
    tasks: Buffer<usize, CudaBackend>,
}
struct DenseBatch {
    input_rows: usize,
    output_rows: usize,
    coefficients: Buffer<Complex64, CudaBackend>,
    indices: Buffer<u32, CudaBackend>,
    forward: RowPlan,
    reverse: RowPlan,
    terms: usize,
}
type Task = [usize; 4];

fn rows(pool: &MemoryPool<CudaBackend>, table: Vec<Vec<Task>>) -> BackendResult<RowPlan> {
    let count = table
        .len()
        .checked_add(1)
        .ok_or_else(|| invalid(OP, "row offsets overflow"))?;
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(count).map_err(failed)?;
    let mut tasks = Vec::new();
    offsets.push(0usize);
    for row in table {
        for task in row {
            append(&mut tasks, &task)?;
        }
        offsets.push(tasks.len() / 4);
    }
    if tasks.is_empty() {
        tasks.push(0);
    }
    Ok(RowPlan {
        offsets: upload(pool, &offsets)?,
        tasks: upload(pool, &tasks)?,
    })
}
impl DenseBatch {
    fn new(
        pool: &MemoryPool<CudaBackend>,
        input_rows: usize,
        output_rows: usize,
        transfers: &[CudaMlfmmTransferC64Input],
    ) -> BackendResult<Self> {
        let mut forward = host_rows::<Task>(output_rows)?;
        let mut reverse = host_rows::<Task>(input_rows)?;
        let mut coefficients = Vec::new();
        let mut indices = Vec::<u32>::new();
        for transfer in transfers {
            let nr = transfer.dst_indices.len();
            let nc = transfer.src_indices.len();
            if nr.checked_mul(nc) != Some(transfer.matrix.len()) {
                return Err(invalid(OP, "dense task shape mismatch"));
            }
            validate_indices(&transfer.src_indices, input_rows, OP)?;
            validate_indices(&transfer.dst_indices, output_rows, OP)?;
            if transfer
                .matrix
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(invalid(OP, "nonfinite dense coefficient"));
            }
            let coefficient_offset = coefficients.len();
            append(&mut coefficients, &transfer.matrix)?;
            let src_offset = indices.len();
            indices
                .try_reserve(transfer.src_indices.len())
                .map_err(failed)?;
            indices.extend(transfer.src_indices.iter().map(|&x| x as u32));
            let dst_offset = indices.len();
            indices
                .try_reserve(transfer.dst_indices.len())
                .map_err(failed)?;
            indices.extend(transfer.dst_indices.iter().map(|&x| x as u32));
            for (r, &dst) in transfer.dst_indices.iter().enumerate() {
                task(
                    &mut forward[dst as usize],
                    [coefficient_offset + r * nc, src_offset, nc, 1],
                )?;
            }
            for (c, &src) in transfer.src_indices.iter().enumerate() {
                task(
                    &mut reverse[src as usize],
                    [coefficient_offset + c, dst_offset, nr, nc],
                )?;
            }
        }
        let terms = coefficients.len();
        if coefficients.is_empty() {
            coefficients.push(Complex64::new(0., 0.));
        }
        if indices.is_empty() {
            indices.push(0);
        }
        Ok(Self {
            input_rows,
            output_rows,
            terms,
            coefficients: upload(pool, &coefficients)?,
            indices: upload(pool, &indices)?,
            forward: rows(pool, forward)?,
            reverse: rows(pool, reverse)?,
        })
    }
    fn launch(
        &self,
        backend: &CudaBackend,
        kernel: &CudaFunction,
        action: Action,
        rhs: usize,
        input: &CudaBuffer<Complex64>,
        output: &mut Buffer<Complex64, CudaBackend>,
    ) -> BackendResult<()> {
        if self.terms == 0 || rhs == 0 || self.input_rows == 0 || self.output_rows == 0 {
            return Ok(());
        }
        let (plan, input_rows, output_rows) = if action_is_forward(action) {
            (&self.forward, self.input_rows, self.output_rows)
        } else {
            (&self.reverse, self.output_rows, self.input_rows)
        };
        let config = configuration(output_rows, rhs)?;
        let conjugate = u32::from(matches!(action, Action::Hermitian));
        let input = input
            .raw()
            .ok_or_else(|| invalid(OP, "missing input storage"))?;
        let output = output
            .raw_mut()
            .raw_mut()
            .ok_or_else(|| invalid(OP, "missing output storage"))?;
        backend.record_custom_kernel_launch();
        // SAFETY: constructor checks each index, coefficient extent and row task.
        // Enclosing action validates exact caller lengths/stream and owns scratch
        // under its mutex through synchronization. Every thread owns one result.
        unsafe {
            backend
                .stream()
                .launch_builder(kernel)
                .arg(raw(&plan.offsets)?)
                .arg(raw(&plan.tasks)?)
                .arg(raw(&self.indices)?)
                .arg(raw(&self.coefficients)?)
                .arg(input)
                .arg(output)
                .arg(&(input_rows))
                .arg(&(output_rows))
                .arg(&(rhs))
                .arg(&conjugate)
                .launch(config)
                .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
        }
        Ok(())
    }
}

/// Exact coefficient identity keeps all orientations and signed zeros intact.
#[derive(Clone, Copy)]
struct DiagonalKey<'a>(&'a [Complex64]);

impl Hash for DiagonalKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for value in self.0 {
            value.re.to_bits().hash(state);
            value.im.to_bits().hash(state);
        }
    }
}

impl PartialEq for DiagonalKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
    }
}

impl Eq for DiagonalKey<'_> {}

struct TranslationBatch {
    clusters: usize,
    points: usize,
    edges: usize,
    forward: RowPlan,
    reverse: RowPlan,
    coefficients: Buffer<Complex64, CudaBackend>,
}
impl TranslationBatch {
    fn new(
        pool: &MemoryPool<CudaBackend>,
        clusters: usize,
        points: usize,
        input: &[CudaMlfmmTranslationC64Input],
    ) -> BackendResult<Self> {
        let mut forward = host_rows::<Task>(clusters)?;
        let mut reverse = host_rows::<Task>(clusters)?;
        let mut coefficients = Vec::new();
        let mut diagonals = HashMap::new();
        for t in input {
            if t.source_cluster >= clusters
                || t.field_cluster >= clusters
                || t.diagonal.len() != points
                || t.diagonal
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(invalid(OP, "invalid translation task"));
            }
            // Each edge still accumulates separately. Equal displacements on
            // a regular octree can share one resident coefficient vector.
            let key = DiagonalKey(&t.diagonal);
            let slot = if let Some(&slot) = diagonals.get(&key) {
                slot
            } else {
                let slot = diagonals.len();
                diagonals.try_reserve(1).map_err(failed)?;
                append(&mut coefficients, &t.diagonal)?;
                diagonals.insert(key, slot);
                slot
            };
            task(
                &mut forward[t.field_cluster],
                [t.source_cluster, slot, 0, 0],
            )?;
            task(
                &mut reverse[t.source_cluster],
                [t.field_cluster, slot, 0, 0],
            )?;
        }
        // The translation kernel uses two words per edge; RowPlan carries four
        // words for dense tasks, so compact the already grouped host edge lists.
        fn edge_rows(
            pool: &MemoryPool<CudaBackend>,
            table: Vec<Vec<Task>>,
        ) -> BackendResult<RowPlan> {
            let mut offsets = Vec::new();
            offsets
                .try_reserve_exact(
                    table
                        .len()
                        .checked_add(1)
                        .ok_or_else(|| invalid(OP, "edge offsets overflow"))?,
                )
                .map_err(failed)?;
            offsets.push(0usize);
            let mut edges = Vec::new();
            for row in table {
                for task in row {
                    append(&mut edges, &[task[0], task[1]])?;
                }
                offsets.push(edges.len() / 2);
            }
            if edges.is_empty() {
                edges.push(0);
            }
            Ok(RowPlan {
                offsets: upload(pool, &offsets)?,
                tasks: upload(pool, &edges)?,
            })
        }
        if coefficients.is_empty() {
            coefficients.push(Complex64::new(0., 0.));
        }
        Ok(Self {
            clusters,
            points,
            edges: input.len(),
            forward: edge_rows(pool, forward)?,
            reverse: edge_rows(pool, reverse)?,
            coefficients: upload(pool, &coefficients)?,
        })
    }
    fn launch(
        &self,
        backend: &CudaBackend,
        kernel: &CudaFunction,
        action: Action,
        rhs: usize,
        input: &Buffer<Complex64, CudaBackend>,
        output: &mut Buffer<Complex64, CudaBackend>,
    ) -> BackendResult<()> {
        if self.edges == 0 || rhs == 0 || self.points == 0 || self.clusters == 0 {
            return Ok(());
        }
        let plan = if action_is_forward(action) {
            &self.forward
        } else {
            &self.reverse
        };
        let count = self
            .clusters
            .checked_mul(self.points)
            .ok_or_else(|| invalid(OP, "translation extent overflow"))?;
        let config = configuration(count, rhs)?;
        let conjugate = u32::from(matches!(action, Action::Hermitian));
        backend.record_custom_kernel_launch();
        // SAFETY: checked cluster ranges and coefficient lengths define disjoint
        // target rows. Caller holds the workspace lock and validates RHS extents.
        unsafe {
            backend
                .stream()
                .launch_builder(kernel)
                .arg(raw(&plan.offsets)?)
                .arg(raw(&plan.tasks)?)
                .arg(raw(&self.coefficients)?)
                .arg(raw(input)?)
                .arg(
                    output
                        .raw_mut()
                        .raw_mut()
                        .ok_or_else(|| invalid(OP, "missing translation output"))?,
                )
                .arg(&(self.clusters))
                .arg(&(self.points))
                .arg(&(rhs))
                .arg(&conjugate)
                .launch(config)
                .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
        }
        Ok(())
    }
}

struct Workspace {
    rhs: usize,
    multipoles: Vec<Buffer<Complex64, CudaBackend>>,
    locals: Vec<Buffer<Complex64, CudaBackend>>,
    result: Buffer<Complex64, CudaBackend>,
}
pub(super) struct BatchedHierarchy {
    dense_kernel: Arc<CudaFunction>,
    translation_kernel: Arc<CudaFunction>,
    t: Vec<DenseBatch>,
    s: Vec<DenseBatch>,
    translations: Vec<TranslationBatch>,
    near: DenseBatch,
    level_rows: Vec<usize>,
    workspace: Mutex<Workspace>,
}

fn phase_transfers(
    input: &[CudaMlfmmPhaseTransferC64Input],
    src_stride: usize,
    dst_stride: usize,
) -> BackendResult<Vec<CudaMlfmmTransferC64Input>> {
    let mut transfers = Vec::new();
    for phase in input {
        for (p, &value) in phase.phase.iter().enumerate() {
            let src = phase
                .source_cluster
                .checked_mul(src_stride)
                .and_then(|x| x.checked_add(p))
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| invalid(OP, "phase source overflow"))?;
            let dst = phase
                .destination_cluster
                .checked_mul(dst_stride)
                .and_then(|x| x.checked_add(p))
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| invalid(OP, "phase target overflow"))?;
            transfers.push(CudaMlfmmTransferC64Input {
                matrix: vec![value],
                src_indices: vec![src],
                dst_indices: vec![dst],
            });
        }
    }
    Ok(transfers)
}
impl BatchedHierarchy {
    fn validate_inputs(
        n: usize,
        levels: &[CudaMlfmmLevelC64Input],
        near: &[CudaMlfmmNearBlockC64Input],
    ) -> BackendResult<()> {
        n.checked_mul(size_of::<Complex64>())
            .ok_or_else(|| invalid(OP, "operator byte extent overflow"))?;
        if levels.is_empty() && n != 0 {
            return Err(invalid(OP, "nonempty hierarchy requires levels"));
        }
        fn dense(t: &CudaMlfmmTransferC64Input, src: usize, dst: usize) -> BackendResult<()> {
            if t.dst_indices.len().checked_mul(t.src_indices.len()) != Some(t.matrix.len()) {
                return Err(invalid(OP, "dense descriptor shape mismatch"));
            }
            validate_indices(&t.src_indices, src, OP)?;
            validate_indices(&t.dst_indices, dst, OP)?;
            if t.matrix
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(invalid(OP, "nonfinite dense descriptor"));
            }
            Ok(())
        }
        for (i, level) in levels.iter().enumerate() {
            let clusters = level.t_transfers.len();
            if level.sphere_points == 0
                || clusters != level.s_transfers.len()
                || (n != 0 && clusters == 0)
            {
                return Err(invalid(OP, "invalid level points or T/S cluster counts"));
            }
            let current = clusters
                .checked_mul(level.sphere_points)
                .ok_or_else(|| invalid(OP, "level extent overflow"))?;
            current
                .checked_mul(size_of::<Complex64>())
                .ok_or_else(|| invalid(OP, "level byte extent overflow"))?;
            let next_level = levels.get(i + 1);
            let next_points = next_level.map_or(level.sphere_points, |l| l.sphere_points);
            let next_clusters = next_level.map_or(clusters, |l| l.t_transfers.len());
            let next = if next_level.is_some() {
                next_clusters
                    .checked_mul(next_points)
                    .ok_or_else(|| invalid(OP, "adjacent extent overflow"))?
            } else {
                n
            };
            // Check even inactive fallback descriptors before allocating or JIT.
            for t in &level.t_transfers {
                dense(t, next, current)?;
            }
            for t in &level.s_transfers {
                dense(t, current, next)?;
            }
            for (up, transfers) in [
                (true, &level.t_phase_transfers),
                (false, &level.s_phase_transfers),
            ] {
                for t in transfers {
                    let (src, dst) = if up {
                        (next_clusters, clusters)
                    } else {
                        (clusters, next_clusters)
                    };
                    if next_level.is_none()
                        || t.source_cluster >= src
                        || t.destination_cluster >= dst
                        || t.phase.len() != level.sphere_points.min(next_points)
                        || t.phase
                            .iter()
                            .any(|z| !z.re.is_finite() || !z.im.is_finite())
                    {
                        return Err(invalid(OP, "invalid phase descriptor"));
                    }
                }
            }
            for t in &level.translations {
                if t.source_cluster >= clusters
                    || t.field_cluster >= clusters
                    || t.diagonal.len() != level.sphere_points
                    || t.diagonal
                        .iter()
                        .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(invalid(OP, "invalid translation descriptor"));
                }
            }
        }
        for t in near {
            if t.row_indices.len().checked_mul(t.col_indices.len()) != Some(t.matrix.len()) {
                return Err(invalid(OP, "near block shape mismatch"));
            }
            validate_indices(&t.row_indices, n, OP)?;
            validate_indices(&t.col_indices, n, OP)?;
            if t.matrix
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(invalid(OP, "nonfinite near coefficient"));
            }
        }
        Ok(())
    }
    pub(super) fn new(
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        levels: &[CudaMlfmmLevelC64Input],
        near: &[CudaMlfmmNearBlockC64Input],
    ) -> BackendResult<Self> {
        Self::validate_inputs(n, levels, near)?;
        if size_of::<usize>() != 8 {
            return Err(invalid(OP, "batched CUDA metadata requires 64-bit usize"));
        }
        pool.backend().check_pending_error()?;
        if pool.backend().stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(OP, "prepare batched plans before capture"));
        }
        let ptx = crate::backend::catch_backend_panic(OP, || {
            cudarc::nvrtc::compile_ptx(include_str!("kernels/mlfmm_batched.cu"))
        })?
        .map_err(failed)?;
        let module = pool.backend().context().load_module(ptx).map_err(failed)?;
        let dense_kernel = Arc::new(module.load_function("mlfmm_dense_rows").map_err(failed)?);
        let translation_kernel = Arc::new(
            module
                .load_function("mlfmm_translation_rows")
                .map_err(failed)?,
        );
        let level_rows = levels
            .iter()
            .map(|l| {
                l.sphere_points
                    .checked_mul(l.t_transfers.len())
                    .ok_or_else(|| invalid(OP, "level extent overflow"))
            })
            .collect::<BackendResult<Vec<_>>>()?;
        let mut t = Vec::new();
        let mut s = Vec::new();
        let mut translations = Vec::new();
        for (i, level) in levels.iter().enumerate() {
            let next = level_rows.get(i + 1).copied().unwrap_or(n);
            let next_points = levels
                .get(i + 1)
                .map_or(level.sphere_points, |l| l.sphere_points);
            let tp = if i + 1 < levels.len() && !level.t_phase_transfers.is_empty() {
                Some(phase_transfers(
                    &level.t_phase_transfers,
                    next_points,
                    level.sphere_points,
                )?)
            } else {
                None
            };
            let sp = if i + 1 < levels.len() && !level.s_phase_transfers.is_empty() {
                Some(phase_transfers(
                    &level.s_phase_transfers,
                    level.sphere_points,
                    next_points,
                )?)
            } else {
                None
            };
            t.push(DenseBatch::new(
                pool,
                next,
                level_rows[i],
                tp.as_deref().unwrap_or(&level.t_transfers),
            )?);
            s.push(DenseBatch::new(
                pool,
                level_rows[i],
                next,
                sp.as_deref().unwrap_or(&level.s_transfers),
            )?);
            translations.push(TranslationBatch::new(
                pool,
                level.t_transfers.len(),
                level.sphere_points,
                &level.translations,
            )?);
        }
        let near = near
            .iter()
            .map(|b| CudaMlfmmTransferC64Input {
                matrix: b.matrix.clone(),
                src_indices: b.col_indices.clone(),
                dst_indices: b.row_indices.clone(),
            })
            .collect::<Vec<_>>();
        let near = DenseBatch::new(pool, n, n, &near)?;
        let workspace = Mutex::new(Self::workspace(pool, n, &level_rows, 1)?);
        Ok(Self {
            dense_kernel,
            translation_kernel,
            t,
            s,
            translations,
            near,
            level_rows,
            workspace,
        })
    }
    fn workspace(
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        levels: &[usize],
        rhs: usize,
    ) -> BackendResult<Workspace> {
        let mut multipoles = Vec::new();
        let mut locals = Vec::new();
        for &rows in levels {
            let count = rows
                .checked_mul(rhs)
                .ok_or_else(|| invalid(OP, "block workspace overflow"))?;
            multipoles.push(pool.try_alloc(count)?);
            locals.push(pool.try_alloc(count)?);
        }
        let count = n
            .checked_mul(rhs)
            .ok_or_else(|| invalid(OP, "block result overflow"))?;
        Ok(Workspace {
            rhs,
            multipoles,
            locals,
            result: pool.try_alloc(count)?,
        })
    }
    pub(super) fn reserve(
        &self,
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        rhs: usize,
    ) -> BackendResult<()> {
        pool.backend().check_pending_error()?;
        if pool.backend().stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(OP, "reserve block scratch before capture"));
        }
        let mut w = self.workspace.lock().map_err(failed)?;
        if w.rhs != rhs {
            *w = Self::workspace(pool, n, &self.level_rows, rhs)?;
        }
        Ok(())
    }
    pub(super) fn apply(
        &self,
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        rhs: usize,
        input: &CudaBuffer<Complex64>,
        output: &mut CudaBuffer<Complex64>,
        transpose: Transpose,
        include_near: bool,
        include_far: bool,
    ) -> BackendResult<()> {
        let count = n
            .checked_mul(rhs)
            .ok_or_else(|| invalid(OP, "block extent overflow"))?;
        if input.len() != count || output.len() != count {
            return Err(invalid(
                OP,
                "block lengths do not match dimension times RHS",
            ));
        }
        let backend = pool.backend();
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(
                OP,
                "checked publication cannot execute during capture",
            ));
        }
        for buffer in [input, &*output] {
            if count > 0
                && buffer.raw().is_none_or(|raw| {
                    !Arc::ptr_eq(raw.stream(), backend.stream())
                        || count.checked_mul(size_of::<Complex64>()) != Some(raw.len())
                })
            {
                return Err(invalid(OP, "block allocation extent or stream mismatch"));
            }
        }
        backend.try_fmm_action_preflight()?;
        if count == 0 {
            return Ok(());
        }
        let action = match transpose {
            Transpose::NoTrans => Action::Forward,
            Transpose::Trans => Action::Transpose,
            Transpose::ConjTrans => Action::Hermitian,
        };
        let mut w = self.workspace.lock().map_err(failed)?;
        if w.rhs != rhs {
            *w = Self::workspace(pool, n, &self.level_rows, rhs)?;
        }
        self.enqueue(
            backend,
            action,
            rhs,
            input,
            &mut w,
            include_near,
            include_far,
        )?;
        // No caller-visible copy occurs until all hierarchy launches complete.
        backend.try_synchronize()?;
        backend.try_copy_d2d(w.result.raw(), output)
    }
    // Only retained, unpublished scratch may be passed here. The checked caller
    // holds its workspace guard through observation/publication; no stage exposes
    // a caller output or arbitrary closure, and no capture is inferred.
    fn enqueue(
        &self,
        backend: &CudaBackend,
        action: Action,
        rhs: usize,
        input: &CudaBuffer<Complex64>,
        w: &mut Workspace,
        include_near: bool,
        include_far: bool,
    ) -> BackendResult<()> {
        // Every reusable array is reset even after a failed prior action. The
        // mutex remains held through the public observation/publication boundary.
        if include_far {
            for b in &mut w.multipoles {
                self.zero(backend, b)?;
            }
            for b in &mut w.locals {
                self.zero(backend, b)?;
            }
        }
        self.zero(backend, &mut w.result)?;
        if include_near {
            self.near.launch(
                backend,
                &self.dense_kernel,
                action,
                rhs,
                input,
                &mut w.result,
            )?;
        }
        if include_far && self.level_rows.len() > 1 {
            let last = self.level_rows.len() - 1;
            if action_is_forward(action) {
                self.t[last].launch(
                    backend,
                    &self.dense_kernel,
                    action,
                    rhs,
                    input,
                    &mut w.multipoles[last],
                )?;
                for i in (0..last).rev() {
                    let (a, b) = w.multipoles.split_at_mut(i + 1);
                    self.t[i].launch(
                        backend,
                        &self.dense_kernel,
                        action,
                        rhs,
                        b[0].raw(),
                        &mut a[i],
                    )?;
                }
                for i in 0..=last {
                    let Workspace {
                        multipoles, locals, ..
                    } = &mut *w;
                    self.translations[i].launch(
                        backend,
                        &self.translation_kernel,
                        action,
                        rhs,
                        &multipoles[i],
                        &mut locals[i],
                    )?;
                }
                for i in 0..last {
                    let (a, b) = w.locals.split_at_mut(i + 1);
                    self.s[i].launch(
                        backend,
                        &self.dense_kernel,
                        action,
                        rhs,
                        a[i].raw(),
                        &mut b[0],
                    )?;
                }
                let Workspace { locals, result, .. } = &mut *w;
                self.s[last].launch(
                    backend,
                    &self.dense_kernel,
                    action,
                    rhs,
                    locals[last].raw(),
                    result,
                )?;
            } else {
                self.s[last].launch(
                    backend,
                    &self.dense_kernel,
                    action,
                    rhs,
                    input,
                    &mut w.locals[last],
                )?;
                for i in (0..last).rev() {
                    let (a, b) = w.locals.split_at_mut(i + 1);
                    self.s[i].launch(
                        backend,
                        &self.dense_kernel,
                        action,
                        rhs,
                        b[0].raw(),
                        &mut a[i],
                    )?;
                }
                for i in 0..=last {
                    let Workspace {
                        multipoles, locals, ..
                    } = &mut *w;
                    self.translations[i].launch(
                        backend,
                        &self.translation_kernel,
                        action,
                        rhs,
                        &locals[i],
                        &mut multipoles[i],
                    )?;
                }
                for i in 0..last {
                    let (a, b) = w.multipoles.split_at_mut(i + 1);
                    self.t[i].launch(
                        backend,
                        &self.dense_kernel,
                        action,
                        rhs,
                        a[i].raw(),
                        &mut b[0],
                    )?;
                }
                let Workspace {
                    multipoles, result, ..
                } = &mut *w;
                self.t[last].launch(
                    backend,
                    &self.dense_kernel,
                    action,
                    rhs,
                    multipoles[last].raw(),
                    result,
                )?;
            }
        }
        Ok(())
    }
    fn zero(
        &self,
        backend: &CudaBackend,
        buffer: &mut Buffer<Complex64, CudaBackend>,
    ) -> BackendResult<()> {
        let count = buffer.len();
        backend.try_fmm_zero_c64_view(buffer.raw_mut(), BufferView::contiguous(0, count))
    }
}
