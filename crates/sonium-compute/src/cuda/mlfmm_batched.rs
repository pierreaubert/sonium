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

enum RowPlan {
    Narrow {
        offsets: Buffer<u32, CudaBackend>,
        tasks: Buffer<u32, CudaBackend>,
    },
    Wide {
        offsets: Buffer<usize, CudaBackend>,
        tasks: Buffer<usize, CudaBackend>,
    },
}

impl RowPlan {
    fn upload(
        pool: &MemoryPool<CudaBackend>,
        offsets: &[usize],
        tasks: &[usize],
    ) -> BackendResult<Self> {
        if offsets.last().copied().unwrap_or(0) > u32::MAX as usize
            || tasks.iter().any(|&word| word > u32::MAX as usize)
        {
            return Ok(Self::Wide {
                offsets: upload(pool, offsets)?,
                tasks: upload(pool, tasks)?,
            });
        }
        let narrow = |words: &[usize]| {
            let mut packed = Vec::new();
            packed.try_reserve_exact(words.len()).map_err(failed)?;
            packed.extend(words.iter().map(|&word| word as u32));
            upload(pool, &packed)
        };
        Ok(Self::Narrow {
            offsets: narrow(offsets)?,
            tasks: narrow(tasks)?,
        })
    }

    fn kernel_args(&self) -> BackendResult<(&CudaSlice<u8>, &CudaSlice<u8>, u32)> {
        match self {
            Self::Narrow { offsets, tasks } => Ok((raw(offsets)?, raw(tasks)?, 1)),
            Self::Wide { offsets, tasks } => Ok((raw(offsets)?, raw(tasks)?, 0)),
        }
    }
}
enum DeviceCoefficients {
    Full(Buffer<Complex64, CudaBackend>),
    Single(Buffer<num_complex::Complex32, CudaBackend>),
}

impl DeviceCoefficients {
    fn upload(
        pool: &MemoryPool<CudaBackend>,
        values: &[Complex64],
        precision: CudaMlfmmCoefficientPrecision,
    ) -> BackendResult<Self> {
        match precision {
            CudaMlfmmCoefficientPrecision::F64 => upload(pool, values).map(Self::Full),
            CudaMlfmmCoefficientPrecision::F32 => {
                let mut packed = Vec::new();
                packed.try_reserve_exact(values.len()).map_err(failed)?;
                for value in values {
                    let z = num_complex::Complex32::new(value.re as f32, value.im as f32);
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(invalid(OP, "MLFMM coefficient exceeds finite f32 range"));
                    }
                    packed.push(z);
                }
                upload(pool, &packed).map(Self::Single)
            }
        }
    }

    fn raw(&self) -> BackendResult<&CudaSlice<u8>> {
        match self {
            Self::Full(values) => raw(values),
            Self::Single(values) => raw(values),
        }
    }
}

struct DenseBatch {
    input_rows: usize,
    output_rows: usize,
    coefficients: DeviceCoefficients,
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
    RowPlan::upload(pool, &offsets, &tasks)
}
impl DenseBatch {
    fn new<'a>(
        pool: &MemoryPool<CudaBackend>,
        input_rows: usize,
        output_rows: usize,
        transfers: impl IntoIterator<Item = (&'a [Complex64], &'a [i32], &'a [i32])>,
        precision: CudaMlfmmCoefficientPrecision,
    ) -> BackendResult<Self> {
        let mut forward = host_rows::<Task>(output_rows)?;
        let mut reverse = host_rows::<Task>(input_rows)?;
        let mut coefficients = Vec::new();
        let mut indices = Vec::<u32>::new();
        // The near blocks that meet the same cluster reuse its row/column map.
        let mut index_offsets = HashMap::new();
        let mut pack_indices = |map: &'a [i32]| -> BackendResult<usize> {
            if let Some(&offset) = index_offsets.get(map) {
                return Ok(offset);
            }
            let offset = indices.len();
            indices.try_reserve(map.len()).map_err(failed)?;
            indices.extend(map.iter().map(|&index| index as u32));
            index_offsets.try_reserve(1).map_err(failed)?;
            index_offsets.insert(map, offset);
            Ok(offset)
        };
        for (matrix, src_indices, dst_indices) in transfers {
            let nr = dst_indices.len();
            let nc = src_indices.len();
            if nr.checked_mul(nc) != Some(matrix.len()) {
                return Err(invalid(OP, "dense task shape mismatch"));
            }
            validate_indices(src_indices, input_rows, OP)?;
            validate_indices(dst_indices, output_rows, OP)?;
            if matrix
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(invalid(OP, "nonfinite dense coefficient"));
            }
            let coefficient_offset = coefficients.len();
            append(&mut coefficients, matrix)?;
            let src_offset = pack_indices(src_indices)?;
            let dst_offset = pack_indices(dst_indices)?;
            for (r, &dst) in dst_indices.iter().enumerate() {
                task(
                    &mut forward[dst as usize],
                    [coefficient_offset + r * nc, src_offset, nc, 1],
                )?;
            }
            for (c, &src) in src_indices.iter().enumerate() {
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
            coefficients: DeviceCoefficients::upload(pool, &coefficients, precision)?,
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
        let (offsets, tasks, narrow) = plan.kernel_args()?;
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
                .arg(offsets)
                .arg(tasks)
                .arg(&narrow)
                .arg(raw(&self.indices)?)
                .arg(self.coefficients.raw()?)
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
struct DiagonalKey<'a>(&'a [Complex64], CudaMlfmmCoefficientPrecision);

impl DiagonalKey<'_> {
    fn bits(&self, value: &Complex64) -> [u64; 2] {
        match self.1 {
            CudaMlfmmCoefficientPrecision::F64 => [value.re.to_bits(), value.im.to_bits()],
            CudaMlfmmCoefficientPrecision::F32 => [
                u64::from((value.re as f32).to_bits()),
                u64::from((value.im as f32).to_bits()),
            ],
        }
    }
}

impl Hash for DiagonalKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for value in self.0 {
            self.bits(value).hash(state);
        }
    }
}

impl PartialEq for DiagonalKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.1 == other.1
            && self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0)
                .all(|(a, b)| self.bits(a) == other.bits(b))
    }
}

impl Eq for DiagonalKey<'_> {}

#[derive(Clone, Copy)]
struct ExpansionGrid {
    rows: usize,
    points: usize,
}

struct DiagonalBatch {
    source: ExpansionGrid,
    destination: ExpansionGrid,
    edges: usize,
    forward: RowPlan,
    reverse: RowPlan,
    coefficients: DeviceCoefficients,
}

impl DiagonalBatch {
    // Shapes, cluster indices and values are checked by validate_inputs.
    fn new<'a>(
        pool: &MemoryPool<CudaBackend>,
        source: ExpansionGrid,
        destination: ExpansionGrid,
        input: impl ExactSizeIterator<Item = (usize, usize, &'a [Complex64])>,
        precision: CudaMlfmmCoefficientPrecision,
    ) -> BackendResult<Self> {
        let mut forward = host_rows::<Task>(destination.rows / destination.points)?;
        let mut reverse = host_rows::<Task>(source.rows / source.points)?;
        let mut coefficients = Vec::new();
        let mut diagonals = HashMap::new();
        let edges = input.len();
        for (src, dst, diagonal) in input {
            // Each edge still accumulates separately. Equal displacements on
            // a regular octree can share one resident coefficient vector.
            let key = DiagonalKey(diagonal, precision);
            let slot = if let Some(&slot) = diagonals.get(&key) {
                slot
            } else {
                let slot = diagonals.len();
                diagonals.try_reserve(1).map_err(failed)?;
                append(&mut coefficients, diagonal)?;
                diagonals.insert(key, slot);
                slot
            };
            task(&mut forward[dst], [src, slot, 0, 0])?;
            task(&mut reverse[src], [dst, slot, 0, 0])?;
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
            RowPlan::upload(pool, &offsets, &edges)
        }
        if coefficients.is_empty() {
            coefficients.push(Complex64::new(0., 0.));
        }
        Ok(Self {
            source,
            destination,
            edges,
            forward: edge_rows(pool, forward)?,
            reverse: edge_rows(pool, reverse)?,
            coefficients: DeviceCoefficients::upload(pool, &coefficients, precision)?,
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
        if self.edges == 0 || rhs == 0 {
            return Ok(());
        }
        let (plan, source, destination) = if action_is_forward(action) {
            (&self.forward, self.source, self.destination)
        } else {
            (&self.reverse, self.destination, self.source)
        };
        let config = configuration(destination.rows, rhs)?;
        let conjugate = u32::from(matches!(action, Action::Hermitian));
        let (offsets, tasks, narrow) = plan.kernel_args()?;
        backend.record_custom_kernel_launch();
        // SAFETY: checked cluster ranges and coefficient lengths define disjoint
        // target rows. Caller holds the workspace lock and validates RHS extents.
        unsafe {
            backend
                .stream()
                .launch_builder(kernel)
                .arg(offsets)
                .arg(tasks)
                .arg(&narrow)
                .arg(self.coefficients.raw()?)
                .arg(
                    input
                        .raw()
                        .ok_or_else(|| invalid(OP, "missing diagonal input"))?,
                )
                .arg(
                    output
                        .raw_mut()
                        .raw_mut()
                        .ok_or_else(|| invalid(OP, "missing translation output"))?,
                )
                .arg(&source.rows)
                .arg(&destination.rows)
                .arg(&source.points)
                .arg(&destination.points)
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
    t: Vec<TransferBatch>,
    s: Vec<TransferBatch>,
    translations: Vec<DiagonalBatch>,
    near: DenseBatch,
    level_rows: Vec<usize>,
    workspace: Mutex<Workspace>,
}

enum TransferBatch {
    Dense(DenseBatch),
    Phase(DiagonalBatch),
}

impl TransferBatch {
    fn new(
        pool: &MemoryPool<CudaBackend>,
        source: ExpansionGrid,
        destination: ExpansionGrid,
        dense: &[CudaMlfmmTransferC64Input],
        phases: &[CudaMlfmmPhaseTransferC64Input],
        precision: CudaMlfmmCoefficientPrecision,
    ) -> BackendResult<Self> {
        if phases.is_empty() {
            let transfers = dense.iter().map(|t| {
                (
                    t.matrix.as_slice(),
                    t.src_indices.as_slice(),
                    t.dst_indices.as_slice(),
                )
            });
            return DenseBatch::new(pool, source.rows, destination.rows, transfers, precision)
                .map(Self::Dense);
        }
        let edges = phases
            .iter()
            .map(|p| (p.source_cluster, p.destination_cluster, p.phase.as_slice()));
        DiagonalBatch::new(pool, source, destination, edges, precision).map(Self::Phase)
    }

    fn launch(
        &self,
        backend: &CudaBackend,
        hierarchy: &BatchedHierarchy,
        action: Action,
        rhs: usize,
        input: &CudaBuffer<Complex64>,
        output: &mut Buffer<Complex64, CudaBackend>,
    ) -> BackendResult<()> {
        match self {
            Self::Dense(batch) => {
                batch.launch(backend, &hierarchy.dense_kernel, action, rhs, input, output)
            }
            Self::Phase(batch) => batch.launch(
                backend,
                &hierarchy.translation_kernel,
                action,
                rhs,
                input,
                output,
            ),
        }
    }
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
        precision: CudaMlfmmCoefficientPrecision,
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
            let source = include_str!("kernels/mlfmm_batched.cu");
            match precision {
                CudaMlfmmCoefficientPrecision::F64 => cudarc::nvrtc::compile_ptx(source),
                CudaMlfmmCoefficientPrecision::F32 => {
                    cudarc::nvrtc::compile_ptx(format!("#define COEFFICIENT_F32\n{source}"))
                }
            }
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
            let grid = ExpansionGrid {
                rows: level_rows[i],
                points: level.sphere_points,
            };
            let next = ExpansionGrid {
                rows: level_rows.get(i + 1).copied().unwrap_or(n),
                points: levels.get(i + 1).map_or(1, |l| l.sphere_points),
            };
            t.push(TransferBatch::new(
                pool,
                next,
                grid,
                &level.t_transfers,
                &level.t_phase_transfers,
                precision,
            )?);
            s.push(TransferBatch::new(
                pool,
                grid,
                next,
                &level.s_transfers,
                &level.s_phase_transfers,
                precision,
            )?);
            let edges = level
                .translations
                .iter()
                .map(|t| (t.source_cluster, t.field_cluster, t.diagonal.as_slice()));
            translations.push(DiagonalBatch::new(pool, grid, grid, edges, precision)?);
        }
        let blocks = near.iter().map(|b| {
            (
                b.matrix.as_slice(),
                b.col_indices.as_slice(),
                b.row_indices.as_slice(),
            )
        });
        let near = DenseBatch::new(pool, n, n, blocks, precision)?;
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
                self.t[last].launch(backend, self, action, rhs, input, &mut w.multipoles[last])?;
                for i in (0..last).rev() {
                    let (a, b) = w.multipoles.split_at_mut(i + 1);
                    self.t[i].launch(backend, self, action, rhs, b[0].raw(), &mut a[i])?;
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
                        multipoles[i].raw(),
                        &mut locals[i],
                    )?;
                }
                for i in 0..last {
                    let (a, b) = w.locals.split_at_mut(i + 1);
                    self.s[i].launch(backend, self, action, rhs, a[i].raw(), &mut b[0])?;
                }
                let Workspace { locals, result, .. } = &mut *w;
                self.s[last].launch(backend, self, action, rhs, locals[last].raw(), result)?;
            } else {
                self.s[last].launch(backend, self, action, rhs, input, &mut w.locals[last])?;
                for i in (0..last).rev() {
                    let (a, b) = w.locals.split_at_mut(i + 1);
                    self.s[i].launch(backend, self, action, rhs, b[0].raw(), &mut a[i])?;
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
                        locals[i].raw(),
                        &mut multipoles[i],
                    )?;
                }
                for i in 0..last {
                    let (a, b) = w.multipoles.split_at_mut(i + 1);
                    self.t[i].launch(backend, self, action, rhs, a[i].raw(), &mut b[0])?;
                }
                let Workspace {
                    multipoles, result, ..
                } = &mut *w;
                self.t[last].launch(backend, self, action, rhs, multipoles[last].raw(), result)?;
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
