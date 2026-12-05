//! Target-owned two-stage block H-matrix action with shared coefficient arenas.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::BufferElement;
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};

const OP: &str = "cuda_hmatrix_batched";
const THREADS: usize = 128;
fn invalid(reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument {
        operation: OP,
        reason: reason.into(),
    }
}
fn failed(error: impl std::fmt::Debug) -> BackendError {
    BackendError::OperationFailed {
        operation: OP,
        reason: format!("{error:?}"),
    }
}
fn extend<T: Copy>(to: &mut Vec<T>, from: &[T]) -> BackendResult<usize> {
    let start = to.len();
    start
        .checked_add(from.len())
        .ok_or_else(|| invalid("host arena extent overflow"))?;
    to.try_reserve(from.len()).map_err(failed)?;
    to.extend_from_slice(from);
    Ok(start)
}
fn table<const K: usize>(rows: Vec<Vec<[usize; K]>>) -> BackendResult<(Vec<usize>, Vec<usize>)> {
    let mut offsets = Vec::new();
    offsets
        .try_reserve(
            rows.len()
                .checked_add(1)
                .ok_or_else(|| invalid("row table overflow"))?,
        )
        .map_err(failed)?;
    let mut terms = Vec::new();
    offsets.push(0);
    for row in rows {
        for task in row {
            extend(&mut terms, &task)?;
        }
        offsets.push(terms.len() / K);
    }
    if terms.is_empty() {
        terms.push(0);
    }
    Ok((offsets, terms))
}
fn push<const K: usize>(row: &mut Vec<[usize; K]>, task: [usize; K]) -> BackendResult<()> {
    row.try_reserve(1).map_err(failed)?;
    row.push(task);
    Ok(())
}
fn row_table<const K: usize>(n: usize) -> BackendResult<Vec<Vec<[usize; K]>>> {
    let mut rows = Vec::new();
    rows.try_reserve(n).map_err(failed)?;
    rows.resize_with(n, Vec::new);
    Ok(rows)
}
fn raw<T: BufferElement>(buffer: &Buffer<T, CudaBackend>) -> BackendResult<&CudaSlice<u8>> {
    buffer
        .raw()
        .raw()
        .ok_or_else(|| invalid("missing prepared device storage"))
}
fn configuration(n: usize) -> BackendResult<LaunchConfig> {
    let blocks = n.div_ceil(THREADS);
    if blocks > i32::MAX as usize {
        return Err(invalid("CUDA x-grid extent overflow"));
    }
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    })
}
struct Plan {
    dense_offsets: Buffer<usize, CudaBackend>,
    dense: Buffer<usize, CudaBackend>,
    low_offsets: Buffer<usize, CudaBackend>,
    low: Buffer<usize, CudaBackend>,
    projections: Buffer<usize, CudaBackend>,
}
struct HostPlan {
    dense: Vec<Vec<[usize; 4]>>,
    low: Vec<Vec<[usize; 3]>>,
    projections: Vec<usize>,
}
impl HostPlan {
    fn new(n: usize) -> BackendResult<Self> {
        Ok(Self {
            dense: row_table(n)?,
            low: row_table(n)?,
            projections: Vec::new(),
        })
    }
    fn upload(self, pool: &MemoryPool<CudaBackend>) -> BackendResult<Plan> {
        let (dense_offsets, dense) = table(self.dense)?;
        let (low_offsets, low) = table(self.low)?;
        let projections = if self.projections.is_empty() {
            vec![0]
        } else {
            self.projections
        };
        Ok(Plan {
            dense_offsets: upload(pool, &dense_offsets, "batched dense offsets")?,
            dense: upload(pool, &dense, "batched dense tasks")?,
            low_offsets: upload(pool, &low_offsets, "batched low-rank offsets")?,
            low: upload(pool, &low, "batched low-rank tasks")?,
            projections: upload(pool, &projections, "batched projection tasks")?,
        })
    }
}
struct Scratch {
    width: usize,
    result: Buffer<Complex64, CudaBackend>,
    projection: Buffer<Complex64, CudaBackend>,
}
pub(super) struct Batched {
    n: usize,
    total_rank: usize,
    coefficients: Buffer<Complex64, CudaBackend>,
    indices: Buffer<i32, CudaBackend>,
    forward: Plan,
    reverse: Plan,
    project: CudaFunction,
    combine: CudaFunction,
    scratch: Mutex<Scratch>,
}
impl Batched {
    pub(super) fn new(
        pool: &MemoryPool<CudaBackend>,
        n: usize,
        dense: Vec<CudaDenseBlockC64Input>,
        low: Vec<CudaLowRankBlockC64Input>,
    ) -> BackendResult<Self> {
        // usize is a supported BufferElement; its device ABI must match the
        // kernels' explicit unsigned-long-long descriptor representation.
        if std::mem::size_of::<usize>() != 8 || n > i32::MAX as usize {
            return Err(invalid(
                "64-bit descriptors and signed-i32 dimension required",
            ));
        }
        let backend = pool.backend();
        backend.check_pending_error()?;
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(
                "batched preparation cannot allocate during capture",
            ));
        }
        // These irreducible row offsets and scalar-view buffers alone must fit;
        // reject before constructing O(n) host tables on impossible inputs.
        let mut minimum = n
            .checked_mul(68)
            .and_then(|x| x.checked_add(32))
            .ok_or_else(|| invalid("minimum descriptor storage overflow"))?;
        for block in &dense {
            let indices = block
                .row_indices
                .len()
                .checked_add(block.col_indices.len())
                .ok_or_else(|| invalid("dense index count overflow"))?;
            let bytes = block
                .matrix
                .len()
                .checked_mul(16)
                .and_then(|x| indices.checked_mul(36).and_then(|y| x.checked_add(y)))
                .ok_or_else(|| invalid("dense arena byte overflow"))?;
            minimum = minimum
                .checked_add(bytes)
                .ok_or_else(|| invalid("descriptor byte overflow"))?;
        }
        for block in &low {
            if block.row_indices.is_empty() || block.col_indices.is_empty() {
                continue;
            }
            let indices = block
                .row_indices
                .len()
                .checked_add(block.col_indices.len())
                .ok_or_else(|| invalid("factor index count overflow"))?;
            let bytes = block
                .u
                .len()
                .checked_add(block.v.len())
                .and_then(|x| x.checked_mul(16))
                .and_then(|x| {
                    indices
                        .checked_mul(if block.rank == 0 { 4 } else { 28 })
                        .and_then(|y| x.checked_add(y))
                })
                .and_then(|x| block.rank.checked_mul(64).and_then(|y| x.checked_add(y)))
                .ok_or_else(|| invalid("factor arena byte overflow"))?;
            minimum = minimum
                .checked_add(bytes)
                .ok_or_else(|| invalid("descriptor byte overflow"))?;
        }
        let in_use = pool.bytes_in_use();
        if minimum > pool.cap_bytes().saturating_sub(in_use) {
            return Err(crate::OomError::QuotaExceeded {
                requested: minimum,
                in_use,
                cap: pool.cap_bytes(),
            }
            .into());
        }
        let mut forward = HostPlan::new(n)?;
        let mut reverse = HostPlan::new(n)?;
        let mut coefficients = Vec::new();
        let mut indices = Vec::new();
        let mut total_rank = 0usize;
        for (id, b) in dense.into_iter().enumerate() {
            let nr = b.row_indices.len();
            let nc = b.col_indices.len();
            if nr.checked_mul(nc) != Some(b.matrix.len()) {
                return Err(invalid("dense shape mismatch"));
            }
            let rows = checked_indices(n, &b.row_indices, OP, id, "row")?;
            let cols = checked_indices(n, &b.col_indices, OP, id, "column")?;
            validate_finite(&b.matrix, OP, id)?;
            let a = extend(&mut coefficients, &b.matrix)?;
            let ri = extend(&mut indices, &rows)?;
            let ci = extend(&mut indices, &cols)?;
            for (r, &global) in b.row_indices.iter().enumerate() {
                push(&mut forward.dense[global], [a + r * nc, ci, nc, 1])?;
            }
            for (c, &global) in b.col_indices.iter().enumerate() {
                push(&mut reverse.dense[global], [a + c, ri, nr, nc])?;
            }
        }
        for (id, b) in low.into_iter().enumerate() {
            let nr = b.row_indices.len();
            let nc = b.col_indices.len();
            let rank = b.rank;
            if nr.checked_mul(rank) != Some(b.u.len()) || nc.checked_mul(rank) != Some(b.v.len()) {
                return Err(invalid("factor shape mismatch"));
            }
            let rows = checked_indices(n, &b.row_indices, OP, id, "row")?;
            let cols = checked_indices(n, &b.col_indices, OP, id, "column")?;
            validate_finite(&b.u, OP, id)?;
            validate_finite(&b.v, OP, id)?;
            if nr == 0 || nc == 0 {
                continue;
            }
            let end = total_rank
                .checked_add(rank)
                .ok_or_else(|| invalid("rank arena overflow"))?;
            let u = extend(&mut coefficients, &b.u)?;
            let v = extend(&mut coefficients, &b.v)?;
            let ri = extend(&mut indices, &rows)?;
            let ci = extend(&mut indices, &cols)?;
            for r in 0..rank {
                extend(&mut forward.projections, &[v + r, ci, nc, rank])?;
                extend(&mut reverse.projections, &[u + r, ri, nr, rank])?;
            }
            if rank > 0 {
                for (r, &global) in b.row_indices.iter().enumerate() {
                    push(&mut forward.low[global], [u + r * rank, total_rank, rank])?;
                }
                for (c, &global) in b.col_indices.iter().enumerate() {
                    push(&mut reverse.low[global], [v + c * rank, total_rank, rank])?;
                }
            }
            total_rank = end;
        }
        if coefficients.is_empty() {
            coefficients.push(Complex64::default());
        }
        if indices.is_empty() {
            indices.push(0);
        }
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("kernels/hmatrix_batched.cu"))
            .map_err(failed)?;
        let module = pool
            .backend()
            .stream()
            .context()
            .load_module(ptx)
            .map_err(failed)?;
        let project = module.load_function("hmatrix_project").map_err(failed)?;
        let combine = module.load_function("hmatrix_combine").map_err(failed)?;
        Ok(Self {
            n,
            total_rank,
            coefficients: upload(pool, &coefficients, "batched coefficient arena")?,
            indices: upload(pool, &indices, "batched global indices")?,
            forward: forward.upload(pool)?,
            reverse: reverse.upload(pool)?,
            project,
            combine,
            scratch: Mutex::new(Scratch {
                width: 0,
                result: pool.try_alloc(0)?,
                projection: pool.try_alloc(0)?,
            }),
        })
    }
    fn resize(
        &self,
        pool: &MemoryPool<CudaBackend>,
        rhs: usize,
        s: &mut Scratch,
    ) -> BackendResult<()> {
        if rhs <= s.width {
            return Ok(());
        }
        let n = self
            .n
            .checked_mul(rhs)
            .ok_or_else(|| invalid("result block overflow"))?;
        let r = self
            .total_rank
            .checked_mul(rhs)
            .ok_or_else(|| invalid("projection block overflow"))?;
        let result = pool.try_alloc(n)?;
        let projection = pool.try_alloc(r)?;
        s.result = result;
        s.projection = projection;
        s.width = rhs;
        Ok(())
    }
    pub(super) fn reserve(&self, pool: &MemoryPool<CudaBackend>, rhs: usize) -> BackendResult<()> {
        pool.backend()
            .try_require_no_capture("cuda_hmatrix_reserve_batched_rhs")?;
        let mut s = self.scratch.lock().map_err(failed)?;
        self.resize(pool, rhs, &mut s)
    }
    pub(super) fn apply(
        &self,
        pool: &MemoryPool<CudaBackend>,
        rhs: usize,
        input: &CudaBuffer<Complex64>,
        output: &mut CudaBuffer<Complex64>,
        action: HMatrixAction,
    ) -> BackendResult<()> {
        let backend = pool.backend();
        let count = self
            .n
            .checked_mul(rhs)
            .ok_or_else(|| invalid("block extent overflow"))?;
        for b in [input, &*output] {
            if b.len() != count
                || (count > 0
                    && b.raw().is_none_or(|a| {
                        !Arc::ptr_eq(a.stream(), backend.stream())
                            || count.checked_mul(16) != Some(a.len())
                    }))
            {
                return Err(invalid("block dimension, allocation or stream mismatch"));
            }
        }
        if count == 0 {
            return Ok(());
        }
        if backend.stream().capture_status().map_err(failed)?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Err(invalid(
                "checked batched action cannot synchronize inside capture",
            ));
        }
        backend.try_fmm_action_preflight()?;
        let mut s = self.scratch.lock().map_err(failed)?;
        self.resize(pool, rhs, &mut s)?;
        let plan = if matches!(action, HMatrixAction::Forward) {
            &self.forward
        } else {
            &self.reverse
        };
        let conjugate = u32::from(matches!(action, HMatrixAction::Hermitian));
        let input = input
            .raw()
            .ok_or_else(|| invalid("missing input storage"))?;
        let Scratch {
            result, projection, ..
        } = &mut *s;
        if self.total_rank > 0 {
            let config = configuration(
                self.total_rank
                    .checked_mul(rhs)
                    .ok_or_else(|| invalid("projection launch overflow"))?,
            )?;
            let projection_raw = projection
                .raw_mut()
                .raw_mut()
                .ok_or_else(|| invalid("missing projection storage"))?;
            backend.record_custom_kernel_launch();
            // SAFETY: checked host task construction validates every coefficient,
            // input index and extent. Caller stream/extent is checked above, and
            // scratch is mutex-owned through synchronization and publication.
            unsafe {
                backend
                    .stream()
                    .launch_builder(&self.project)
                    .arg(raw(&plan.projections)?)
                    .arg(raw(&self.coefficients)?)
                    .arg(raw(&self.indices)?)
                    .arg(input)
                    .arg(projection_raw)
                    .arg(&self.n)
                    .arg(&self.total_rank)
                    .arg(&rhs)
                    .arg(&conjugate)
                    .launch(config)
                    .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
            }
        }
        let config = configuration(count)?;
        let result_raw = result
            .raw_mut()
            .raw_mut()
            .ok_or_else(|| invalid("missing result storage"))?;
        // Empty projection arenas are never read by empty low-rank task lists.
        // Pass a valid arena pointer so a zero-rank operator needs no zero-sized raw allocation.
        let projection_raw = if self.total_rank > 0 {
            raw(projection)?
        } else {
            raw(&self.coefficients)?
        };
        backend.record_custom_kernel_launch();
        // SAFETY: each thread owns one output row/RHS; task offsets reference
        // validated arenas. Opposite orientations use reversed row tasks and
        // conjugate both factors only for the Hermitian action.
        unsafe {
            backend
                .stream()
                .launch_builder(&self.combine)
                .arg(raw(&plan.dense_offsets)?)
                .arg(raw(&plan.dense)?)
                .arg(raw(&plan.low_offsets)?)
                .arg(raw(&plan.low)?)
                .arg(raw(&self.coefficients)?)
                .arg(raw(&self.indices)?)
                .arg(input)
                .arg(projection_raw)
                .arg(result_raw)
                .arg(&self.n)
                .arg(&self.total_rank)
                .arg(&rhs)
                .arg(&conjugate)
                .launch(config)
                .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
        }
        backend.try_synchronize()?;
        // Only the active block is copied; retained capacity can exceed rhs.
        backend.try_copy_views_d2d(
            result.raw(),
            BufferView::contiguous(0, count),
            output,
            BufferView::contiguous(0, count),
        )
    }
}
