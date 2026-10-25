//! Benchmark-only fused vector PCG with ordinary host scalar control.

// Rust guideline compliant 2026-02-21
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use sonium_compute::{
    Backend, Buffer, CudaBackend, CudaBuffer, DeviceBufferLike, MemoryPool, PersistentDeviceCsr,
    ReductionMode,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn cuda_error(error: impl std::fmt::Debug) -> Box<dyn std::error::Error> {
    format!("{error:?}").into()
}

pub(super) struct HostScalarPcg<'a> {
    pool: &'a MemoryPool<CudaBackend>,
    matrix: PersistentDeviceCsr<CudaBackend, f64>,
    x: Buffer<f64, CudaBackend>,
    r: Buffer<f64, CudaBackend>,
    z: Buffer<f64, CudaBackend>,
    p: Buffer<f64, CudaBackend>,
    q: Buffer<f64, CudaBackend>,
    inverse: Buffer<f64, CudaBackend>,
    partial: Buffer<f64, CudaBackend>,
    summary: Buffer<f64, CudaBackend>,
    vectors: CudaFunction,
    direction: CudaFunction,
    reduce: CudaFunction,
}
impl<'a> HostScalarPcg<'a> {
    pub(super) fn new(
        pool: &'a MemoryPool<CudaBackend>,
        matrix: PersistentDeviceCsr<CudaBackend, f64>,
        inverse: &[f64],
    ) -> Result<Self> {
        let n = matrix.n();
        if n == 0
            || matrix.m() != n
            || inverse.len() != n
            || inverse.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err("invalid benchmark matrix/inverse".into());
        }
        // Reuse the exact v2 vector/reduction math, replacing device scalar/control
        // access with a host alpha argument. The zero-start experiment can admit
        // r=b directly. No scalar H2D uploads or local control arrays are inserted.
        let original = include_str!("../../src/cuda/kernels/pcg_fused.cu");
        let prefix = original
            .split("template<class T> __device__ void pcg_dot")
            .next()
            .ok_or("vector source missing")?;
        let source = prefix
            .replace(
                "const T* inverse, const double* s, const int* c, double* partial",
                "const T* inverse, double alpha, double* partial",
            )
            .replace("    if (c[0] != 0) return;\n", "")
            .replace("T a = (T)s[1];", "T a = (T)alpha;")
            .replace("ri = b[i] - q[i];", "ri = b[i];");
        if source.contains("s[1]") || source.contains("if (c[0] != 0) return") {
            return Err("v2 source layout changed; audit benchmark adaptation".into());
        }
        let source = format!("{source}\n{}", include_str!("kernels.cu"));
        let ptx = cudarc::nvrtc::compile_ptx(source).map_err(cuda_error)?;
        let backend = pool.backend();
        let module = backend.context().load_module(ptx).map_err(cuda_error)?;
        let mut value = Self {
            pool,
            matrix,
            x: pool.try_alloc(n)?,
            r: pool.try_alloc(n)?,
            z: pool.try_alloc(n)?,
            p: pool.try_alloc(n)?,
            q: pool.try_alloc(n)?,
            inverse: pool.try_alloc(n)?,
            partial: pool.try_alloc(n.div_ceil(256) * 3)?,
            summary: pool.try_alloc(3)?,
            vectors: module.load_function("host_vectors").map_err(cuda_error)?,
            direction: module.load_function("host_direction").map_err(cuda_error)?,
            reduce: module.load_function("host_reduce").map_err(cuda_error)?,
        };
        backend.try_copy_h2d(inverse, value.inverse.raw_mut())?;
        // Warm the same retained vendor descriptor before any measurements.
        value
            .matrix
            .try_apply(backend, value.p.raw(), value.q.raw_mut())?;
        backend.try_synchronize()?;
        Ok(value)
    }
    pub(super) fn solve(
        &mut self,
        b: &CudaBuffer<f64>,
        tolerance: f64,
        maximum: usize,
    ) -> Result<(usize, i32, f64)> {
        let backend = self.pool.backend();
        if b.len() != self.matrix.n()
            || b.raw()
                .is_none_or(|raw| !std::sync::Arc::ptr_eq(raw.stream(), backend.stream()))
            || !tolerance.is_finite()
            || tolerance <= 0.0
        {
            return Err("invalid resident RHS or tolerance".into());
        }
        // All construction inputs and calls are private to this benchmark. This
        // phase accepts the same resident nonzero RHS and zero guess as baseline.
        if !backend.try_zero_native(self.x.raw_mut())? {
            return Err("native zero unavailable".into());
        }
        self.vectors(b, 0.0, 1)?;
        let mut values = self.reduce()?;
        let bnorm = values[2];
        if !bnorm.is_finite() || !values[1].is_finite() {
            return Err("nonfinite initial norm".into());
        }
        let threshold = tolerance * if bnorm == 0.0 { 1.0 } else { bnorm };
        if values[1] <= threshold {
            return Ok((0, 1, values[1]));
        }
        let mut rho = values[0];
        if !rho.is_finite() || rho <= 0.0 {
            return Err("invalid initial rho".into());
        }
        for iteration in 0..maximum {
            self.matrix
                .try_apply(backend, self.p.raw(), self.q.raw_mut())?;
            // This is intentionally an ordinary host-returning reduction. Alpha,
            // beta, curvature and stopping never live in a device control record.
            let pq = backend.try_dot_with_mode(ReductionMode::Fast, self.p.raw(), self.q.raw())?;
            if !pq.is_finite() || pq <= 0.0 {
                return Err("nonpositive/nonfinite curvature".into());
            }
            let alpha = rho / pq;
            if !alpha.is_finite() {
                return Err("nonfinite alpha".into());
            }
            self.vectors(b, alpha, 0)?;
            values = self.reduce()?;
            if !values[0].is_finite() || !values[1].is_finite() {
                return Err("nonfinite fused reduction".into());
            }
            if values[1] <= threshold {
                return Ok((
                    iteration + 1,
                    1,
                    values[1] / if bnorm == 0.0 { 1.0 } else { bnorm },
                ));
            }
            if values[0] <= 0.0 {
                return Err("nonpositive rho".into());
            }
            let beta = values[0] / rho;
            rho = values[0];
            if !beta.is_finite() {
                return Err("nonfinite beta".into());
            }
            self.direction(beta)?;
        }
        Ok((
            maximum,
            4,
            values[1] / if bnorm == 0.0 { 1.0 } else { bnorm },
        ))
    }
    fn vectors(&mut self, b: &CudaBuffer<f64>, alpha: f64, initial: i32) -> Result<()> {
        let n = self.matrix.n() as u32;
        // SAFETY: the private caller supplies the n-entry resident RHS on this
        // backend. All other vectors are distinct n-entry pool buffers. ABI is
        // f64, partials have 3*ceil(n/256) entries and block size is fixed at 256.
        unsafe {
            self.pool
                .backend()
                .stream()
                .launch_builder(&self.vectors)
                .arg(&n)
                .arg(b.raw().ok_or("missing RHS")?)
                .arg(self.x.raw_mut().raw_mut().ok_or("missing x")?)
                .arg(self.r.raw_mut().raw_mut().ok_or("missing r")?)
                .arg(self.z.raw_mut().raw_mut().ok_or("missing z")?)
                .arg(self.p.raw_mut().raw_mut().ok_or("missing p")?)
                .arg(self.q.raw().raw().ok_or("missing q")?)
                .arg(self.inverse.raw().raw().ok_or("missing inverse")?)
                .arg(&alpha)
                .arg(self.partial.raw_mut().raw_mut().ok_or("missing partials")?)
                .arg(&initial)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_error)?;
        }
        Ok(())
    }
    fn reduce(&mut self) -> Result<[f64; 3]> {
        let blocks = self.matrix.n().div_ceil(256) as u32;
        // SAFETY: one 256-thread block reduces exactly the prepared partial span
        // into three private f64 outputs. All lanes reach every shared barrier.
        unsafe {
            self.pool
                .backend()
                .stream()
                .launch_builder(&self.reduce)
                .arg(&blocks)
                .arg(self.partial.raw().raw().ok_or("missing partials")?)
                .arg(self.summary.raw_mut().raw_mut().ok_or("missing summary")?)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_error)?;
        }
        let mut values = [0.0; 3];
        self.pool
            .backend()
            .try_copy_d2h(self.summary.raw(), &mut values)?;
        Ok(values)
    }
    fn direction(&mut self, beta: f64) -> Result<()> {
        let n = self.matrix.n() as u32;
        // SAFETY: private n-entry vectors on the same stream with f64 ABI. Beta
        // is copied as a CUDA launch argument, not an extra device allocation.
        unsafe {
            self.pool
                .backend()
                .stream()
                .launch_builder(&self.direction)
                .arg(&n)
                .arg(self.z.raw().raw().ok_or("missing z")?)
                .arg(self.p.raw_mut().raw_mut().ok_or("missing p")?)
                .arg(&beta)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_error)?;
        }
        Ok(())
    }
    pub(super) fn download(&self, output: &mut [f64]) -> Result<()> {
        self.pool.backend().try_copy_d2h(self.x.raw(), output)?;
        Ok(())
    }
}
