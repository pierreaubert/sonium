//! Prepared residual materialization with a scaled device norm reduction.

// Rust guideline compliant 2026-02-21
use super::*;

/// Fuse residual materialization with a stable, device-output Euclidean norm.
///
/// Use the existing vendor CSR action to produce `Ax`, then overwrite it with
/// `b-Ax`. No sparse-format dispatch changes: cuSPARSE retains irregular-row
/// handling and descriptor reuse. Scratch and the f64 output norm are allocated
/// through the supplied pool during preparation. Application performs no
/// device allocation, transfer, or host synchronization. It supports f32/f64/c32/c64.
///
/// Norm accumulation uses scaled double sum-of-squares, including complex
/// magnitudes. Representable norms avoid intermediate overflow/underflow;
/// nonfinite residual components yield nonfinite norms. An unrepresentable
/// norm may still overflow, and residual subtraction itself follows `T`.
/// This is an explicit candidate, pending whole-operation dispatch evidence.
pub struct CudaResidualNorm<T: DeviceScalar> {
    stream: Arc<CudaStream>,
    dimension: usize,
    groups: u32,
    partial: Buffer<f64, CudaBackend>,
    norm: Buffer<f64, CudaBackend>,
    residual: CudaFunction,
    finish: CudaFunction,
    marker: PhantomData<T>,
}

impl<T: DeviceScalar> std::fmt::Debug for CudaResidualNorm<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaResidualNorm")
            .field("dimension", &self.dimension)
            .field("groups", &self.groups)
            .finish_non_exhaustive()
    }
}

impl<T: DeviceScalar> CudaResidualNorm<T> {
    /// Prepare kernels and quota-accounted scratch for exactly `dimension` entries.
    ///
    /// # Errors
    /// Rejects unsupported scalars, unrepresentable dimensions, pending backend
    /// errors, compilation failures, and memory quota or driver allocation errors.
    pub fn try_new(pool: &MemoryPool<CudaBackend>, dimension: usize) -> BackendResult<Self> {
        const OP: &str = "prepare_residual_norm";
        let backend = pool.backend();
        backend.check_pending_error()?;
        let suffix = if TypeId::of::<T>() == TypeId::of::<f32>() {
            "f32"
        } else if TypeId::of::<T>() == TypeId::of::<f64>() {
            "f64"
        } else if TypeId::of::<T>() == TypeId::of::<Complex32>() {
            "c32"
        } else if TypeId::of::<T>() == TypeId::of::<Complex64>() {
            "c64"
        } else {
            return Err(BackendError::Unsupported {
                backend: "cuda",
                operation: OP,
                scalar: std::any::type_name::<T>(),
            });
        };
        u64::try_from(dimension).map_err(|_| BackendError::InvalidArgument {
            operation: OP,
            reason: "dimension exceeds u64 range".into(),
        })?;
        dimension
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| BackendError::InvalidArgument {
                operation: OP,
                reason: "vector byte extent overflow".into(),
            })?;
        // A bounded grid retains moderate scratch even for beyond-cache vectors.
        // Each thread uses a grid-stride loop when more than 4096 groups exist.
        let groups = dimension.div_ceil(256).clamp(1, 4096) as u32;
        let error = |reason| BackendError::OperationFailed {
            operation: OP,
            reason,
        };
        let ptx = compile_native_ptx(None, include_str!("kernels/csr_residual_norm.cu"))
            .map_err(error)?;
        let module = backend
            .context()
            .load_module(ptx)
            .map_err(|e| error(format!("{e:?}")))?;
        let residual = module
            .load_function(&format!("sonium_residual_norm_{suffix}"))
            .map_err(|e| error(format!("{e:?}")))?;
        let finish = module
            .load_function("sonium_residual_norm_finish")
            .map_err(|e| error(format!("{e:?}")))?;
        Ok(Self {
            stream: backend.stream.clone(),
            dimension,
            groups,
            partial: pool.try_alloc::<f64>(2 * groups as usize)?,
            norm: pool.try_alloc::<f64>(1)?,
            residual,
            finish,
            marker: PhantomData,
        })
    }

    /// Overwrite `ax` with `b-Ax` and produce one resident f64 norm.
    ///
    /// The output is available through [`Self::norm`]. For zero entries it is
    /// exactly zero. Invoke this only after all operator contributions to `ax`
    /// have completed on this backend stream. Preparation must precede capture.
    ///
    /// # Errors
    /// Rejects mismatched lengths, invalid storage or foreign streams, pending
    /// backend errors, injected failures, and CUDA launch errors. A failed launch
    /// may leave residual/output incomplete; do not publish stale norm values.
    pub fn try_update(
        &mut self,
        backend: &CudaBackend,
        b: &CudaBuffer<T>,
        ax: &mut CudaBuffer<T>,
    ) -> BackendResult<()> {
        const OP: &str = "residual_norm";
        backend.check_pending_error()?;
        let invalid = |reason: &str| BackendError::InvalidArgument {
            operation: OP,
            reason: reason.into(),
        };
        fn valid<U: BufferElement>(buffer: &CudaBuffer<U>, stream: &Arc<CudaStream>) -> bool {
            match buffer.raw() {
                Some(raw) => {
                    buffer.len().checked_mul(std::mem::size_of::<U>()) == Some(raw.len())
                        && Arc::ptr_eq(raw.stream(), stream)
                }
                None => buffer.len() == 0,
            }
        }
        if b.len() != self.dimension || ax.len() != self.dimension {
            return Err(invalid("residual vector length mismatch"));
        }
        if !Arc::ptr_eq(&backend.stream, &self.stream)
            || !valid(b, &self.stream)
            || !valid(ax, &self.stream)
        {
            return Err(invalid("invalid allocation or foreign stream"));
        }
        backend.try_custom_kernel_preflight()?;
        let n = self.dimension as u64;
        let norm = self
            .norm
            .raw_mut()
            .raw_mut()
            .ok_or_else(|| invalid("missing norm"))?;
        let partial = self
            .partial
            .raw_mut()
            .raw_mut()
            .ok_or_else(|| invalid("missing partials"))?;
        if self.dimension > 0 {
            let b_raw = b.raw().ok_or_else(|| invalid("missing RHS"))?;
            let ax_raw = ax
                .raw_mut()
                .ok_or_else(|| invalid("missing operator output"))?;
            backend.record_custom_kernel_launch();
            // SAFETY: T selects the matching kernel ABI; all vector extents and
            // stream identities were checked. Scratch owns two doubles per group
            // and the norm one double. Mutable access prevents output aliasing.
            // A 256-thread group matches the kernel's fixed shared-memory layout.
            unsafe {
                backend
                    .stream
                    .launch_builder(&self.residual)
                    .arg(b_raw)
                    .arg(ax_raw)
                    .arg(&n)
                    .arg(&mut *partial)
                    .arg(&mut *norm)
                    .launch(LaunchConfig {
                        grid_dim: (self.groups, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
            }
        }
        if self.groups > 1 || self.dimension == 0 {
            backend.try_custom_kernel_preflight()?;
            backend.record_custom_kernel_launch();
            let groups = if self.dimension == 0 { 0 } else { self.groups };
            // SAFETY: the previous launch on the same stream writes every
            // partial read here, and the fixed launch matches shared storage.
            // For zero entries groups=0 suppresses all partial reads and writes 0.
            unsafe {
                backend
                    .stream
                    .launch_builder(&self.finish)
                    .arg(partial)
                    .arg(&groups)
                    .arg(norm)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| backend.custom_kernel_error(OP, format!("{e:?}")))?;
            }
        }
        Ok(())
    }

    /// Borrow the resident, single-element f64 norm output.
    #[must_use]
    pub fn norm(&self) -> &CudaBuffer<f64> {
        self.norm.raw()
    }

    /// Report persistent scratch including the output norm, in bytes.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        (2 * self.groups as usize + 1) * std::mem::size_of::<f64>()
    }
}
