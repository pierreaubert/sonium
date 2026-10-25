//! Native application of retained, adaptively corrected BEM field plans.

// Rust guideline compliant 2026-02-21
use super::*;

impl CudaBackend {
    /// Whether the tiled prepared field kernel is available.
    pub fn has_bem_field_prepared_c64(&self) -> bool {
        self.bem_kernels.is_some() && self.validation_kernels.is_some()
    }

    /// Apply retained seven-point source samples with sparse near corrections.
    ///
    /// Samples contain seven f64 values (position, normal, area weight), seven
    /// samples per source. Points contain three f64 values. CSR corrections use
    /// strictly sorted unique source indices and absolute adaptive `[D,S]`
    /// replacements per channel (pressure, then optional x/y/z gradients). All plan arrays must remain immutable after
    /// validation. The safe BEM workspace constructs and validates these arrays.
    ///
    /// # Errors
    /// Rejects invalid shapes, parameters, foreign streams, unsupported kernels,
    /// active capture, malformed CSR metadata, nonfinite data and CUDA failures. Output must not
    /// be published after an error.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit prepared field buffers and physical parameters"
    )]
    pub fn try_bem_field_prepared_c64_device(
        &self,
        samples: &CudaBuffer<f64>,
        points: &CudaBuffer<f64>,
        pressure: &CudaBuffer<Complex64>,
        velocity: &CudaBuffer<Complex64>,
        offsets: &CudaBuffer<u32>,
        indices: &CudaBuffer<u32>,
        correction: &CudaBuffer<Complex64>,
        output: &mut CudaBuffer<Complex64>,
        k: f64,
        pressure_factor: f64,
        tau: f64,
        gradient: bool,
    ) -> BackendResult<()> {
        const OP: &str = "bem_field_prepared_c64";
        self.try_require_no_capture(OP)?;
        let invalid = |reason: &str| BackendError::InvalidArgument {
            operation: OP,
            reason: reason.into(),
        };
        let channels = if gradient { 4usize } else { 1 };
        let rows = points.len() / 3;
        if !points.len().is_multiple_of(3)
            || pressure.len().checked_mul(49) != Some(samples.len())
            || pressure.is_empty()
            || pressure.len() != velocity.len()
            || rows.checked_mul(channels) != Some(output.len())
            || offsets.len() != rows + 1
            || indices.len().checked_mul(2 * channels) != Some(correction.len())
            || u32::try_from(indices.len()).is_err()
            || ![k, pressure_factor, tau].into_iter().all(f64::is_finite)
            || ![-1.0, 1.0].contains(&tau)
        {
            return Err(invalid("invalid prepared field dimensions or physics"));
        }
        for raw in [samples.raw(), points.raw()].into_iter().flatten() {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        for raw in [
            pressure.raw(),
            velocity.raw(),
            correction.raw(),
            output.raw(),
        ]
        .into_iter()
        .flatten()
        {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        for raw in [offsets.raw(), indices.raw()].into_iter().flatten() {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        if self.try_all_finite_native(samples)? != Some(true)
            || self.try_all_finite_native(points)? != Some(true)
            || self.try_all_finite_native(pressure)? != Some(true)
            || self.try_all_finite_native(velocity)? != Some(true)
            || self.try_all_finite_native(correction)? != Some(true)
        {
            return Err(invalid("nonfinite prepared field data"));
        }
        // CSR is public input: validate every index before it can address traces.
        // This explicit low-level entry point downloads metadata. The retained
        // workspace uses the checked-once plan entry point below.
        let mut host_offsets = vec![0u32; offsets.len()];
        let mut host_indices = vec![0u32; indices.len()];
        self.try_copy_d2h(offsets, &mut host_offsets)?;
        self.try_copy_d2h(indices, &mut host_indices)?;
        if host_offsets.first() != Some(&0)
            || host_offsets.last() != Some(&(indices.len() as u32))
            || host_offsets.windows(2).any(|v| v[0] > v[1])
            || host_indices
                .iter()
                .any(|&i| u64::from(i) >= pressure.len() as u64)
        {
            return Err(invalid("invalid prepared field CSR metadata"));
        }
        for pair in host_offsets.windows(2) {
            let row = &host_indices[pair[0] as usize..pair[1] as usize];
            if row.windows(2).any(|indices| indices[0] >= indices[1]) {
                return Err(invalid(
                    "prepared field replacement indices must be strictly sorted and unique per row",
                ));
            }
        }
        // SAFETY: shapes, stream ownership and every CSR offset/index were checked above.
        unsafe {
            self.try_bem_field_prepared_c64_validated(
                samples,
                points,
                pressure,
                velocity,
                offsets,
                indices,
                correction,
                output,
                k,
                pressure_factor,
                tau,
                gradient,
            )?;
        }
        if self.try_all_finite_native(output)? != Some(true) {
            return Err(invalid("nonfinite prepared field output"));
        }
        Ok(())
    }

    /// Apply an immutable prepared field plan after validating metadata once.
    ///
    /// # Safety
    /// CSR offsets must start at zero, be monotone, end at the index count, and
    /// all source indices must be less than the pressure length. Indices must be
    /// strictly sorted and unique within each row; coefficients replace the
    /// complete base-panel contribution, rather than storing a difference.
    /// Arrays must have the shapes documented by `try_bem_field_prepared_c64_device`, share this
    /// backend stream, and remain alive through stream completion. During
    /// capture, use unpublished scratch, retain the backend/functions and all
    /// plan/trace/output arrays through the graph's lifetime and every replay,
    /// serialize mutable replay, and certify outside capture before publication.
    ///
    /// # Errors
    /// Returns launch, parameter, validation or unavailable-kernel errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit retained field buffers and physical parameters"
    )]
    pub unsafe fn try_bem_field_prepared_c64_validated(
        &self,
        samples: &CudaBuffer<f64>,
        points: &CudaBuffer<f64>,
        pressure: &CudaBuffer<Complex64>,
        velocity: &CudaBuffer<Complex64>,
        offsets: &CudaBuffer<u32>,
        indices: &CudaBuffer<u32>,
        correction: &CudaBuffer<Complex64>,
        output: &mut CudaBuffer<Complex64>,
        k: f64,
        pressure_factor: f64,
        tau: f64,
        gradient: bool,
    ) -> BackendResult<()> {
        const OP: &str = "bem_field_prepared_c64";
        self.check_pending_error()?;
        let invalid = |reason: &str| BackendError::InvalidArgument {
            operation: OP,
            reason: reason.into(),
        };
        let width = if gradient { 8usize } else { 2 };
        if !points.len().is_multiple_of(3)
            || pressure.len().checked_mul(49) != Some(samples.len())
            || pressure.is_empty()
            || pressure.len() != velocity.len()
            || (points.len() / 3).checked_mul(width / 2) != Some(output.len())
            || offsets.len() != points.len() / 3 + 1
            || indices.len().checked_mul(width) != Some(correction.len())
            || u32::try_from(indices.len()).is_err()
            || ![k, pressure_factor, tau].into_iter().all(f64::is_finite)
            || ![-1., 1.].contains(&tau)
        {
            return Err(invalid("invalid prepared field shape or physics"));
        }
        for raw in [samples.raw(), points.raw()].into_iter().flatten() {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        for raw in [
            pressure.raw(),
            velocity.raw(),
            correction.raw(),
            output.raw(),
        ]
        .into_iter()
        .flatten()
        {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        for raw in [offsets.raw(), indices.raw()].into_iter().flatten() {
            if !Arc::ptr_eq(raw.stream(), &self.stream) {
                return Err(invalid("foreign CUDA stream"));
            }
        }
        if points.is_empty() {
            return Ok(());
        }
        let kernels = self.bem_kernels.as_ref().ok_or(BackendError::Unsupported {
            backend: "cuda",
            operation: OP,
            scalar: "Complex64",
        })?;
        let rows = points.len() / 3;
        let grid = u32::try_from(rows.div_ceil(128))
            .map_err(|_| invalid("receiver grid exceeds launch range"))?;
        let n = pressure.len() as u64;
        let m = rows as u64;
        let channels = if gradient { 4u32 } else { 1 };
        // Empty corrections are never dereferenced; use a valid same-type dummy.
        let index_raw = indices
            .raw()
            .or(offsets.raw())
            .ok_or_else(|| invalid("missing offsets"))?;
        let correction_raw = correction
            .raw()
            .or(pressure.raw())
            .ok_or_else(|| invalid("missing traces"))?;
        self.try_custom_kernel_preflight()?;
        self.record_custom_kernel_launch();
        // SAFETY: the caller established shape/stream/CSR invariants above;
        // argument scalar layout matches the CUDA signature exactly.
        unsafe {
            self.stream
                .launch_builder(&kernels.field_prepared_c64)
                .arg(samples.raw().ok_or_else(|| invalid("missing samples"))?)
                .arg(points.raw().ok_or_else(|| invalid("missing points"))?)
                .arg(pressure.raw().ok_or_else(|| invalid("missing pressure"))?)
                .arg(velocity.raw().ok_or_else(|| invalid("missing velocity"))?)
                .arg(offsets.raw().ok_or_else(|| invalid("missing offsets"))?)
                .arg(index_raw)
                .arg(correction_raw)
                .arg(output.raw_mut().ok_or_else(|| invalid("missing output"))?)
                .arg(&n)
                .arg(&m)
                .arg(&k)
                .arg(&pressure_factor)
                .arg(&tau)
                .arg(&channels)
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|error| {
                    backend_driver_launch_error(&self.pending_error, OP, format!("{error:?}"))
                })?;
        }
        Ok(())
    }
}
