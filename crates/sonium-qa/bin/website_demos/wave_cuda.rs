//! Resident CUDA central-difference stepping for the acoustic movie drivers.

use sonium_compute::{
    Backend, Buffer, CudaBackend, DeviceCsr, DeviceOperator, MemoryPool, MemoryPoolConfig,
    PooledDeviceCsr,
};
use sonium_solvers::CsrMatrix;

/// Keeps pressure history and the assembled wave action on the GPU.
pub(super) struct WaveStepper {
    pool: MemoryPool<CudaBackend>,
    action: PooledDeviceCsr<CudaBackend>,
    pressure: Buffer<f64, CudaBackend>,
    previous: Buffer<f64, CudaBackend>,
    next: Buffer<f64, CudaBackend>,
    scratch: Buffer<f64, CudaBackend>,
    damping: Buffer<f64, CudaBackend>,
    source_scale: Buffer<f64, CudaBackend>,
    source: Buffer<f64, CudaBackend>,
}

impl WaveStepper {
    /// Assemble the same P1 wave update, retaining pressure between frames.
    pub(super) fn new(
        blocks: impl Iterator<Item = ([usize; 4], [[f64; 4]; 4])>,
        mass: &[f64],
        initial: &[f64],
        damping: &[f64],
        dt: f64,
        speed: f64,
    ) -> Result<Self, String> {
        let n = initial.len();
        if mass.len() != n || damping.len() != n || mass.iter().any(|m| !m.is_finite() || *m <= 0.0)
        {
            return Err("invalid CUDA wave mass or damping dimensions".into());
        }
        let failure = |error: sonium_compute::BackendError| error.to_string();
        let backend = CudaBackend::new(0).map_err(|error| error.to_string())?;
        let pool = MemoryPool::new(backend, MemoryPoolConfig::default())
            .map_err(|error| error.to_string())?;
        let backend = pool.backend();
        // A = D (2I - dt² c² M⁻¹ K). Only the independently damped
        // previous state and any external source remain outside this action.
        let mut triplets: Vec<_> = damping
            .iter()
            .enumerate()
            .map(|(i, d)| (i, i, 2.0 * d))
            .collect();
        for (nodes, stiffness) in blocks {
            for (a, &row) in nodes.iter().enumerate() {
                let scale = -damping[row] * dt * dt * speed * speed / mass[row];
                for (b, &col) in nodes.iter().enumerate() {
                    triplets.push((row, col, scale * stiffness[a][b]));
                }
            }
        }
        let matrix = CsrMatrix::from_triplets(n, n, triplets);
        let indices = |values: &[usize]| -> Result<Vec<i32>, String> {
            values
                .iter()
                .map(|&v| i32::try_from(v).map_err(|e| e.to_string()))
                .collect()
        };
        let action = DeviceCsr::try_from_pool(
            &pool,
            n,
            n,
            &indices(&matrix.row_ptrs)?,
            &indices(&matrix.col_indices)?,
            &matrix.values,
        )
        .map_err(failure)?;
        let upload = |values: &[f64]| -> Result<Buffer<f64, CudaBackend>, String> {
            let mut buffer = pool.try_alloc(values.len()).map_err(|e| e.to_string())?;
            backend
                .try_copy_h2d(values, buffer.raw_mut())
                .map_err(failure)?;
            Ok(buffer)
        };
        let pressure = upload(initial)?;
        let previous = upload(initial)?;
        let damping = upload(damping)?;
        let source_scale = upload(&mass.iter().map(|m| dt * dt / m).collect::<Vec<_>>())?;
        let allocate = || pool.try_alloc(n).map_err(|e| e.to_string());
        let next = allocate()?;
        let scratch = allocate()?;
        let source = allocate()?;
        eprintln!(
            "wave backend=Cuda rows={n} nnz={} resident_history=true",
            matrix.values.len()
        );
        Ok(Self {
            pool,
            action,
            pressure,
            previous,
            next,
            scratch,
            damping,
            source_scale,
            source,
        })
    }

    /// Advance one physical step without downloading pressure history.
    pub(super) fn step(&mut self, source: Option<&[f64]>) -> Result<(), String> {
        let backend = self.pool.backend();
        let failure = |error: sonium_compute::BackendError| error.to_string();
        self.action
            .try_apply(backend, self.pressure.raw(), self.next.raw_mut())
            .map_err(failure)?;
        if !backend
            .try_diagonal_scale_native(
                self.damping.raw(),
                self.previous.raw(),
                self.scratch.raw_mut(),
                1.0,
            )
            .map_err(failure)?
        {
            return Err("CUDA wave damping requires a native device action".into());
        }
        backend
            .try_axpy(-1.0, self.scratch.raw(), self.next.raw_mut())
            .map_err(failure)?;
        if let Some(source) = source {
            backend
                .try_copy_h2d(source, self.source.raw_mut())
                .map_err(failure)?;
            if !backend
                .try_diagonal_scale_native(
                    self.source_scale.raw(),
                    self.source.raw(),
                    self.scratch.raw_mut(),
                    1.0,
                )
                .map_err(failure)?
            {
                return Err("CUDA wave forcing requires a native device action".into());
            }
            if !backend
                .try_diagonal_scale_native(
                    self.damping.raw(),
                    self.scratch.raw(),
                    self.source.raw_mut(),
                    1.0,
                )
                .map_err(failure)?
            {
                return Err("CUDA wave source damping requires a native device action".into());
            }
            backend
                .try_axpy(1.0, self.source.raw(), self.next.raw_mut())
                .map_err(failure)?;
        }
        std::mem::swap(&mut self.previous, &mut self.pressure);
        std::mem::swap(&mut self.pressure, &mut self.next);
        Ok(())
    }

    /// Download pressure only when the movie requests an output frame.
    pub(super) fn download(&self, pressure: &mut [f64]) -> Result<(), String> {
        self.pool
            .backend()
            .try_copy_d2h(self.pressure.raw(), pressure)
            .map_err(|error| error.to_string())?;
        if pressure.iter().any(|p| !p.is_finite()) {
            return Err("CUDA wave produced non-finite pressure".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_wave_matches_forced_damped_element_steps() {
        if let Err(error) = CudaBackend::new(0) {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP CUDA wave: {error}");
            return;
        }
        let stiffness = [
            [3.0, -1.0, -1.0, -1.0],
            [-1.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 1.0],
        ];
        let mass = [1.0, 2.0, 1.5, 0.5];
        let damping = [1.0, 0.95, 0.98, 0.9];
        let dt = 0.025;
        let c = 2.0;
        let mut pressure = vec![1.0, -0.25, 0.5, 0.0];
        let mut previous = pressure.clone();
        let mut device = WaveStepper::new(
            std::iter::once(([0, 1, 2, 3], stiffness)),
            &mass,
            &pressure,
            &damping,
            dt,
            c,
        )
        .unwrap();
        for step in 0..100 {
            let force = [(step as f64 * 0.1).sin(), 0.0, -0.5, 0.25];
            let action: Vec<_> = stiffness
                .iter()
                .map(|row| row.iter().zip(&pressure).map(|(a, p)| a * p).sum())
                .collect();
            let next = crate::damped_wave_next(
                &pressure, &previous, &action, &mass, &force, dt, c, &damping,
            );
            previous = std::mem::replace(&mut pressure, next);
            device.step(Some(&force)).unwrap();
            let mut actual = vec![0.0; 4];
            device.download(&mut actual).unwrap();
            for (a, b) in actual.iter().zip(&pressure) {
                assert!(
                    (a - b).abs() < 2e-12,
                    "step {step}: {actual:?} != {pressure:?}"
                );
            }
        }
    }
}
