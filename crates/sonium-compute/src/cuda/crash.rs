//! Native material history, local forces and projection for Q4 crash shells.
//!
//! The host supplies current Belytschko–Tsay geometry and local kinematics.
//! Constant-thickness J2 layers, accumulated shear, hourglass forces and energy
//! rates execute on CUDA. Contact and global time integration belong to callers.

use std::fmt;

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::CudaBackend;
use super::explicit::{compile_native_ptx, explicit_nvrtc_arch, launch_slice, launch_slice_mut};
use super::shell::CudaShellMaterial;
use crate::{Backend, BackendError, BackendResult, Buffer, MemoryPool};

const INPUT: usize = 154;
const OUTPUT: usize = 34;
const OPERATION: &str = "cuda_crash_q4";

/// Undeformed thickness quadrature, in meters and integration weights.
#[derive(Debug, Clone, Copy)]
pub struct CudaCrashLayer {
    pub z: f64,
    pub weight: f64,
    pub moment_weight: f64,
}

/// Current host geometry and local displacement/velocity for one Q4 shell.
#[derive(Debug, Clone)]
pub struct CudaCrashElement {
    pub area: f64,
    pub thickness: f64,
    pub membrane_b: [f64; 24],
    pub bending_b: [f64; 36],
    pub shear_b: [f64; 24],
    pub hourglass_vector: [f64; 4],
    /// Membrane viscous/stiffness, bending viscous/stiffness,
    /// transverse viscous/stiffness and drilling coefficients, in that order.
    pub hourglass: [f64; 7],
    pub displacement: [f64; 24],
    pub velocity: [f64; 24],
    /// Local ex, ey, ez axes expressed in global coordinates.
    pub axes: [[f64; 3]; 3],
}

impl CudaCrashElement {
    fn append(&self, packed: &mut Vec<f64>) -> BackendResult<()> {
        let start = packed.len();
        packed.extend([self.area, self.thickness]);
        packed.extend(self.membrane_b);
        packed.extend(self.bending_b);
        packed.extend(self.shear_b);
        packed.extend(self.hourglass_vector);
        packed.extend(self.hourglass);
        packed.extend(self.displacement);
        packed.extend(self.velocity);
        for axis in &self.axes {
            packed.extend(axis);
        }
        if self.area <= 0.0
            || self.thickness <= 0.0
            || self.hourglass.iter().any(|v| *v < 0.0)
            || packed[start..].iter().any(|v| !v.is_finite())
        {
            return Err(invalid("nonphysical or non-finite Q4 geometry/kinematics"));
        }
        debug_assert_eq!(packed.len() - start, INPUT);
        Ok(())
    }
}

/// Projected internal forces and physical energy rates for one shell.
#[derive(Debug, Clone)]
pub struct CudaCrashOutput {
    /// Global xyz translation and rotation forces per node.
    pub forces: [f64; 24],
    pub membrane: [f64; 3],
    pub bending: [f64; 3],
    pub shear: [f64; 2],
    pub hourglass_power: f64,
    pub plastic_work_rate: f64,
}

/// Resident stress-free Q4 layer histories and reusable native force workspaces.
pub struct CudaCrashSession {
    pool: MemoryPool<CudaBackend>,
    kernel: CudaFunction,
    elements: u32,
    layers: u32,
    material: Buffer<f64, CudaBackend>,
    quadrature: Buffer<f64, CudaBackend>,
    input: Buffer<f64, CudaBackend>,
    history: Buffer<f64, CudaBackend>,
    output: Buffer<f64, CudaBackend>,
    status: Buffer<u32, CudaBackend>,
    poisoned: bool,
}

impl fmt::Debug for CudaCrashSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaCrashSession")
            .field("elements", &self.elements)
            .field("layers", &self.layers)
            .field("poisoned", &self.poisoned)
            .finish_non_exhaustive()
    }
}

fn invalid(reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument {
        operation: OPERATION,
        reason: reason.into(),
    }
}

fn failed(error: impl fmt::Debug) -> BackendError {
    BackendError::OperationFailed {
        operation: OPERATION,
        reason: format!("{error:?}"),
    }
}

impl CudaCrashSession {
    /// Stage a constant-thickness, linear-isotropic J2 Q4 shell batch.
    ///
    /// # Errors
    /// Rejects invalid mesh sizes, materials, quadrature and shear correction;
    /// reports allocation, compilation and CUDA errors without a host fallback.
    pub fn new(
        pool: MemoryPool<CudaBackend>,
        elements: usize,
        material: CudaShellMaterial,
        layers: &[CudaCrashLayer],
        shear_correction: f64,
    ) -> BackendResult<Self> {
        let mut packed = material.packed()?.to_vec();
        if elements == 0
            // Include padding in the last 128-lane block's u32 index bound.
            || elements > u32::MAX as usize - 127
            || elements.checked_mul(INPUT).is_none()
            || elements.checked_mul(OUTPUT).is_none()
            || !(2..=11).contains(&layers.len())
            || !shear_correction.is_finite()
            || shear_correction <= 0.0
            || layers.iter().any(|p| {
                !p.z.is_finite()
                    || !p.weight.is_finite()
                    || p.weight <= 0.0
                    || !p.moment_weight.is_finite()
            })
        {
            return Err(invalid(
                "invalid crash shell count, quadrature or shear correction",
            ));
        }
        let history_size = elements
            .checked_mul(7 * layers.len() + 2)
            .ok_or_else(|| invalid("crash history size overflows"))?;
        packed.push(shear_correction);
        let backend = pool.backend();
        let arch = backend
            .context()
            .compute_capability()
            .ok()
            .and_then(|(major, minor)| explicit_nvrtc_arch(major, minor));
        // Reuse the corotational kernel's exact J2 return; only the caller's
        // plane-stress iteration and history representation differ here.
        let source = format!(
            "{}\n{}",
            include_str!("kernels/shell_explicit_kernels.cu"),
            include_str!("kernels/crash_shell_kernels.cu")
        );
        let ptx = compile_native_ptx(arch, &source).map_err(failed)?;
        let module = backend.context().load_module(ptx).map_err(failed)?;
        let kernel = module
            .load_function("sonium_crash_q4_f64")
            .map_err(failed)?;
        let mut material = pool.try_alloc::<f64>(packed.len())?;
        backend.try_copy_h2d(&packed, material.raw_mut())?;
        let quadrature_values: Vec<_> = layers
            .iter()
            .flat_map(|p| [p.z, p.weight, p.moment_weight])
            .collect();
        let mut quadrature = pool.try_alloc::<f64>(quadrature_values.len())?;
        backend.try_copy_h2d(&quadrature_values, quadrature.raw_mut())?;
        let mut history = pool.try_alloc::<f64>(history_size)?;
        backend.try_copy_h2d(&vec![0.0; history_size], history.raw_mut())?;
        Ok(Self {
            kernel,
            elements: elements as u32,
            layers: layers.len() as u32,
            material,
            quadrature,
            history,
            input: pool.try_alloc(elements * INPUT)?,
            output: pool.try_alloc(elements * OUTPUT)?,
            status: pool.try_alloc(1)?,
            poisoned: false,
            pool,
        })
    }

    /// Commit one velocity-increment material step and return projected forces.
    ///
    /// # Errors
    /// Rejects invalid host input before changing history. CUDA or numerical
    /// failures poison the session, preventing publication of partial results.
    pub fn step(
        &mut self,
        elements: &[CudaCrashElement],
        dt: f64,
    ) -> BackendResult<Vec<CudaCrashOutput>> {
        if self.poisoned {
            return Err(invalid("crash shell session is poisoned"));
        }
        if elements.len() != self.elements as usize || !dt.is_finite() || dt <= 0.0 {
            return Err(invalid("wrong element count or invalid explicit timestep"));
        }
        let mut packed = Vec::with_capacity(elements.len() * INPUT);
        for e in elements {
            e.append(&mut packed)?;
        }
        let result = self.evaluate(&packed, dt);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn evaluate(&mut self, packed: &[f64], dt: f64) -> BackendResult<Vec<CudaCrashOutput>> {
        let backend = self.pool.backend();
        backend.try_copy_h2d(packed, self.input.raw_mut())?;
        backend.try_copy_h2d(&[0u32], self.status.raw_mut())?;
        {
            let input = launch_slice(OPERATION, "geometry/kinematics", self.input.raw())?;
            let material = launch_slice(OPERATION, "material", self.material.raw())?;
            let quadrature = launch_slice(OPERATION, "quadrature", self.quadrature.raw())?;
            let history = launch_slice_mut(OPERATION, "history", self.history.raw_mut())?;
            let output = launch_slice_mut(OPERATION, "output", self.output.raw_mut())?;
            let status = launch_slice_mut(OPERATION, "status", self.status.raw_mut())?;
            let mut launch = backend.stream().launch_builder(&self.kernel);
            launch
                .arg(input)
                .arg(material)
                .arg(quadrature)
                .arg(history)
                .arg(output)
                .arg(&self.elements)
                .arg(&self.layers)
                .arg(&dt)
                .arg(status);
            let config = LaunchConfig {
                grid_dim: (self.elements.div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: construction validates all dimensions and owns each pool
            // buffer on this context/stream. Each lane exclusively owns one
            // element's history and 34 output entries; no node indexing occurs.
            unsafe { launch.launch(config) }.map_err(failed)?;
        }
        let mut status = [0u32];
        backend.try_copy_d2h(self.status.raw(), &mut status)?;
        if status[0] != 0 {
            return Err(failed(
                "non-finite Q4 force/history or failed plane-stress tangent",
            ));
        }
        let mut output = vec![0.0; self.elements as usize * OUTPUT];
        backend.try_copy_d2h(self.output.raw(), &mut output)?;
        if output.iter().any(|v| !v.is_finite()) {
            return Err(failed("non-finite Q4 output"));
        }
        Ok(output
            .as_chunks::<OUTPUT>()
            .0
            .iter()
            .map(|p| CudaCrashOutput {
                forces: std::array::from_fn(|i| p[i]),
                membrane: [p[24], p[25], p[26]],
                bending: [p[27], p[28], p[29]],
                shear: [p[30], p[31]],
                hourglass_power: p[32],
                plastic_work_rate: p[33],
            })
            .collect())
    }
}
