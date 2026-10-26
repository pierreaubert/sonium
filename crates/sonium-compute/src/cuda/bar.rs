//! Native diagonal finite-strain J2 bar material updates and force assembly.
//!
//! Positive diagonal deformation increments preserve the diagonal stress and
//! plastic gradient. This specialization retains the reference Green–Naghdi
//! update, nonlinear Voce return, transverse traction solve and two-point
//! integration. Global equilibrium iteration is owned by the caller.

use std::fmt;

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::CudaBackend;
use super::explicit::{compile_native_ptx, explicit_nvrtc_arch, launch_slice, launch_slice_mut};
use crate::{Backend, BackendError, BackendResult, Buffer, MemoryPool};

const STATE: usize = 10;
const OPERATION: &str = "cuda_bar_assembly";
const SOURCE: &str = include_str!("kernels/bar_plasticity_kernels.cu");

/// Elastic and Voce hardening data in SI units.
#[derive(Debug, Clone, Copy)]
pub struct CudaBarMaterial {
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub yield_stress: f64,
    /// Saturation stress increment in Pa.
    pub saturation: f64,
    /// Dimensionless Voce exponential coefficient.
    pub exponent: f64,
}

impl CudaBarMaterial {
    fn packed(self) -> BackendResult<[f64; 5]> {
        if !self.youngs_modulus.is_finite()
            || self.youngs_modulus <= 0.0
            || !self.poisson_ratio.is_finite()
            || !(-1.0..0.5).contains(&self.poisson_ratio)
            || !self.yield_stress.is_finite()
            || self.yield_stress <= 0.0
            || !self.saturation.is_finite()
            || self.saturation < 0.0
            || !self.exponent.is_finite()
            || self.exponent < 0.0
        {
            return Err(invalid("invalid bar material"));
        }
        let g = self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio));
        let k = self.youngs_modulus / (3.0 * (1.0 - 2.0 * self.poisson_ratio));
        let packed = [g, k, self.yield_stress, self.saturation, self.exponent];
        if packed.iter().any(|v| !v.is_finite())
            || g <= 0.0
            || k <= 0.0
            || !(self.saturation * self.exponent).is_finite()
        {
            return Err(invalid("bar material coefficients overflow or underflow"));
        }
        Ok(packed)
    }
}

/// Committed diagonal history of one uniaxial bar quadrature point.
#[derive(Debug, Clone, Copy)]
pub struct CudaBarPoint {
    /// Three normal Cauchy stresses in Pa; shear and back-stress are zero.
    pub stress: [f64; 3],
    pub equivalent_plastic_strain: f64,
    /// Three positive diagonal entries of the plastic deformation gradient.
    pub plastic_gradient: [f64; 3],
    pub axial_stretch: f64,
    pub lateral_stretch: f64,
    pub yielding: bool,
}

impl Default for CudaBarPoint {
    fn default() -> Self {
        Self {
            stress: [0.0; 3],
            equivalent_plastic_strain: 0.0,
            plastic_gradient: [1.0; 3],
            axial_stretch: 1.0,
            lateral_stretch: 1.0,
            yielding: false,
        }
    }
}

impl CudaBarPoint {
    fn packed(self) -> BackendResult<[f64; STATE]> {
        let result = [
            self.stress[0],
            self.stress[1],
            self.stress[2],
            self.equivalent_plastic_strain,
            self.plastic_gradient[0],
            self.plastic_gradient[1],
            self.plastic_gradient[2],
            self.axial_stretch,
            self.lateral_stretch,
            if self.yielding { 1.0 } else { 0.0 },
        ];
        if result.iter().any(|v| !v.is_finite())
            || self.equivalent_plastic_strain < 0.0
            || self.plastic_gradient.iter().any(|v| *v <= 0.0)
            || self.axial_stretch <= 0.0
            || self.lateral_stretch <= 0.0
        {
            return Err(invalid("invalid diagonal bar history"));
        }
        Ok(result)
    }

    fn unpack(p: &[f64]) -> Self {
        Self {
            stress: [p[0], p[1], p[2]],
            equivalent_plastic_strain: p[3],
            plastic_gradient: [p[4], p[5], p[6]],
            axial_stretch: p[7],
            lateral_stretch: p[8],
            yielding: p[9] != 0.0,
        }
    }
}

/// Native assembled force, tridiagonal tangent and candidate material history.
#[derive(Debug, Clone)]
pub struct CudaBarAssembly {
    pub residual: Vec<f64>,
    pub diagonal: Vec<f64>,
    pub upper: Vec<f64>,
    pub points: Vec<CudaBarPoint>,
}

/// Reusable CUDA workspaces for a uniform one-meter bar with two Gauss points.
pub struct CudaBarAssembler {
    pool: MemoryPool<CudaBackend>,
    point_kernel: CudaFunction,
    assemble_kernel: CudaFunction,
    elements: u32,
    material: Buffer<f64, CudaBackend>,
    areas: Buffer<f64, CudaBackend>,
    displacement: Buffer<f64, CudaBackend>,
    history: Buffer<f64, CudaBackend>,
    trial: Buffer<f64, CudaBackend>,
    forces: Buffer<f64, CudaBackend>,
    stiffness: Buffer<f64, CudaBackend>,
    residual: Buffer<f64, CudaBackend>,
    diagonal: Buffer<f64, CudaBackend>,
    upper: Buffer<f64, CudaBackend>,
    status: Buffer<u32, CudaBackend>,
    poisoned: bool,
}

impl fmt::Debug for CudaBarAssembler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBarAssembler")
            .field("elements", &self.elements)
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

fn config(count: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaBarAssembler {
    /// Stage material and two positive reference areas per uniform bar element.
    ///
    /// # Errors
    /// Rejects empty, odd-sized, nonpositive or non-finite areas, invalid
    /// material, oversized meshes, allocation failures and CUDA compilation errors.
    pub fn new(
        pool: MemoryPool<CudaBackend>,
        material: CudaBarMaterial,
        areas: &[f64],
    ) -> BackendResult<Self> {
        let packed = material.packed()?;
        if areas.is_empty()
            || !areas.len().is_multiple_of(2)
            || areas.iter().any(|v| !v.is_finite() || *v <= 0.0)
            // The padded final 128-lane block must also fit the u32 lane index.
            || areas.len() > u32::MAX as usize - 127
            || areas.len().checked_mul(STATE).is_none()
        {
            return Err(invalid(
                "expected two finite positive areas per bar element",
            ));
        }
        let elements = u32::try_from(areas.len() / 2).map_err(failed)?;
        let points = areas.len();
        let nodes = elements as usize + 1;
        let backend = pool.backend();
        let arch = backend
            .context()
            .compute_capability()
            .ok()
            .and_then(|(major, minor)| explicit_nvrtc_arch(major, minor));
        let ptx = compile_native_ptx(arch, SOURCE).map_err(failed)?;
        let module = backend.context().load_module(ptx).map_err(failed)?;
        let point_kernel = module
            .load_function("sonium_bar_points_f64")
            .map_err(failed)?;
        let assemble_kernel = module
            .load_function("sonium_bar_assemble_f64")
            .map_err(failed)?;
        let mut material = pool.try_alloc::<f64>(packed.len())?;
        backend.try_copy_h2d(&packed, material.raw_mut())?;
        let mut area_buffer = pool.try_alloc::<f64>(points)?;
        backend.try_copy_h2d(areas, area_buffer.raw_mut())?;
        Ok(Self {
            point_kernel,
            assemble_kernel,
            elements,
            material,
            areas: area_buffer,
            displacement: pool.try_alloc(nodes)?,
            history: pool.try_alloc(points * STATE)?,
            trial: pool.try_alloc(points * STATE)?,
            forces: pool.try_alloc(points)?,
            stiffness: pool.try_alloc(points)?,
            residual: pool.try_alloc(nodes)?,
            diagonal: pool.try_alloc(nodes)?,
            upper: pool.try_alloc(elements as usize)?,
            status: pool.try_alloc(1)?,
            poisoned: false,
            pool,
        })
    }

    /// Evaluate a trial without changing the caller's committed history.
    ///
    /// # Errors
    /// Rejects wrong-sized or non-finite inputs, inverted elements, failed
    /// traction solves and CUDA errors. Invalid trials can be retried; backend
    /// failures poison the assembler. No partial trial is published on failure.
    pub fn assemble(&mut self, u: &[f64], old: &[CudaBarPoint]) -> BackendResult<CudaBarAssembly> {
        if self.poisoned {
            return Err(invalid("bar assembler is poisoned"));
        }
        let nodes = self.elements as usize + 1;
        if u.len() != nodes || u.iter().any(|v| !v.is_finite()) || old.len() != 2 * (nodes - 1) {
            return Err(invalid("wrong-sized or non-finite bar input"));
        }
        let mut packed = Vec::with_capacity(old.len() * STATE);
        for p in old {
            packed.extend(p.packed()?);
        }
        let result = self.evaluate(u, &packed);
        if matches!(result, Err(BackendError::OperationFailed { .. })) {
            self.poisoned = true;
        }
        result
    }

    fn evaluate(&mut self, u: &[f64], packed: &[f64]) -> BackendResult<CudaBarAssembly> {
        let backend = self.pool.backend();
        backend.try_copy_h2d(u, self.displacement.raw_mut())?;
        backend.try_copy_h2d(packed, self.history.raw_mut())?;
        backend.try_copy_h2d(&[0u32], self.status.raw_mut())?;
        {
            let material = launch_slice(OPERATION, "material", self.material.raw())?;
            let areas = launch_slice(OPERATION, "areas", self.areas.raw())?;
            let u = launch_slice(OPERATION, "displacement", self.displacement.raw())?;
            let history = launch_slice(OPERATION, "history", self.history.raw())?;
            let trial = launch_slice_mut(OPERATION, "trial", self.trial.raw_mut())?;
            let forces = launch_slice_mut(OPERATION, "forces", self.forces.raw_mut())?;
            let stiffness = launch_slice_mut(OPERATION, "stiffness", self.stiffness.raw_mut())?;
            let status = launch_slice_mut(OPERATION, "status", self.status.raw_mut())?;
            let mut launch = backend.stream().launch_builder(&self.point_kernel);
            launch
                .arg(material)
                .arg(areas)
                .arg(u)
                .arg(history)
                .arg(trial)
                .arg(forces)
                .arg(stiffness)
                .arg(&self.elements)
                .arg(status);
            // SAFETY: all buffers belong to this context/stream. Construction
            // validates two points per element and STATE entries per point.
            // Each lane writes only its own point, force and stiffness slots.
            unsafe { launch.launch(config(2 * self.elements)) }.map_err(failed)?;
        }
        // A failed trial leaves some point slots unwritten. Check before any
        // assembly or download can read these slots; line search can retry.
        let mut status = [0u32];
        backend.try_copy_d2h(self.status.raw(), &mut status)?;
        if status[0] != 0 {
            return Err(invalid("bar inverted or transverse material solve failed"));
        }
        {
            let forces = launch_slice(OPERATION, "forces", self.forces.raw())?;
            let stiffness = launch_slice(OPERATION, "stiffness", self.stiffness.raw())?;
            let residual = launch_slice_mut(OPERATION, "residual", self.residual.raw_mut())?;
            let diagonal = launch_slice_mut(OPERATION, "diagonal", self.diagonal.raw_mut())?;
            let upper = launch_slice_mut(OPERATION, "upper", self.upper.raw_mut())?;
            let mut launch = backend.stream().launch_builder(&self.assemble_kernel);
            launch
                .arg(forces)
                .arg(stiffness)
                .arg(residual)
                .arg(diagonal)
                .arg(upper)
                .arg(&self.elements);
            // SAFETY: the successful point pass initialized every read slot.
            // One lane owns each of n+1 residual/diagonal entries and n upper
            // entries; the kernel guards the final lane's absent upper slot.
            unsafe { launch.launch(config(self.elements + 1)) }.map_err(failed)?;
        }
        let mut residual = vec![0.0; u.len()];
        let mut diagonal = vec![0.0; u.len()];
        let mut upper = vec![0.0; u.len() - 1];
        let mut trial = vec![0.0; packed.len()];
        backend.try_copy_d2h(self.residual.raw(), &mut residual)?;
        backend.try_copy_d2h(self.diagonal.raw(), &mut diagonal)?;
        backend.try_copy_d2h(self.upper.raw(), &mut upper)?;
        backend.try_copy_d2h(self.trial.raw(), &mut trial)?;
        if residual
            .iter()
            .chain(&diagonal)
            .chain(&upper)
            .chain(&trial)
            .any(|v| !v.is_finite())
        {
            return Err(invalid("non-finite native bar assembly"));
        }
        Ok(CudaBarAssembly {
            residual,
            diagonal,
            upper,
            points: trial
                .as_chunks::<STATE>()
                .0
                .iter()
                .map(|p| CudaBarPoint::unpack(p))
                .collect(),
        })
    }
}
