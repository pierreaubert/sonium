//! Resident corotational T3 shell dynamics with linear-isotropic J2 plasticity.
//!
//! CST/DKT geometry is staged once. Plane-stress trials, frame-variation force
//! projection, committed material history and explicit integration execute on
//! CUDA. The host supplies geometry; no host force fallback is performed.

use std::fmt;

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::CudaBackend;
use super::explicit::{
    compile_native_ptx, explicit_nvrtc_arch, launch_slice, launch_slice_mut, scatter_csr,
};
use crate::{Backend, BackendError, BackendResult, Buffer, BufferElement, MemoryPool};

const GEOMETRY_STRIDE: usize = 147;
const HISTORY_STRIDE: usize = 65;
const STRESS_STRIDE: usize = 60;
const SOURCE: &str = include_str!("kernels/shell_explicit_kernels.cu");
const OPERATION: &str = "cuda_shell_explicit";

/// Host-computed geometry for one corotational triangular shell.
#[derive(Debug, Clone)]
pub struct CudaShellElement {
    /// Three node indices; every node owns six displacement/rotation DOFs.
    pub nodes: [i32; 3],
    /// Reference local-to-global frame, row-major.
    pub reference_rotation: [f64; 9],
    /// Reference points relative to the element origin, in global axes.
    pub reference_points: [[f64; 3]; 3],
    /// Undeformed triangle area in square meters.
    pub area: f64,
    /// Shell thickness in meters.
    pub thickness: f64,
    /// Drilling stiffness coefficient including area and stabilization scale.
    pub drilling_coefficient: f64,
    /// Constant-strain membrane B matrix, row-major 3 by 6.
    pub membrane_b: [f64; 18],
    /// Row-major 3 by 9 DKT B matrices: centroid then three triangle Gauss points.
    pub bending_b: [[f64; 27]; 4],
}

/// Linear-isotropic J2 material parameters in SI units.
#[derive(Debug, Clone, Copy)]
pub struct CudaShellMaterial {
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub yield_stress: f64,
    pub hardening_modulus: f64,
}

impl CudaShellMaterial {
    pub(super) fn packed(self) -> BackendResult<[f64; 6]> {
        if !self.youngs_modulus.is_finite()
            || self.youngs_modulus <= 0.0
            || !self.poisson_ratio.is_finite()
            || !(-1.0..0.5).contains(&self.poisson_ratio)
            || !self.yield_stress.is_finite()
            || self.yield_stress <= 0.0
            || !self.hardening_modulus.is_finite()
            || self.hardening_modulus < 0.0
        {
            return Err(invalid("invalid linear-isotropic shell material"));
        }
        let g = self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio));
        let k = self.youngs_modulus / (3.0 * (1.0 - 2.0 * self.poisson_ratio));
        let czz = (k - 2.0 * g / 3.0) + 2.0 * g;
        let packed = [
            self.poisson_ratio,
            g,
            k,
            self.yield_stress,
            self.hardening_modulus,
            czz,
        ];
        if packed.iter().any(|v| !v.is_finite()) || g <= 0.0 || k <= 0.0 || czz <= 0.0 {
            return Err(invalid("shell elastic coefficients overflow or underflow"));
        }
        Ok(packed)
    }
}

/// Constraint applied after the explicit update and before velocity decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CudaShellConstraint {
    Free = 0,
    /// Keep the current displacement and zero velocity.
    Fixed = 1,
    /// Replace displacement with the step's prescribed scalar and zero velocity.
    Driven = 2,
}

/// Validated host snapshot of an explicit shell state.
#[derive(Debug, Clone)]
pub struct CudaShellState {
    pub displacement: Vec<f64>,
    pub velocity: Vec<f64>,
    pub time: f64,
}

struct Kernels {
    stress: CudaFunction,
    project_commit: CudaFunction,
    advance: CudaFunction,
}

impl Kernels {
    fn load(backend: &CudaBackend) -> BackendResult<Self> {
        let arch = backend
            .context()
            .compute_capability()
            .ok()
            .and_then(|(major, minor)| explicit_nvrtc_arch(major, minor));
        let ptx =
            compile_native_ptx(arch, SOURCE).map_err(|reason| BackendError::OperationFailed {
                operation: "shell_nvrtc_compile",
                reason,
            })?;
        let module = backend
            .context()
            .load_module(ptx)
            .map_err(|e| failed("shell_module_load", e))?;
        Ok(Self {
            stress: module
                .load_function("sonium_shell_stress_f64")
                .map_err(|e| failed("shell_function_load", e))?,
            project_commit: module
                .load_function("sonium_shell_project_commit_f64")
                .map_err(|e| failed("shell_function_load", e))?,
            advance: module
                .load_function("sonium_shell_assemble_advance_f64")
                .map_err(|e| failed("shell_function_load", e))?,
        })
    }
}

/// Owns resident shell state, five-point material history and force workspaces.
///
/// Construction starts with stress-free material history. Replacing displacement
/// and velocity retains that history. Backend failures poison the session;
/// numerical failures are checked before publishing a state or force snapshot.
pub struct CudaShellSession {
    pool: MemoryPool<CudaBackend>,
    kernels: Kernels,
    elements: u32,
    dofs: u32,
    nodes: Buffer<i32, CudaBackend>,
    geometry: Buffer<f64, CudaBackend>,
    material: Buffer<f64, CudaBackend>,
    history: Buffer<f64, CudaBackend>,
    displacement: Buffer<f64, CudaBackend>,
    velocity: Buffer<f64, CudaBackend>,
    point_stress: Buffer<f64, CudaBackend>,
    element_forces: Buffer<f64, CudaBackend>,
    offsets: Buffer<i32, CudaBackend>,
    slots: Buffer<i32, CudaBackend>,
    mass: Buffer<f64, CudaBackend>,
    constraints: Buffer<u32, CudaBackend>,
    external: Buffer<f64, CudaBackend>,
    internal: Buffer<f64, CudaBackend>,
    error: Buffer<u32, CudaBackend>,
    time: f64,
    steps: usize,
    forces_ready: bool,
    poisoned: bool,
}

impl fmt::Debug for CudaShellSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaShellSession")
            .field("elements", &self.elements)
            .field("dofs", &self.dofs)
            .field("steps", &self.steps)
            .field("time", &self.time)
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

fn failed(operation: &'static str, error: impl fmt::Debug) -> BackendError {
    BackendError::OperationFailed {
        operation,
        reason: format!("{error:?}"),
    }
}

fn upload<T: BufferElement>(
    pool: &MemoryPool<CudaBackend>,
    values: &[T],
) -> BackendResult<Buffer<T, CudaBackend>> {
    let mut buffer = pool.try_alloc(values.len()).map_err(BackendError::from)?;
    pool.backend().try_copy_h2d(values, buffer.raw_mut())?;
    Ok(buffer)
}

fn vector(values: &[f64], n: usize, name: &str) -> BackendResult<()> {
    if values.len() != n || values.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!("{name} must contain {n} finite values")));
    }
    Ok(())
}

fn launch_config(count: u32) -> LaunchConfig {
    // Small structural models need many short blocks to distribute element work.
    const THREADS: u32 = 64;
    LaunchConfig {
        grid_dim: (count.div_ceil(THREADS), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaShellSession {
    /// Stage a fresh shell model and its displacement/velocity state.
    ///
    /// Geometry uses the CPU CST/DKT conventions. All device allocations are
    /// charged to `pool`; invalid indices and shapes fail before kernel loading.
    ///
    /// # Errors
    /// Rejects malformed or non-finite input, non-positive mass/geometry,
    /// unsupported material coefficients, allocation failure and CUDA errors.
    pub fn new(
        pool: MemoryPool<CudaBackend>,
        elements: &[CudaShellElement],
        material: CudaShellMaterial,
        mass: &[f64],
        constraints: &[CudaShellConstraint],
        displacement: &[f64],
        velocity: &[f64],
    ) -> BackendResult<Self> {
        let n = mass.len();
        if n == 0 || !n.is_multiple_of(6) || constraints.len() != n {
            return Err(invalid(
                "mass and constraint arrays must cover six DOFs per node",
            ));
        }
        let dofs =
            u32::try_from(n).map_err(|_| invalid("shell DOF count exceeds kernel index range"))?;
        let count = u32::try_from(elements.len())
            .map_err(|_| invalid("shell element count exceeds kernel index range"))?;
        if count == 0 || count.checked_mul(20).is_none() {
            return Err(invalid(
                "shell element count must be positive and its 20 point slots must fit u32",
            ));
        }
        if mass.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(invalid("shell lumped masses must be positive and finite"));
        }
        vector(displacement, n, "displacement")?;
        vector(velocity, n, "velocity")?;
        let packed_material = material.packed()?;
        let mut nodes = Vec::with_capacity(elements.len() * 3);
        let mut geometry = Vec::with_capacity(elements.len() * GEOMETRY_STRIDE);
        for (index, element) in elements.iter().enumerate() {
            if element
                .nodes
                .iter()
                .any(|&node| node < 0 || node as usize >= n / 6)
            {
                return Err(invalid(format!(
                    "shell element {index} has an out-of-range node"
                )));
            }
            if element.area <= 0.0 || element.thickness <= 0.0 || element.drilling_coefficient < 0.0
            {
                return Err(invalid(format!(
                    "shell element {index} has invalid area, thickness or drilling stiffness"
                )));
            }
            nodes.extend_from_slice(&element.nodes);
            geometry.extend_from_slice(&element.reference_rotation);
            for point in &element.reference_points {
                geometry.extend_from_slice(point);
            }
            geometry.extend_from_slice(&[
                element.area,
                element.thickness,
                element.drilling_coefficient,
            ]);
            geometry.extend_from_slice(&element.membrane_b);
            for b in &element.bending_b {
                geometry.extend_from_slice(b);
            }
        }
        if geometry.iter().any(|v| !v.is_finite()) {
            return Err(invalid("shell geometry and B matrices must be finite"));
        }
        let scatter_nodes: Vec<_> = nodes.iter().map(|&node| node as usize).collect();
        let (offsets, slots) = scatter_csr(n / 6, &scatter_nodes)?;
        let kernels = Kernels::load(pool.backend())?;
        let initial_history = vec![0.0; elements.len() * HISTORY_STRIDE];
        let nodes = upload(&pool, &nodes)?;
        let geometry = upload(&pool, &geometry)?;
        let material = upload(&pool, &packed_material)?;
        let history = upload(&pool, &initial_history)?;
        let displacement = upload(&pool, displacement)?;
        let velocity = upload(&pool, velocity)?;
        let offsets = upload(&pool, &offsets)?;
        let slots = upload(&pool, &slots)?;
        let mass = upload(&pool, mass)?;
        let flags: Vec<_> = constraints.iter().map(|c| *c as u32).collect();
        let constraints = upload(&pool, &flags)?;
        let external = upload(&pool, &vec![0.0; n])?;
        let error = upload(&pool, &[0u32])?;
        let point_stress = pool
            .try_alloc(elements.len() * STRESS_STRIDE)
            .map_err(BackendError::from)?;
        let element_forces = pool
            .try_alloc(elements.len() * 18)
            .map_err(BackendError::from)?;
        let internal = pool.try_alloc(n).map_err(BackendError::from)?;
        Ok(Self {
            pool,
            kernels,
            elements: count,
            dofs,
            nodes,
            geometry,
            material,
            history,
            displacement,
            velocity,
            point_stress,
            element_forces,
            offsets,
            slots,
            mass,
            constraints,
            external,
            internal,
            error,
            time: 0.0,
            steps: 0,
            forces_ready: false,
            poisoned: false,
        })
    }

    fn ensure_valid(&self) -> BackendResult<()> {
        if self.poisoned {
            Err(invalid(
                "shell session is poisoned; construct a new session",
            ))
        } else {
            Ok(())
        }
    }

    fn check_status(&mut self) -> BackendResult<()> {
        self.ensure_valid()?;
        let mut flag = [0u32];
        if let Err(error) = self
            .pool
            .backend()
            .try_copy_d2h(self.error.raw(), &mut flag)
        {
            self.poisoned = true;
            return Err(error);
        }
        if flag[0] != 0 {
            self.poisoned = true;
            return Err(failed(
                OPERATION,
                "non-finite shell force, material history or state",
            ));
        }
        Ok(())
    }

    fn enqueue_forces(&mut self, commit: bool) -> BackendResult<()> {
        {
            let nodes = launch_slice(OPERATION, "nodes", self.nodes.raw())?;
            let geometry = launch_slice(OPERATION, "geometry", self.geometry.raw())?;
            let material = launch_slice(OPERATION, "material", self.material.raw())?;
            let history = launch_slice(OPERATION, "history", self.history.raw())?;
            let displacement = launch_slice(OPERATION, "displacement", self.displacement.raw())?;
            let stress = launch_slice_mut(OPERATION, "point stress", self.point_stress.raw_mut())?;
            let error = launch_slice_mut(OPERATION, "error flag", self.error.raw_mut())?;
            let mut launch = self
                .pool
                .backend()
                .stream()
                .launch_builder(&self.kernels.stress);
            launch
                .arg(nodes)
                .arg(geometry)
                .arg(material)
                .arg(history)
                .arg(displacement)
                .arg(stress)
                .arg(&self.elements)
                .arg(error);
            // SAFETY: construction validates every node and buffer dimension.
            // There are exactly 20 disjoint stress slots per element; all buffers
            // belong to this pool/context. Launches share the owning stream.
            unsafe { launch.launch(launch_config(self.elements * 20)) }
                .map_err(|e| failed("shell_stress_launch", e))?;
        }
        {
            let nodes = launch_slice(OPERATION, "nodes", self.nodes.raw())?;
            let geometry = launch_slice(OPERATION, "geometry", self.geometry.raw())?;
            let material = launch_slice(OPERATION, "material", self.material.raw())?;
            let history = launch_slice_mut(OPERATION, "history", self.history.raw_mut())?;
            let displacement = launch_slice(OPERATION, "displacement", self.displacement.raw())?;
            let stress = launch_slice(OPERATION, "point stress", self.point_stress.raw())?;
            let forces =
                launch_slice_mut(OPERATION, "element forces", self.element_forces.raw_mut())?;
            let error = launch_slice_mut(OPERATION, "error flag", self.error.raw_mut())?;
            let commit_flag = u32::from(commit);
            let mut launch = self
                .pool
                .backend()
                .stream()
                .launch_builder(&self.kernels.project_commit);
            launch
                .arg(nodes)
                .arg(geometry)
                .arg(material)
                .arg(history)
                .arg(displacement)
                .arg(stress)
                .arg(forces)
                .arg(&self.elements)
                .arg(&commit_flag)
                .arg(error);
            // SAFETY: one thread owns each element's 18 force entries and 65
            // history entries. The preceding stress reads complete on this stream
            // before any history is committed, so no cross-kernel race is possible.
            unsafe { launch.launch(launch_config(self.elements)) }
                .map_err(|e| failed("shell_projection_launch", e))?;
        }
        Ok(())
    }

    fn enqueue_assembly(
        &mut self,
        advance: bool,
        dt: f64,
        prescribed: f64,
        decay: f64,
    ) -> BackendResult<()> {
        let offsets = launch_slice(OPERATION, "scatter offsets", self.offsets.raw())?;
        let slots = launch_slice(OPERATION, "scatter slots", self.slots.raw())?;
        let forces = launch_slice(OPERATION, "element forces", self.element_forces.raw())?;
        let mass = launch_slice(OPERATION, "mass", self.mass.raw())?;
        let constraints = launch_slice(OPERATION, "constraints", self.constraints.raw())?;
        let external = launch_slice(OPERATION, "external force", self.external.raw())?;
        let displacement =
            launch_slice_mut(OPERATION, "displacement", self.displacement.raw_mut())?;
        let velocity = launch_slice_mut(OPERATION, "velocity", self.velocity.raw_mut())?;
        let internal = launch_slice_mut(OPERATION, "internal force", self.internal.raw_mut())?;
        let error = launch_slice_mut(OPERATION, "error flag", self.error.raw_mut())?;
        let advance_flag = u32::from(advance);
        let mut launch = self
            .pool
            .backend()
            .stream()
            .launch_builder(&self.kernels.advance);
        launch
            .arg(offsets)
            .arg(slots)
            .arg(forces)
            .arg(mass)
            .arg(constraints)
            .arg(external)
            .arg(displacement)
            .arg(velocity)
            .arg(internal)
            .arg(&self.dofs)
            .arg(&dt)
            .arg(&prescribed)
            .arg(&decay)
            .arg(&advance_flag)
            .arg(error);
        // SAFETY: scatter_csr validates every slot and offset before upload.
        // Each lane owns one global DOF, reads completed element forces, and
        // updates only that DOF's state. Output buffers are separately allocated.
        unsafe { launch.launch(launch_config(self.dofs)) }
            .map_err(|e| failed("shell_assembly_launch", e))?;
        Ok(())
    }

    /// Replace displacement and velocity while retaining committed material history.
    ///
    /// # Errors
    /// Rejects wrong-sized or non-finite input, poisoned sessions and CUDA errors.
    pub fn set_state(&mut self, displacement: &[f64], velocity: &[f64]) -> BackendResult<()> {
        self.ensure_valid()?;
        vector(displacement, self.dofs as usize, "displacement")?;
        vector(velocity, self.dofs as usize, "velocity")?;
        self.forces_ready = false;
        let result = self
            .pool
            .backend()
            .try_copy_h2d(displacement, self.displacement.raw_mut())
            .and_then(|()| {
                self.pool
                    .backend()
                    .try_copy_h2d(velocity, self.velocity.raw_mut())
            });
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Replace the external force retained for subsequent explicit steps.
    ///
    /// # Errors
    /// Rejects wrong-sized or non-finite input, poisoned sessions and CUDA errors.
    pub fn set_external_force(&mut self, force: &[f64]) -> BackendResult<()> {
        self.ensure_valid()?;
        vector(force, self.dofs as usize, "external force")?;
        let result = self
            .pool
            .backend()
            .try_copy_h2d(force, self.external.raw_mut());
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Evaluate internal forces, optionally committing material history at this state.
    ///
    /// Displacement, velocity and physical time remain unchanged.
    ///
    /// # Errors
    /// Returns staging/launch failures and rejects non-finite numerical results.
    pub fn evaluate_forces(&mut self, commit_material: bool) -> BackendResult<Vec<f64>> {
        self.ensure_valid()?;
        self.forces_ready = false;
        let result = self
            .enqueue_forces(commit_material)
            .and_then(|()| self.enqueue_assembly(false, 0.0, 0.0, 1.0));
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error);
        }
        self.forces_ready = true;
        self.forces()
    }

    /// Queue one explicit step and prescribed-displacement/velocity-decay update.
    ///
    /// Numerical errors are checked before state or force snapshots are published.
    /// Bulk history stays on the GPU between steps.
    ///
    /// # Errors
    /// Rejects invalid controls, poisoned sessions and CUDA launch failures.
    pub fn step(&mut self, dt: f64, prescribed: f64, decay: f64) -> BackendResult<()> {
        self.ensure_valid()?;
        if !dt.is_finite()
            || dt <= 0.0
            || !prescribed.is_finite()
            || !decay.is_finite()
            || !(0.0..=1.0).contains(&decay)
        {
            return Err(invalid(
                "shell step needs positive finite dt, finite drive and decay in[0,1]",
            ));
        }
        let time = self.time + dt;
        let steps = self
            .steps
            .checked_add(1)
            .ok_or_else(|| invalid("shell step counter overflow"))?;
        if !time.is_finite() {
            return Err(invalid("shell physical time overflow"));
        }
        self.forces_ready = false;
        let result = self
            .enqueue_forces(true)
            .and_then(|()| self.enqueue_assembly(true, dt, prescribed, decay));
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error);
        }
        self.time = time;
        self.steps = steps;
        self.forces_ready = true;
        Ok(())
    }

    /// Download the last evaluated internal force after checking numerical status.
    ///
    /// After a step, this is the force evaluated before advancing displacement.
    ///
    /// # Errors
    /// Rejects unpublished forces, numerical failure, poisoned sessions and copy errors.
    pub fn forces(&mut self) -> BackendResult<Vec<f64>> {
        if !self.forces_ready {
            return Err(invalid("shell forces have not been evaluated"));
        }
        self.check_status()?;
        let mut force = vec![0.0; self.dofs as usize];
        if let Err(error) = self
            .pool
            .backend()
            .try_copy_d2h(self.internal.raw(), &mut force)
        {
            self.poisoned = true;
            return Err(error);
        }
        if force.iter().any(|v| !v.is_finite()) {
            self.poisoned = true;
            return Err(failed(OPERATION, "non-finite shell force snapshot"));
        }
        Ok(force)
    }

    /// Download a finite displacement/velocity snapshot and its physical time.
    ///
    /// # Errors
    /// Rejects numerical failure, poisoned sessions and CUDA copy errors.
    pub fn state(&mut self) -> BackendResult<CudaShellState> {
        self.check_status()?;
        let mut displacement = vec![0.0; self.dofs as usize];
        let mut velocity = vec![0.0; self.dofs as usize];
        let result = self
            .pool
            .backend()
            .try_copy_d2h(self.displacement.raw(), &mut displacement)
            .and_then(|()| {
                self.pool
                    .backend()
                    .try_copy_d2h(self.velocity.raw(), &mut velocity)
            });
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error);
        }
        if displacement.iter().chain(&velocity).any(|v| !v.is_finite()) {
            self.poisoned = true;
            return Err(failed(OPERATION, "non-finite shell state snapshot"));
        }
        Ok(CudaShellState {
            displacement,
            velocity,
            time: self.time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryPoolConfig;

    fn material() -> CudaShellMaterial {
        CudaShellMaterial {
            youngs_modulus: 200e9,
            poisson_ratio: 0.3,
            yield_stress: 250e6,
            hardening_modulus: 0.0,
        }
    }

    #[test]
    fn shell_material_rejects_nonphysical_and_overflowing_coefficients() {
        assert!(material().packed().is_ok());
        for invalid in [
            CudaShellMaterial {
                poisson_ratio: 0.5,
                ..material()
            },
            CudaShellMaterial {
                youngs_modulus: 0.0,
                ..material()
            },
            CudaShellMaterial {
                hardening_modulus: -1.0,
                ..material()
            },
            CudaShellMaterial {
                youngs_modulus: f64::MAX,
                poisson_ratio: 0.499999,
                ..material()
            },
        ] {
            assert!(matches!(
                invalid.packed(),
                Err(BackendError::InvalidArgument { .. })
            ));
        }
    }

    #[test]
    fn native_shell_validates_indices_and_publishes_only_initialized_forces() {
        let backend = match CudaBackend::new(0) {
            Ok(backend) => backend,
            Err(error) => {
                assert!(
                    std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                    "CUDA required: {error}"
                );
                eprintln!("SKIP native shell session: {error}");
                return;
            }
        };
        let pool = MemoryPool::new(backend, MemoryPoolConfig::default()).unwrap();
        let element = CudaShellElement {
            nodes: [0, 1, 2],
            reference_rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            reference_points: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            area: 0.5,
            thickness: 0.01,
            drilling_coefficient: 0.0,
            membrane_b: [
                -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, 0.0, 1.0,
                1.0, 0.0,
            ],
            bending_b: [[0.0; 27]; 4],
        };
        let mut invalid = element.clone();
        invalid.nodes[2] = 3;
        let mass = vec![1.0; 18];
        let constraints = vec![CudaShellConstraint::Free; 18];
        let zero = vec![0.0; 18];
        assert!(matches!(
            CudaShellSession::new(
                pool.clone(),
                &[invalid],
                material(),
                &mass,
                &constraints,
                &zero,
                &zero
            ),
            Err(BackendError::InvalidArgument { .. })
        ));
        let mut session = CudaShellSession::new(
            pool,
            &[element],
            material(),
            &mass,
            &constraints,
            &zero,
            &zero,
        )
        .unwrap();
        assert!(session.forces().is_err());
        assert!(session.step(f64::NAN, 0.0, 1.0).is_err());
        assert_eq!(session.state().unwrap().time, 0.0);
        for _ in 0..3 {
            session.step(1e-4, 0.0, 1.0).unwrap();
            let state = session.state().unwrap();
            assert_eq!(state.displacement, zero);
            assert_eq!(state.velocity, zero);
            assert_eq!(session.forces().unwrap(), zero);
        }
    }
}
