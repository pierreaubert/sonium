//! Stateful legacy-frame TR3 LAW19 shell with ordinary one-point integration.
//!
//! Couples reference displacement totals, finite-step velocity increments,
//! reference-offset material history, MULAWC membrane viscosity and reported
//! work, and global internal forces. Nodal integration, pressure, contact and
//! timestep selection remain the caller's responsibility.

// Rust guideline compliant 2026-02-21
#[path = "tr3_geometry.rs"]
pub(crate) mod kernel;
#[path = "tr3_viscosity.rs"]
mod viscosity;

use sonium_fem::physics::solid::{
    plasticity::fabric19::{ExplicitFabric19, Fabric19State},
    shell::{
        fabric19_point::{Fabric19Frame, Fabric19Preload, Fabric19ShellPoint, Fabric19ShellStep},
        tr3_reference::{Tr3Frame, Tr3Reference},
    },
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) law: ExplicitFabric19,
    pub(crate) direction: [f64; 2],
    pub(crate) thickness: f64,
    pub(crate) density: f64,
    pub(crate) damping: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct VelocityStep {
    pub(crate) corners: [[f64; 3]; 3],
    pub(crate) velocity: [[f64; 3]; 3],
    pub(crate) angular: [[f64; 3]; 3],
    pub(crate) dt: f64,
    pub(crate) time: f64,
    pub(crate) reference_start: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    /// Global force/moment, six entries per node.
    pub(crate) force: [f64; 18],
    pub(crate) geometry: kernel::Geometry,
    pub(crate) kinematics: kernel::Kinematics,
    pub(crate) strain: kernel::Strains,
    pub(crate) material_stress: [f64; 5],
    pub(crate) shell_stress: [f64; 5],
    pub(crate) old_shell_stress: [f64; 5],
    /// MULAWC old/new work increment, including old and new numerical stress.
    pub(crate) reported_work_increment: f64,
    /// Cumulative dynamic MULAWC work, excluding separately retained preload.
    pub(crate) reported_work: f64,
    pub(crate) viscosity_coefficient: f64,
    pub(crate) sound_speed: f64,
    pub(crate) compression_factor: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct Fabric19Tr3 {
    reference: Tr3Reference,
    parameters: Parameters,
    point: Fabric19ShellPoint,
    strain: [f64; 8],
    shell_stress: [f64; 5],
    reported_work: f64,
    initial_energy: f64,
    started: bool,
}
impl Fabric19Tr3 {
    /// Builds a shell from independently initialized reference geometry and preload.
    ///
    /// The first advance must be a zero-duration update at or before reference
    /// activation, matching the original startup reset. Preload energy is retained
    /// independently; dynamic reported work starts at zero.
    ///
    /// # Errors
    /// Rejects unsupported frames, invalid parameters/preload, or overflowing energy.
    pub(crate) fn new(
        reference: Tr3Reference,
        preload: Fabric19Preload,
        parameters: Parameters,
    ) -> Result<Self, String> {
        if reference.frame_mode() != Tr3Frame::LegacyFirstEdge
            || [parameters.thickness, parameters.density]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || !parameters.damping.is_finite()
            || parameters.damping < 0.
            || preload
                .strain
                .iter()
                .chain(&preload.shell_stress)
                .chain(&preload.reference_stress)
                .any(|v| !v.is_finite())
            || !preload.work_density.is_finite()
        {
            return Err("invalid legacy TR3 initialization".into());
        }
        let frame = Fabric19Frame::new(parameters.direction)?;
        let point = Fabric19ShellPoint::new(parameters.law, frame);
        let mut strain = [0.; 8];
        strain[..3].copy_from_slice(&preload.strain);
        let mut shell_stress = [0.; 5];
        shell_stress[..3].copy_from_slice(&preload.shell_stress);
        let initial_energy = preload.work_density * reference.area * parameters.thickness;
        if !initial_energy.is_finite() {
            return Err("overflowing TR3 initial energy".into());
        }
        Ok(Self {
            reference,
            parameters,
            point,
            strain,
            shell_stress,
            reported_work: 0.,
            initial_energy,
            started: false,
        })
    }

    pub(crate) fn material_state(&self) -> Fabric19State {
        self.point.material_state()
    }
    pub(crate) fn initial_energy(&self) -> f64 {
        self.initial_energy
    }

    /// Advances all shell histories atomically from current coordinates and velocities.
    ///
    /// NPT1 C3COEF3 sets the material transverse shear correction to zero and
    /// single-point moments vanish. Curvature and transverse strains still advance.
    ///
    /// # Errors
    /// Rejects an omitted startup reset, invalid inputs or nonfinite forces/work.
    /// Failure leaves every committed history unchanged.
    pub(crate) fn advance(&mut self, step: VelocityStep) -> Result<Response, String> {
        if !self.started && (step.dt != 0. || step.time > step.reference_start) {
            return Err("TR3 requires its initial zero-step reference reset".into());
        }
        let geometry = kernel::Geometry::from_corners(step.corners, self.reference.local)?;
        let kinematics = geometry.kinematics(step.velocity, step.angular, step.dt)?;
        let strain = geometry.strains(&kinematics, self.strain, step.dt)?;
        let mut point = self.point;
        let material = point.update(Fabric19ShellStep {
            total_strain: strain.total[..5].try_into().expect("five shell strains"),
            strain_increment: strain.increment[..5].try_into().expect("five increments"),
            time: step.time,
            reference_start: step.reference_start,
            shear_factor: 0.,
        })?;
        let numerical = viscosity::Parameters {
            area: geometry.area,
            thickness: self.parameters.thickness,
            density: self.parameters.density,
            sound_speed: material.sound_speed,
            damping: self.parameters.damping,
        }
        .update(
            self.shell_stress,
            material.stress,
            strain.increment[..5].try_into().expect("five increments"),
            step.dt,
        )?;
        let force =
            geometry.internal_force(numerical.stress, [0.; 3], self.parameters.thickness)?;
        let reported_work = self.reported_work + numerical.work;
        if !reported_work.is_finite() {
            return Err("overflowing TR3 cumulative reported work".into());
        }
        self.point = point;
        self.strain = strain.total;
        let old_shell_stress = self.shell_stress;
        self.shell_stress = numerical.stress;
        self.reported_work = reported_work;
        self.started = true;
        Ok(Response {
            force,
            geometry,
            kinematics,
            strain,
            material_stress: material.stress,
            shell_stress: numerical.stress,
            old_shell_stress,
            reported_work_increment: numerical.work,
            reported_work,
            viscosity_coefficient: numerical.coefficient,
            sound_speed: material.sound_speed,
            compression_factor: material.compression_factor,
        })
    }
}
