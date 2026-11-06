//! Finite-strain LAW58 triangle with transported yarns and ordinary shell stabilization.

// Rust guideline compliant 2026-10-09

#[path = "tr3_geometry.rs"]
pub(crate) mod kernel;
#[path = "tr3_timestep.rs"]
mod timestep;
#[path = "tr3_viscosity.rs"]
mod viscosity;

use sonium_fem::physics::solid::{
    plasticity::fabric58::{ExplicitFabric58, Fabric58State},
    shell::{
        fabric58_geometry::Fabric58TriReference,
        fabric58_point::{Fabric58ShellPoint, Fabric58ShellResponse, Fabric58ShellStep},
    },
};
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) law: ExplicitFabric58,
    pub(crate) thickness: f64,
    pub(crate) density: f64,
    pub(crate) damping: f64,
    pub(crate) a11: f64,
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
    pub(crate) force: [f64; 18],
    pub(crate) geometry: kernel::Geometry,
    pub(crate) kinematics: kernel::Kinematics,
    pub(crate) strain: kernel::Strains,
    pub(crate) material: Fabric58ShellResponse,
    pub(crate) shell_stress: [f64; 5],
    pub(crate) old_shell_stress: [f64; 5],
    pub(crate) reported_work_increment: f64,
    pub(crate) reported_work: f64,
    pub(crate) viscosity_coefficient: f64,
    pub(crate) dt: f64,
    pub(crate) translation_stiffness: f64,
    pub(crate) rotation_stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Fabric58Tr3 {
    reference: Fabric58TriReference,
    parameters: Parameters,
    point: Fabric58ShellPoint,
    strain: [f64; 8],
    shell_stress: [f64; 5],
    reported_work: f64,
    started: bool,
}
impl Fabric58Tr3 {
    /// Starts an ordinary triangle from independently computed reference history.
    ///
    /// # Errors
    /// Rejects invalid physical parameters, reference strains or stresses.
    pub(crate) fn new(
        reference: Fabric58TriReference,
        parameters: Parameters,
    ) -> Result<Self, String> {
        if [parameters.thickness, parameters.density, parameters.a11]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !parameters.damping.is_finite()
            || parameters.damping < 0.
            || reference
                .strain
                .iter()
                .chain(&reference.resultants)
                .any(|v| !v.is_finite())
        {
            return Err("invalid LAW58 triangle initialization".into());
        }
        let point = Fabric58ShellPoint::new(parameters.law, reference.material);
        let mut strain = [0.; 8];
        strain[..3].copy_from_slice(&reference.strain);
        let mut shell_stress = [0.; 5];
        shell_stress[..3].copy_from_slice(&reference.resultants.map(|v| v / parameters.thickness));
        Ok(Self {
            reference,
            parameters,
            point,
            strain,
            shell_stress,
            reported_work: 0.,
            started: false,
        })
    }
    pub(crate) fn material_state(&self) -> Fabric58State {
        self.point.material_state()
    }
    pub(crate) fn initial_energy(&self) -> f64 {
        self.reference.reported_work
    }
    /// Advances current geometry, material, numerical stress, work and nodal forces atomically.
    ///
    /// # Errors
    /// Rejects a missing initial zero step, invalid geometry or nonfinite responses.
    pub(crate) fn advance(&mut self, step: VelocityStep) -> Result<Response, String> {
        if !self.started && (step.dt != 0. || step.time > step.reference_start) {
            return Err("LAW58 triangle requires zero-step startup".into());
        }
        let geometry = kernel::Geometry::from_current(step.corners)?;
        let kinematics = geometry.kinematics(step.velocity, step.angular, step.dt)?;
        let strain = geometry.strains(&kinematics, self.strain, step.dt)?;
        let directions = self
            .reference
            .yarn_axes
            .directions(&step.corners, geometry.frame)?;
        let p = self.parameters;
        let mut point = self.point;
        let material = point.update(Fabric58ShellStep {
            directions,
            increment: std::array::from_fn(|i| strain.increment[i]),
            total_strain: [strain.total[0], strain.total[1]],
            time: step.time,
            reference_start: step.reference_start,
            dt: step.dt,
            density: p.density,
            area: geometry.area,
            layer_thickness: p.thickness,
            characteristic_length: geometry.characteristic_length,
            shear_factor: 0.,
            single_point: true,
        })?;
        let numerical = viscosity::Parameters {
            area: geometry.area,
            thickness: p.thickness,
            density: p.density,
            sound_speed: material.material.sound_speed,
            damping: p.damping,
        }
        .update(
            self.shell_stress,
            material.stress,
            std::array::from_fn(|i| strain.increment[i]),
            step.dt,
        )?;
        let force = geometry.internal_force(numerical.stress, [0.; 3], p.thickness)?;
        let limit = timestep::Parameters {
            length: geometry.characteristic_length,
            area: geometry.area,
            thickness: p.thickness,
            damping: p.damping.max(material.material.maximum_viscosity),
            sound_speed: material.material.sound_speed,
            a11: p.a11,
            factor: timestep::ORIGINAL_FACTOR,
        }
        .evaluate()?;
        let reported_work = self.reported_work + numerical.work;
        if !reported_work.is_finite() {
            return Err("overflowing LAW58 triangle work".into());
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
            material,
            shell_stress: numerical.stress,
            old_shell_stress,
            reported_work_increment: numerical.work,
            reported_work,
            viscosity_coefficient: numerical.coefficient,
            dt: limit.dt,
            translation_stiffness: limit.translation_stiffness,
            rotation_stiffness: limit.rotation_stiffness,
        })
    }
}
