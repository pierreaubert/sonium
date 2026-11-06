//! Stateful finite-strain LAW58 ordinary quad material and stabilized force update.
//!
//! Uses independently initialized parametric yarn axes and reference history.
//! Geometry evolves in ISMSTR4. Shell and hourglass work remain separate source
//! observations; this module supplies no physical conservation certificate.

// Rust guideline compliant 2026-10-09

#[path = "cforc_hourglass.rs"]
pub(crate) mod hourglass;
#[path = "cforc_geometry.rs"]
pub(crate) mod kernel;
#[path = "cforc_timestep.rs"]
pub(crate) mod timestep;
#[path = "tr3_viscosity.rs"]
mod viscosity;

use sonium_fem::physics::solid::{
    plasticity::fabric58::{ExplicitFabric58, Fabric58State},
    shell::{
        fabric58_geometry::Fabric58QuadReference,
        fabric58_point::{Fabric58ShellPoint, Fabric58ShellResponse, Fabric58ShellStep},
    },
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) law: ExplicitFabric58,
    pub(crate) membrane_damping: f64,
    pub(crate) hourglass: hourglass::Parameters,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct VelocityStep {
    pub(crate) corners: [[f64; 3]; 4],
    pub(crate) velocity: [[f64; 3]; 4],
    pub(crate) angular: [[f64; 3]; 4],
    pub(crate) dt: f64,
    pub(crate) time: f64,
    pub(crate) reference_start: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) geometry: kernel::Geometry,
    pub(crate) kinematics: kernel::Kinematics,
    pub(crate) strain: kernel::Strains,
    pub(crate) material: Fabric58ShellResponse,
    pub(crate) shell_stress: [f64; 5],
    pub(crate) old_shell_stress: [f64; 5],
    pub(crate) force: [f64; 24],
    pub(crate) hourglass: hourglass::Response,
    pub(crate) timestep: timestep::Response,
    pub(crate) reported_work_increment: f64,
    pub(crate) reported_work: f64,
    pub(crate) viscosity_coefficient: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Fabric58OrdinaryQuad {
    reference: Fabric58QuadReference,
    parameters: Parameters,
    point: Fabric58ShellPoint,
    strain: [f64; 8],
    shell_stress: [f64; 5],
    hourglass: hourglass::State,
    reported_work: f64,
    started: bool,
}
impl Fabric58OrdinaryQuad {
    /// Starts the quad from native reference geometry and material history.
    ///
    /// # Errors
    /// Rejects invalid reference strain, force, thickness or damping inputs.
    pub(crate) fn new(
        reference: Fabric58QuadReference,
        parameters: Parameters,
    ) -> Result<Self, String> {
        if !parameters.membrane_damping.is_finite()
            || parameters.membrane_damping < 0.
            || !parameters.hourglass.thickness.is_finite()
            || parameters.hourglass.thickness <= 0.
            || reference
                .strain
                .iter()
                .chain(&reference.resultants)
                .chain([&reference.reported_work])
                .any(|v| !v.is_finite())
        {
            return Err("invalid ordinary LAW58 initialization".into());
        }
        let point = Fabric58ShellPoint::new(parameters.law, reference.material);
        let mut strain = [0.; 8];
        strain[..3].copy_from_slice(&reference.strain);
        let mut shell_stress = [0.; 5];
        shell_stress[..3].copy_from_slice(
            &reference
                .resultants
                .map(|v| v / parameters.hourglass.thickness),
        );
        Ok(Self {
            reference,
            parameters,
            point,
            strain,
            shell_stress,
            hourglass: Default::default(),
            reported_work: 0.,
            started: false,
        })
    }

    pub(crate) fn material_state(&self) -> Fabric58State {
        self.point.material_state()
    }
    pub(crate) fn hourglass_state(&self) -> hourglass::State {
        self.hourglass
    }
    pub(crate) fn initial_energy(&self) -> f64 {
        self.reference.reported_work
    }

    /// Advances finite geometry, transported yarns, material, stabilization and forces atomically.
    ///
    /// # Errors
    /// Rejects a missing zero-step startup, invalid geometry or nonfinite updates.
    pub(crate) fn advance(&mut self, step: VelocityStep) -> Result<Response, String> {
        if !self.started && (step.dt != 0. || step.time > step.reference_start) {
            return Err("ordinary LAW58 quad requires its zero-step startup".into());
        }
        let geometry = kernel::Geometry::from_current(step.corners)?;
        let kinematics = geometry.kinematics(step.velocity, step.angular, step.dt)?;
        let strain = geometry.strains(&kinematics, self.strain, step.dt)?;
        let p = self.parameters.hourglass;
        // CDLEN3 supplies the unadjusted current length to the material caller.
        let stability = timestep::Parameters {
            local: geometry.local,
            area: geometry.area,
            thickness: p.thickness,
            processed_young: p.young,
            sound_speed: p.sound_speed,
            damping: self.parameters.membrane_damping,
            membrane_hourglass: p.membrane_coefficient,
            flexural_hourglass: p.flexural_coefficient,
            factor: timestep::ORIGINAL_FACTOR,
        };
        let length = stability.evaluate()?.length;
        let directions = self
            .reference
            .yarn_axes
            .directions(&step.corners, geometry.frame)?;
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
            characteristic_length: length,
            shear_factor: 0.,
            single_point: true,
        })?;
        let numerical = viscosity::Parameters {
            area: geometry.area,
            thickness: p.thickness,
            density: p.density,
            sound_speed: material.material.sound_speed,
            damping: self.parameters.membrane_damping,
        }
        .update(
            self.shell_stress,
            material.stress,
            std::array::from_fn(|i| strain.increment[i]),
            step.dt,
        )?;
        let mut hg = self.hourglass;
        let hourglass = hg.update(
            hourglass::Input {
                area: geometry.area,
                coefficient: geometry.coefficient,
                hourglass: geometry.hourglass,
                velocity: kinematics.velocity,
                dt: step.dt,
            },
            hourglass::Parameters {
                sound_speed: material.material.sound_speed,
                ..p
            },
        )?;
        // MULAWC bounds the material viscosity by DM before CFORC3 transforms it.
        let timestep = timestep::Parameters {
            sound_speed: material.material.sound_speed,
            damping: self
                .parameters
                .membrane_damping
                .max(material.material.maximum_viscosity),
            ..stability
        }
        .evaluate()?;
        let force = geometry.internal_force(
            numerical.stress,
            [0.; 3],
            p.thickness,
            kernel::HourglassLoads {
                force: std::array::from_fn(|axis| {
                    std::array::from_fn(|node| hourglass.force[axis][node])
                }),
                moment: hourglass.moment,
            },
        )?;
        // CCOEF3 refreshes VOL0 = current area * physical thickness at each
        // force epoch. The shared viscosity caller uses this same current volume.
        let reported_work_increment = numerical.work;
        let reported_work = self.reported_work + reported_work_increment;
        if !reported_work_increment.is_finite() || !reported_work.is_finite() {
            return Err("overflowing ordinary LAW58 reported work".into());
        }
        self.point = point;
        self.strain = strain.total;
        let old_shell_stress = self.shell_stress;
        self.shell_stress = numerical.stress;
        self.hourglass = hg;
        self.reported_work = reported_work;
        self.started = true;
        Ok(Response {
            geometry,
            kinematics,
            strain,
            material,
            shell_stress: numerical.stress,
            old_shell_stress,
            force,
            hourglass,
            timestep,
            reported_work_increment,
            reported_work,
            viscosity_coefficient: numerical.coefficient,
        })
    }
}
