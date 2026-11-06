//! Stateful original IHBE4 LAW19 quad with MHVIS3 and ordinary membrane viscosity.
//!
//! Couples the observed CFORC3/ISMSTR11/ISHFRAM0/NPT1 path. Preload energy,
//! dynamic material-caller work and source hourglass work remain separate.
//! Returns selected element timestep/stiffness limits. Nodal integration,
//! global timestep selection, pressure and contact belong to the caller.

// Rust guideline compliant 2026-02-21
#[path = "cforc_hourglass.rs"]
pub(crate) mod hourglass;
#[path = "cforc_geometry.rs"]
pub(crate) mod kernel;
#[path = "cforc_timestep.rs"]
pub(crate) mod timestep;
#[path = "tr3_viscosity.rs"]
mod viscosity;

use sonium_fem::physics::solid::{
    plasticity::fabric19::{ExplicitFabric19, Fabric19State},
    shell::{
        fabric_reference::FabricQuadReference,
        fabric19_point::{Fabric19Frame, Fabric19Preload, Fabric19ShellPoint, Fabric19ShellStep},
    },
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) law: ExplicitFabric19,
    pub(crate) direction: [f64; 2],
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
    pub(crate) material_stress: [f64; 5],
    pub(crate) shell_stress: [f64; 5],
    pub(crate) old_shell_stress: [f64; 5],
    pub(crate) force: [f64; 24],
    pub(crate) hourglass: hourglass::Response,
    pub(crate) timestep: timestep::Response,
    pub(crate) reported_work_increment: f64,
    pub(crate) reported_work: f64,
    pub(crate) viscosity_coefficient: f64,
    pub(crate) sound_speed: f64,
    pub(crate) compression_factor: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Fabric19OrdinaryQuad {
    reference: FabricQuadReference,
    parameters: Parameters,
    point: Fabric19ShellPoint,
    strain: [f64; 8],
    shell_stress: [f64; 5],
    hourglass: hourglass::State,
    reported_work: f64,
    initial_energy: f64,
    started: bool,
}
impl Fabric19OrdinaryQuad {
    /// Builds the selected ordinary quad from independently computed reference preload.
    ///
    /// The first advance must be a zero-duration update at/before reference
    /// activation. Material history resets there as in the original engine.
    ///
    /// # Errors
    /// Rejects invalid preload, reference geometry or numerical parameters.
    pub(crate) fn new(
        reference: FabricQuadReference,
        preload: Fabric19Preload,
        parameters: Parameters,
    ) -> Result<Self, String> {
        if preload
            .strain
            .iter()
            .chain(&preload.shell_stress)
            .chain(&preload.reference_stress)
            .any(|v| !v.is_finite())
            || !preload.work_density.is_finite()
            || !parameters.membrane_damping.is_finite()
            || parameters.membrane_damping < 0.
        {
            return Err("invalid ordinary LAW19 quad initialization".into());
        }
        let local: [f64; 6] = std::array::from_fn(|i| reference.local[1 + i / 2][i % 2]);
        // Construct a planar copy solely to validate the frozen reference operators.
        let corners = reference.local.map(|[x, y]| [x, y, 0.]);
        let geometry = kernel::Geometry::from_corners(corners, local)?;
        let input = hourglass::Input {
            area: geometry.area,
            coefficient: geometry.coefficient,
            hourglass: geometry.hourglass,
            velocity: [[0.; 4]; 3],
            dt: 0.,
        };
        hourglass::State::default().update(input, parameters.hourglass)?;
        let point =
            Fabric19ShellPoint::new(parameters.law, Fabric19Frame::new(parameters.direction)?);
        let mut strain = [0.; 8];
        strain[..3].copy_from_slice(&preload.strain);
        let mut shell_stress = [0.; 5];
        shell_stress[..3].copy_from_slice(&preload.shell_stress);
        let initial_energy = preload.work_density * parameters.hourglass.thickness * reference.area;
        if !initial_energy.is_finite() {
            return Err("overflowing ordinary quad preload energy".into());
        }
        Ok(Self {
            reference,
            parameters,
            point,
            strain,
            shell_stress,
            hourglass: Default::default(),
            reported_work: 0.,
            initial_energy,
            started: false,
        })
    }
    pub(crate) fn material_state(&self) -> Fabric19State {
        self.point.material_state()
    }
    pub(crate) fn hourglass_state(&self) -> hourglass::State {
        self.hourglass
    }
    pub(crate) fn initial_energy(&self) -> f64 {
        self.initial_energy
    }

    /// Advances material, numerical and force histories atomically.
    ///
    /// The one-point shell has zero transverse shear correction and material
    /// moments. Curvature/transverse strain still advance; MHVIS3 supplies
    /// transverse flexural hourglass forces and zero rotational moments.
    ///
    /// # Errors
    /// Rejects an omitted startup reset, invalid inputs or nonfinite responses.
    /// Failure preserves all committed material, strain, force and work histories.
    pub(crate) fn advance(&mut self, step: VelocityStep) -> Result<Response, String> {
        if !self.started && (step.dt != 0. || step.time > step.reference_start) {
            return Err("ordinary quad requires its initial zero-step reference reset".into());
        }
        let local: [f64; 6] = std::array::from_fn(|i| self.reference.local[1 + i / 2][i % 2]);
        let geometry = kernel::Geometry::from_corners(step.corners, local)?;
        let kinematics = geometry.kinematics(step.velocity, step.angular, step.dt)?;
        let strain = geometry.strains(&kinematics, self.strain, step.dt)?;
        let mut point = self.point;
        let material = point.update(Fabric19ShellStep {
            total_strain: std::array::from_fn(|i| strain.total[i]),
            strain_increment: std::array::from_fn(|i| strain.increment[i]),
            time: step.time,
            reference_start: step.reference_start,
            shear_factor: 0.,
        })?;
        let p = self.parameters.hourglass;
        let numerical = viscosity::Parameters {
            area: geometry.area,
            thickness: p.thickness,
            density: p.density,
            sound_speed: material.sound_speed,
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
                sound_speed: material.sound_speed,
                ..p
            },
        )?;
        let loads = kernel::HourglassLoads {
            force: std::array::from_fn(|axis| {
                std::array::from_fn(|node| hourglass.force[axis][node])
            }),
            moment: hourglass.moment,
        };
        let timestep = timestep::Parameters {
            local: geometry.local,
            area: geometry.area,
            thickness: p.thickness,
            processed_young: p.young,
            sound_speed: material.sound_speed,
            damping: self.parameters.membrane_damping,
            membrane_hourglass: p.membrane_coefficient,
            flexural_hourglass: p.flexural_coefficient,
            factor: timestep::ORIGINAL_FACTOR,
        }
        .evaluate()?;
        let force = geometry.internal_force(numerical.stress, [0.; 3], p.thickness, loads)?;
        let reported_work = self.reported_work + numerical.work;
        if !reported_work.is_finite() {
            return Err("overflowing ordinary quad reported work".into());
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
            material_stress: material.stress,
            shell_stress: numerical.stress,
            old_shell_stress,
            force,
            hourglass,
            timestep,
            reported_work_increment: numerical.work,
            reported_work,
            viscosity_coefficient: numerical.coefficient,
            sound_speed: material.sound_speed,
            compression_factor: material.compression_factor,
        })
    }
}
