//! Four-Gauss LAW19 fabric quadrilateral with one through-thickness material point.
//!
//! Conditional QBAT formulation only. The original LEAK deck selects IHBE=4
//! and CFORC3/MHVIS3, so this is not its runtime quadrilateral implementation.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared QBAT kernel supplies other formulations and diagnostics."
)]
#[path = "qbat_geometry.rs"]
pub(crate) mod kernel;

#[doc(inline)]
pub use kernel::flat_velocity::Npt1Parameters;

use sonium_fem::physics::solid::{
    plasticity::fabric19::{ExplicitFabric19, Fabric19State},
    shell::{
        fabric_reference::FabricQuadReference,
        fabric19_point::{Fabric19Frame, Fabric19ShellPoint, Fabric19ShellStep},
    },
};

/// Current coordinates and independent velocity-operator engineering increments.
#[derive(Debug, Clone, Copy)]
pub struct QuadStep {
    /// Current physical corners in original node order.
    pub corners: [[f64; 3]; 4],
    /// Per-Gauss engineering increments `[xx,yy,xy,yz,zx]`.
    /// All four membrane shear increments must equal the constant QBAT shear.
    pub increments: [[f64; 5]; 4],
    /// Current material-update time.
    pub time: f64,
    /// Reference activation time, zero without a sensor.
    pub reference_start: f64,
}

/// Material-only quadrilateral force/work response before numerical stabilization.
#[derive(Debug, Clone, Copy)]
pub struct QuadResponse {
    /// Global nodal force/moment vector, six entries per corner.
    pub force: [f64; 24],
    /// Material work increment with the constant membrane-shear quadrature.
    pub material_work_increment: f64,
    /// Cumulative quadrature-adjusted material work.
    pub material_work: f64,
    /// Per-Gauss physical shell stresses in `[xx,yy,xy,yz,zx]` order.
    pub shell_stress: [[f64; 5]; 4],
}

/// Nodal velocity input for the explicit finite-step quad response.
#[derive(Debug, Clone, Copy)]
pub struct VelocityStep {
    /// Current physical corners in original node order.
    pub corners: [[f64; 3]; 4],
    /// Global nodal translation velocities.
    pub velocity: [[f64; 3]; 4],
    /// Global nodal angular velocities.
    pub angular: [[f64; 3]; 4],
    /// Current nonnegative explicit timestep.
    pub dt: f64,
    /// Current material-update time.
    pub time: f64,
    /// Reference activation time, zero without a sensor.
    pub reference_start: f64,
}

/// Material and numerical forces with separate cumulative source work observations.
#[derive(Debug, Clone, Copy)]
pub struct AdvanceResponse {
    /// Complete global material plus numerical force/moment vector.
    pub force: [f64; 24],
    /// Material-only force and quadrature-adjusted material work.
    pub material: QuadResponse,
    /// Numerical contribution included by the source's internal-energy report.
    pub reported_numerical_work: f64,
    /// Source EVIS observation: primary normal viscosity plus NPT1 modal work.
    pub source_viscous_work: f64,
    /// Full primary numerical constitutive integral, including membrane shear.
    pub primary_constitutive_work: f64,
    /// Separate cumulative NPT1 stabilization modal work.
    pub stabilization_work: f64,
}

/// Native ISMSTR11 LAW19 quadrilateral material and force history.
///
/// `advance` supplies finite-step flat velocity kinematics and NPT1 numerical
/// stabilization. Nodal mass, contact and the transient nodal integration loop
/// remain the caller's responsibility. `update` is the separate material-only
/// primitive; use `advance` consistently when advancing numerical histories.
#[derive(Debug, Clone)]
pub struct Fabric19Quad {
    reference: FabricQuadReference,
    thickness: f64,
    shear_factor: f64,
    points: [Fabric19ShellPoint; 4],
    transverse: [[f64; 2]; 4],
    material_work: f64,
    numerical_stress: [[f64; 8]; 4],
    reported_numerical_work: f64,
    source_viscous_work: f64,
    primary_constitutive_work: f64,
    stabilization_work: f64,
}

impl Fabric19Quad {
    /// Builds a quad from raw folded/reference coordinates and processed fiber direction.
    ///
    /// # Errors
    /// Rejects invalid geometry, thickness, shear correction or fiber direction.
    pub fn new(
        folded: [[f64; 3]; 4],
        unfolded: [[f64; 3]; 4],
        law: ExplicitFabric19,
        direction: [f64; 2],
        thickness: f64,
        shear_factor: f64,
    ) -> Result<Self, String> {
        if !thickness.is_finite()
            || thickness <= 0.
            || !shear_factor.is_finite()
            || shear_factor < 0.
        {
            return Err("invalid LAW19 quadrilateral thickness or shear factor".into());
        }
        let reference = FabricQuadReference::from_corners(folded, unfolded, 0)?;
        let point = Fabric19ShellPoint::new(law, Fabric19Frame::new(direction)?);
        Ok(Self {
            reference,
            thickness,
            shear_factor,
            points: [point; 4],
            transverse: [[0.; 2]; 4],
            material_work: 0.,
            numerical_stress: [[0.; 8]; 4],
            reported_numerical_work: 0.,
            source_viscous_work: 0.,
            primary_constitutive_work: 0.,
            stabilization_work: 0.,
        })
    }

    /// Returns independent committed material states in Gauss order.
    pub fn material_states(&self) -> [Fabric19State; 4] {
        self.points.map(|point| point.material_state())
    }

    /// Advances material/numerical histories from global nodal velocities.
    ///
    /// The source internal-energy report includes old numerical normal stress
    /// and the trapezoidal constant-shear numerical term. Source EVIS and the
    /// complete primary constitutive work remain separate observations.
    ///
    /// # Errors
    /// Rejects invalid kinematics/material/numerical input, mismatched thickness
    /// or nonfinite forces/work. No history changes on failure.
    pub fn advance(
        &mut self,
        step: VelocityStep,
        parameters: Npt1Parameters,
    ) -> Result<AdvanceResponse, String> {
        if parameters.thickness != self.thickness {
            return Err("LAW19 material and numerical thicknesses differ".into());
        }
        let geometry =
            kernel::Geometry::from_small_strain_reference(step.corners, self.reference.local)?;
        let k = geometry.flat_kinematics(step.velocity, step.angular, step.dt)?;
        let mut increments = [[0.; 5]; 4];
        for (gauss, increment) in increments.iter_mut().enumerate() {
            let rate = geometry.flat_strain_rates(gauss, &k)?;
            *increment = [rate[0], rate[1], rate[2], rate[4], rate[3]].map(|v| v * step.dt);
        }
        let mut candidate = self.clone();
        let material = candidate.update(QuadStep {
            corners: step.corners,
            increments,
            time: step.time,
            reference_start: step.reference_start,
        })?;
        let numerical = geometry.npt1_numerical_response(&k, parameters, step.dt)?;
        let mut reported_increment = 0.;
        for (gauss, increment) in increments.iter().enumerate() {
            let weights = geometry.work_weights(gauss, self.thickness)?;
            reported_increment += 0.5
                * (weights[0] * self.numerical_stress[gauss][0] * increment[0]
                    + weights[1] * self.numerical_stress[gauss][1] * increment[1]);
            reported_increment += 0.5
                * weights[2]
                * (self.numerical_stress[gauss][2] + numerical.stress[gauss][2])
                * increment[2];
        }
        candidate.reported_numerical_work += reported_increment;
        candidate.source_viscous_work += numerical.reported_work;
        candidate.primary_constitutive_work += numerical.primary_constitutive_work;
        candidate.stabilization_work += numerical.stabilization_work;
        candidate.numerical_stress = numerical.stress;
        let force = std::array::from_fn(|i| material.force[i] + numerical.force[i]);
        if force.iter().any(|v| !v.is_finite())
            || [
                candidate.reported_numerical_work,
                candidate.source_viscous_work,
                candidate.primary_constitutive_work,
                candidate.stabilization_work,
            ]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite LAW19 advanced force or numerical work".into());
        }
        let result = AdvanceResponse {
            force,
            material,
            reported_numerical_work: candidate.reported_numerical_work,
            source_viscous_work: candidate.source_viscous_work,
            primary_constitutive_work: candidate.primary_constitutive_work,
            stabilization_work: candidate.stabilization_work,
        };
        *self = candidate;
        Ok(result)
    }

    /// Updates total membrane strain, fabric history, shell forces and material work.
    ///
    /// CBAENER/CBAENERS replace per-Gauss membrane shear work with the constant
    /// element shear quadrature. Single-through-thickness material moments are
    /// zero; numerical bending stabilization belongs to the caller.
    ///
    /// # Errors
    /// Rejects invalid geometry/increments, unequal constant shear increments,
    /// material errors or nonfinite force/work. No histories change on failure.
    pub fn update(&mut self, step: QuadStep) -> Result<QuadResponse, String> {
        if step.increments.iter().flatten().any(|v| !v.is_finite())
            || step
                .increments
                .iter()
                .any(|inc| inc[2] != step.increments[0][2])
        {
            return Err(
                "invalid LAW19 quadrilateral increments or nonconstant membrane shear".into(),
            );
        }
        let geometry =
            kernel::Geometry::from_small_strain_reference(step.corners, self.reference.local)?;
        let mut points = self.points;
        let mut transverse = self.transverse;
        let mut stress = [[0.; 8]; 4];
        let mut shell_stress = [[0.; 5]; 4];
        let mut work = 0.;
        let mut old_average_shear = 0.;
        let mut new_average_shear = 0.;
        for (gauss, point) in points.iter_mut().enumerate() {
            let total = geometry.small_strain_membrane(gauss, step.corners)?;
            transverse[gauss][0] += step.increments[gauss][3];
            transverse[gauss][1] += step.increments[gauss][4];
            let old = point.shell_stress();
            let response = point.update(Fabric19ShellStep {
                total_strain: [
                    total[0],
                    total[1],
                    total[2],
                    transverse[gauss][0],
                    transverse[gauss][1],
                ],
                strain_increment: step.increments[gauss],
                time: step.time,
                reference_start: step.reference_start,
                shear_factor: self.shear_factor,
            })?;
            shell_stress[gauss] = response.stress;
            let [xx, yy, xy, yz, zx] = response.stress;
            stress[gauss] = [xx, yy, xy, zx, yz, 0., 0., 0.];
            let weights = geometry.work_weights(gauss, self.thickness)?;
            work += response.work_increment_density * weights[0];
            // CBAENER before and after MULAW removes each Gauss shear term.
            work -= 0.5 * old[2] * step.increments[gauss][2] * weights[0];
            work -= 0.5 * xy * step.increments[gauss][2] * weights[0];
            old_average_shear += 0.25 * old[2];
            new_average_shear += 0.25 * xy;
        }
        // CBAENERS restores old/new averaged membrane shear at the whole area.
        let volume = self.reference.area * self.thickness;
        work += 0.5 * old_average_shear * step.increments[0][2] * volume;
        work += 0.5 * new_average_shear * step.increments[0][2] * volume;
        let force = geometry.internal_force(stress, self.thickness)?;
        let material_work = self.material_work + work;
        if !material_work.is_finite() || force.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite LAW19 quadrilateral force or work".into());
        }
        self.points = points;
        self.transverse = transverse;
        self.material_work = material_work;
        Ok(QuadResponse {
            force,
            material_work_increment: work,
            material_work,
            shell_stress,
        })
    }
}
