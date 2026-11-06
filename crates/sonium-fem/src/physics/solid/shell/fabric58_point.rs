//! Distinct LAW58 yarn-direction transforms and undamped shell reference preload.
//!
//! The geometry caller supplies two normalized, evolving yarn directions in
//! the shell plane. They need not be orthogonal. Reference corner interpolation
//! and transport of the parametric yarn axes belong to the geometry caller.

// Rust guideline compliant 2026-10-09

use super::super::plasticity::fabric58::{
    ExplicitFabric58, Fabric58Response, Fabric58State, Fabric58Step,
};

/// Two normalized convected yarn directions expressed in the shell plane.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58Directions {
    directions: [[f64; 2]; 2],
    shear_tangent: f64,
}

impl Fabric58Directions {
    /// Accepts the caller's normalized yarn directions without orthogonalizing them.
    ///
    /// # Errors
    /// Rejects nonfinite, nonunit, or collinear directions and overflowing shear tangents.
    pub fn new(directions: [[f64; 2]; 2]) -> Result<Self, String> {
        for direction in directions {
            let norm = direction[0] * direction[0] + direction[1] * direction[1];
            if !norm.is_finite() || (norm - 1.).abs() > 1e-12 {
                return Err("LAW58 requires two normalized yarn directions".into());
            }
        }
        let [[r1, s1], [r2, s2]] = directions;
        let determinant = r1 * s2 - r2 * s1;
        let shear_tangent = (r1 * r2 + s1 * s2) / determinant;
        if determinant == 0. || !shear_tangent.is_finite() {
            return Err("collinear LAW58 yarn directions".into());
        }
        Ok(Self {
            directions,
            shear_tangent,
        })
    }

    /// Returns the two processed shell-plane yarn directions.
    pub fn directions(self) -> [[f64; 2]; 2] {
        self.directions
    }

    /// Returns the total tangent of the yarn shear angle.
    pub fn shear_tangent(self) -> f64 {
        self.shear_tangent
    }

    /// Projects normal increments and supplies the total yarn shear tangent.
    ///
    /// The input is shell membrane strain `[xx, yy, engineering_xy]`.
    /// The returned third component is a total angle tangent, not an increment.
    ///
    /// # Errors
    /// Rejects nonfinite inputs or overflowing projected strains.
    pub fn strain_to_yarn(self, strain: [f64; 3]) -> Result<[f64; 3], String> {
        let [[r1, s1], [r2, s2]] = self.directions;
        let xy = 0.5 * strain[2];
        let projected = [
            r1 * r1 * strain[0] + s1 * s1 * strain[1] + 2. * r1 * s1 * xy,
            r2 * r2 * strain[0] + s2 * s2 * strain[1] + 2. * r2 * s2 * xy,
            self.shear_tangent,
        ];
        if strain.iter().chain(&projected).any(|v| !v.is_finite()) {
            return Err("invalid LAW58 shell strain projection".into());
        }
        Ok(projected)
    }

    /// Transforms yarn membrane stresses into the shell plane.
    ///
    /// Follows the separate LAW58 transform in MULAWC and CM58_REFSTA, preserving
    /// the two independent directions rather than using an orthogonal rotation.
    ///
    /// # Errors
    /// Rejects nonfinite inputs or overflowing transformed stresses.
    pub fn stress_to_shell(self, stress: [f64; 3]) -> Result<[f64; 3], String> {
        let [[r1, s1], [r2, s2]] = self.directions;
        let rs3 = s1 * s2 - r1 * r2;
        let r3r3 = 0.5 * (1. + s1 * r2 + r1 * s2);
        let s3s3 = 0.5 * (1. - s1 * r2 - r1 * s2);
        let transformed = [
            r1 * r1 * stress[0] + r2 * r2 * stress[1] - rs3 * stress[2],
            s1 * s1 * stress[0] + s2 * s2 * stress[1] + rs3 * stress[2],
            r1 * s1 * stress[0] + r2 * s2 * stress[1] + (r3r3 - s3s3) * stress[2],
        ];
        if stress.iter().chain(&transformed).any(|v| !v.is_finite()) {
            return Err("invalid LAW58 yarn stress transformation".into());
        }
        Ok(transformed)
    }
}

/// Shell kinematics and geometry supplied to the dynamic LAW58 material caller.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58ShellStep {
    /// Current normalized convected yarn directions.
    pub directions: Fabric58Directions,
    /// Shell increments `[xx, yy, engineering_xy, yz, zx]`.
    pub increment: [f64; 5],
    /// Accumulated shell normal strains.
    pub total_strain: [f64; 2],
    /// Current force epoch and reference activation time.
    pub time: f64,
    /// Time before which reference elastic stresses are suppressed.
    pub reference_start: f64,
    /// Nonnegative material update interval, including the initial zero step.
    pub dt: f64,
    /// Positive current density.
    pub density: f64,
    /// Positive current projected shell area.
    pub area: f64,
    /// Positive integration layer thickness.
    pub layer_thickness: f64,
    /// Positive current characteristic element length.
    pub characteristic_length: f64,
    /// Shell transverse shear correction.
    pub shear_factor: f64,
    /// Selects single-point material warp attenuation.
    pub single_point: bool,
}

/// Dynamic material observations and assembled shell stress before numerical stabilization.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58ShellResponse {
    /// Separate elastic and viscous yarn stresses and stability observations.
    pub material: Fabric58Response,
    /// Shell stress including membrane damping and elastic transverse stress.
    pub stress: [f64; 5],
}

/// Stateful LAW58 dynamic material caller with independently transported yarn directions.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58ShellPoint {
    law: ExplicitFabric58,
    state: Fabric58State,
}

impl Fabric58ShellPoint {
    /// Starts dynamic updates from independently initialized material history.
    pub fn new(law: ExplicitFabric58, state: Fabric58State) -> Self {
        Self { law, state }
    }

    /// Returns committed yarn history for geometry and output observations.
    pub fn material_state(&self) -> Fabric58State {
        self.state
    }

    /// Advances material history and transforms its response into shell stresses.
    ///
    /// Follows the ISMSTR4, no-failure MULAWC path. Membrane elastic and viscous
    /// stresses transform together; transverse components retain elastic stresses
    /// alone. Geometry, hourglass forces and additional shell viscosity belong to
    /// the caller. Failure preserves the complete previous material history.
    ///
    /// # Errors
    /// Rejects invalid material kinematics, geometry, or overflowing shell stresses.
    pub fn update(&mut self, step: Fabric58ShellStep) -> Result<Fabric58ShellResponse, String> {
        let yarn = step.directions.strain_to_yarn([
            step.increment[0],
            step.increment[1],
            step.increment[2],
        ])?;
        let mut state = self.state;
        let material = self.law.update(
            &mut state,
            Fabric58Step {
                increment: [
                    yarn[0],
                    yarn[1],
                    yarn[2],
                    step.increment[3],
                    step.increment[4],
                ],
                shell_strain: step.total_strain,
                time: step.time,
                reference_start: step.reference_start,
                dt: step.dt,
                density: step.density,
                area: step.area,
                layer_thickness: step.layer_thickness,
                characteristic_length: step.characteristic_length,
                shear_factor: step.shear_factor,
                single_point: step.single_point,
            },
        )?;
        let membrane = step.directions.stress_to_shell(std::array::from_fn(|i| {
            material.stress[i] + material.viscous_stress[i]
        }))?;
        let stress = [
            membrane[0],
            membrane[1],
            membrane[2],
            material.stress[3],
            material.stress[4],
        ];
        self.state = state;
        Ok(Fabric58ShellResponse { material, stress })
    }
}

/// One reference-preload update before dynamic shell force assembly.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58PreloadResponse {
    /// Unshifted shell membrane force resultants, including physical thickness.
    pub resultants: [f64; 3],
    /// Trapezoidal membrane-resultant work before the legacy extra thickness factor.
    pub membrane_work_increment: f64,
    /// Original CM58_REFSTA work observation, including its extra thickness factor.
    pub reported_work_increment: f64,
}

/// Analytic LAW58 reference state, shell resultants, and separate preload work observations.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58PreloadPoint {
    law: ExplicitFabric58,
    state: Fabric58State,
    resultants: [f64; 3],
    membrane_work: f64,
    reported_work: f64,
}

impl Fabric58PreloadPoint {
    /// Starts reference integration from initialized yarn state and zero shell forces.
    pub fn new(law: ExplicitFabric58, state: Fabric58State) -> Self {
        Self {
            law,
            state,
            resultants: [0.; 3],
            membrane_work: 0.,
            reported_work: 0.,
        }
    }

    /// Returns the material history for subsequent independent runtime updates.
    pub fn material_state(&self) -> Fabric58State {
        self.state
    }

    /// Returns the original reference-preload energy observation.
    pub fn reported_work(&self) -> f64 {
        self.reported_work
    }

    /// Returns membrane-resultant work without the source's extra thickness factor.
    pub fn membrane_work(&self) -> f64 {
        self.membrane_work
    }

    /// Integrates one reference increment, preserving all histories on failure.
    ///
    /// The caller supplies current directions, membrane increment, total shell
    /// strain, area, and thickness from the reference-geometry interpolation.
    /// Both work observations use independently evaluated old and new resultants.
    /// Their difference is a reporting correction, not a conservation certificate.
    ///
    /// # Errors
    /// Rejects invalid geometry, material updates, or overflowing forces/work.
    pub fn update(
        &mut self,
        directions: Fabric58Directions,
        increment: [f64; 3],
        total_strain: [f64; 3],
        area: f64,
        thickness: f64,
    ) -> Result<Fabric58PreloadResponse, String> {
        if [area, thickness].iter().any(|v| !v.is_finite() || *v <= 0.)
            || total_strain.iter().any(|v| !v.is_finite())
        {
            return Err("invalid LAW58 reference shell geometry".into());
        }
        let mut state = self.state;
        let stress = self.law.reference_update(
            &mut state,
            directions.strain_to_yarn(increment)?,
            [total_strain[0], total_strain[1]],
        )?;
        let shell = directions.stress_to_shell(stress)?;
        let resultants = shell.map(|v| thickness * v);
        let old = self.resultants[0] * increment[0]
            + self.resultants[1] * increment[1]
            + self.resultants[2] * increment[2];
        let new = resultants[0] * increment[0]
            + resultants[1] * increment[1]
            + resultants[2] * increment[2];
        let membrane_work_increment = (old + new) * 0.5 * area;
        // CM58_REFSTA first forms THK*stress, then multiplies its work by THK again.
        let reported_work_increment = (old + new) * 0.5 * thickness * area;
        let membrane_work = self.membrane_work + membrane_work_increment;
        let reported_work = self.reported_work + reported_work_increment;
        if resultants
            .iter()
            .chain([
                &membrane_work_increment,
                &reported_work_increment,
                &membrane_work,
                &reported_work,
            ])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing LAW58 reference forces or work".into());
        }
        self.state = state;
        self.resultants = resultants;
        self.membrane_work = membrane_work;
        self.reported_work = reported_work;
        Ok(Fabric58PreloadResponse {
            resultants,
            membrane_work_increment,
            reported_work_increment,
        })
    }
}
