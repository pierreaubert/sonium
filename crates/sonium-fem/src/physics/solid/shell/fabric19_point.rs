//! LAW19 shell material points with orthotropic rotation and independent work increments.

// Rust guideline compliant 2026-02-21
use super::super::plasticity::fabric19::{ExplicitFabric19, Fabric19State};

/// Processed orthotropic direction in the corotational shell plane.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19Frame {
    direction: [f64; 2],
}

impl Fabric19Frame {
    /// Projects a defined global material vector into the reference shell plane.
    ///
    /// Follows CORTHINI/CORTHDIR for ordinary SH_ORTH properties, with `phi`
    /// in radians. `axes` are the orthonormal reference shell axes in global
    /// coordinates. This does not implement local orthotropy overrides or draping.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, nonorthonormal axes, or a projected vector
    /// shorter than the starter's defined-direction threshold of `1e-3`.
    pub fn from_global_vector(
        axes: [[f64; 3]; 3],
        vector: [f64; 3],
        phi: f64,
    ) -> Result<Self, String> {
        fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        if !phi.is_finite()
            || vector
                .iter()
                .chain(axes.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("nonfinite fabric material direction inputs".into());
        }
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1. } else { 0. };
                if (dot(axes[i], axes[j]) - expected).abs() > 1e-12 {
                    return Err("fabric material direction requires orthonormal shell axes".into());
                }
            }
        }
        let normal_component = dot(vector, axes[2]);
        let projected: [f64; 3] =
            std::array::from_fn(|i| vector[i] - normal_component * axes[2][i]);
        let norm = dot(projected, projected).sqrt();
        // CORTHINI rejects defined orthotropy vectors below EM3 after projection.
        if !norm.is_finite() || norm < 1e-3 {
            return Err("defined fabric material vector collapses in the reference plane".into());
        }
        let projected = projected.map(|v| v / norm);
        let r = dot(projected, axes[0]);
        let s = dot(projected, axes[1]);
        let cosine = phi.cos();
        let sine = phi.sin();
        Self::new([r * cosine - s * sine, s * cosine + r * sine])
    }

    /// Returns the processed local material direction without renormalization.
    pub fn direction(self) -> [f64; 2] {
        self.direction
    }

    /// Accepts the starter's normalized local material direction without renormalization.
    ///
    /// # Errors
    /// Rejects nonfinite directions or a squared length more than `1e-12` from one.
    pub fn new(direction: [f64; 2]) -> Result<Self, String> {
        let norm = direction[0] * direction[0] + direction[1] * direction[1];
        if !norm.is_finite() || (norm - 1.).abs() > 1e-12 {
            return Err("LAW19 requires a normalized processed material direction".into());
        }
        Ok(Self { direction })
    }

    fn strain_to_material(self, strain: [f64; 5]) -> [f64; 5] {
        let [r, s] = self.direction;
        // ROTOV receives tensor shear and the caller converts back to engineering
        // shear afterward. Preserve those operations and their grouping.
        let xy = 0.5 * strain[2];
        let yz = 0.5 * strain[3];
        let zx = 0.5 * strain[4];
        [
            r * r * strain[0] + s * s * strain[1] + 2. * r * s * xy,
            s * s * strain[0] + r * r * strain[1] - 2. * s * r * xy,
            2. * (-r * s * strain[0] + s * r * strain[1] + (r * r - s * s) * xy),
            2. * (-s * zx + r * yz),
            2. * (r * zx + s * yz),
        ]
    }

    fn stress_to_shell(self, stress: [f64; 5]) -> [f64; 5] {
        let [r, s] = self.direction;
        [
            r * r * stress[0] + s * s * stress[1] - 2. * r * s * stress[2],
            s * s * stress[0] + r * r * stress[1] + 2. * s * r * stress[2],
            r * s * stress[0] - s * r * stress[1] + (r * r - s * s) * stress[2],
            s * stress[4] + r * stress[3],
            r * stress[4] - s * stress[3],
        ]
    }
}

/// Reference preload stresses, offsets, and work before the runtime reference reset.
///
/// This is CM19INI membrane initialization. Unshifted stress does preload work.
/// The law supplied here uses the legacy initializer PM55 offset flag. The
/// modern LAW19 reader instead assigns runtime ZEROSTRESS to UPARAM14 and does
/// not assign PM55; actual source startup therefore has zero saved offsets.
/// Runtime shell points normally start their material work at zero afterward.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19Preload {
    /// Accumulated reference-plane engineering membrane strain `[xx, yy, xy]`.
    pub strain: [f64; 3],
    /// Final unshifted membrane stress in shell axes.
    pub shell_stress: [f64; 3],
    /// Saved material-axis membrane reference offset, zero when legacy PM55 is zero.
    pub reference_stress: [f64; 3],
    /// Initial membrane work per reference volume.
    pub work_density: f64,
}

impl Fabric19Preload {
    /// Integrates fixed reference preload increments using the starter's stress lifecycle.
    ///
    /// `iterations=0` selects the original default of 100. Multiply the resulting
    /// work density by reference area and thickness to obtain element energy.
    ///
    /// # Errors
    /// Rejects nonfinite increments or overflowing strain, stress, or work.
    pub fn from_increment(
        law: ExplicitFabric19,
        frame: Fabric19Frame,
        increment: [f64; 3],
        iterations: usize,
    ) -> Result<Self, String> {
        if increment.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite fabric reference preload increment".into());
        }
        let iterations = if iterations == 0 { 100 } else { iterations };
        let mut result = Self {
            strain: [0.; 3],
            shell_stress: [0.; 3],
            reference_stress: [0.; 3],
            work_density: 0.,
        };
        for _ in 0..iterations {
            let strain = std::array::from_fn(|i| result.strain[i] + increment[i]);
            result.advance_reference(law, frame, strain, increment)?;
        }
        Ok(result)
    }

    // CM19INI accepts independently evaluated total strains and work increments.
    pub(super) fn advance_reference(
        &mut self,
        law: ExplicitFabric19,
        frame: Fabric19Frame,
        strain: [f64; 3],
        increment: [f64; 3],
    ) -> Result<(), String> {
        if strain.iter().chain(&increment).any(|v| !v.is_finite()) {
            return Err("nonfinite fabric reference preload state".into());
        }
        let total = frame.strain_to_material([strain[0], strain[1], strain[2], 0., 0.]);
        let (stress, reference) = law.preload_stress([total[0], total[1], total[2]])?;
        let shell = frame.stress_to_shell([stress[0], stress[1], stress[2], 0., 0.]);
        let mut work = self.shell_stress[0] * increment[0]
            + self.shell_stress[1] * increment[1]
            + self.shell_stress[2] * increment[2];
        work = work + shell[0] * increment[0] + shell[1] * increment[1] + shell[2] * increment[2];
        let work_density = self.work_density + 0.5 * work;
        if !work_density.is_finite() || shell.iter().any(|v| !v.is_finite()) {
            return Err("overflowing fabric reference preload work".into());
        }
        self.strain = strain;
        self.shell_stress.copy_from_slice(&shell[..3]);
        self.reference_stress = reference;
        self.work_density = work_density;
        Ok(())
    }
}

/// Shell-coordinate total strains and independently evaluated strain increments.
///
/// Both arrays use engineering order `[xx, yy, xy, yz, zx]`. For ISMSTR11 the
/// membrane total strain comes from displacement; the increment still comes
/// from the shell velocity operator. Subtracting successive totals changes
/// the original material work and must not substitute for that increment.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19ShellStep {
    /// Current total engineering strain in shell axes.
    pub total_strain: [f64; 5],
    /// Current engineering strain increment in shell axes.
    pub strain_increment: [f64; 5],
    /// Current source material-update time.
    pub time: f64,
    /// Reference activation time, zero without a sensor.
    pub reference_start: f64,
    /// Transverse shear correction, applied by the material law.
    pub shear_factor: f64,
}

/// Updated shell stresses and material work before spatial integration.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19ShellResponse {
    /// Physical shell stress in `[xx, yy, xy, yz, zx]` order.
    pub stress: [f64; 5],
    /// Trapezoidal material work increment per integration-point volume.
    ///
    /// Numerical viscosity, any separate quadrature/force work defect and
    /// preexisting numerical-stress contributions to reported work belong
    /// to the shell caller and are not included here.
    pub work_increment_density: f64,
    /// Principal compression reduction before reference-offset subtraction.
    pub compression_factor: f64,
    /// Original tensile sound speed for the element timestep.
    pub sound_speed: f64,
}

/// Stateful single-through-thickness LAW19 shell material point.
///
/// Material stresses and signed reference offsets remain in material axes.
/// Shell stresses are stored separately for the shell-coordinate trapezoidal
/// work update. Quadrilateral Gauss points each require an independent point.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19ShellPoint {
    law: ExplicitFabric19,
    frame: Fabric19Frame,
    material: Fabric19State,
    shell_stress: [f64; 5],
    work_density: f64,
}

impl Fabric19ShellPoint {
    /// Creates a point with zero committed stress, offset and work.
    pub fn new(law: ExplicitFabric19, frame: Fabric19Frame) -> Self {
        Self {
            law,
            frame,
            material: Fabric19State::default(),
            shell_stress: [0.; 5],
            work_density: 0.,
        }
    }

    /// Returns committed material-axis stresses and signed reference offsets.
    pub fn material_state(&self) -> Fabric19State {
        self.material
    }

    /// Returns committed physical stresses in shell coordinates.
    pub fn shell_stress(&self) -> [f64; 5] {
        self.shell_stress
    }

    /// Returns cumulative material work per integration-point volume.
    pub fn work_density(&self) -> f64 {
        self.work_density
    }

    /// Updates material history, rotates shell stress and integrates material work.
    ///
    /// # Errors
    /// Rejects invalid/nonfinite strains, times or shear correction and any
    /// overflow. An error leaves all committed histories unchanged.
    pub fn update(&mut self, step: Fabric19ShellStep) -> Result<Fabric19ShellResponse, String> {
        if !step
            .total_strain
            .iter()
            .chain(&step.strain_increment)
            .all(|v| v.is_finite())
        {
            return Err("nonfinite LAW19 shell strains".into());
        }
        let mut material = self.material;
        let response = self.law.update(
            &mut material,
            self.frame.strain_to_material(step.total_strain),
            step.time,
            step.reference_start,
            step.shear_factor,
        )?;
        let stress = self.frame.stress_to_shell(response.stress);
        let mut work = 0.;
        for (old, increment) in self.shell_stress.iter().zip(step.strain_increment) {
            // MULAW's DEGMB accumulates old and new shell stresses separately.
            work += old * increment;
        }
        for (new, increment) in stress.iter().zip(step.strain_increment) {
            work += new * increment;
        }
        let work_increment_density = 0.5 * work;
        let work_density = self.work_density + work_increment_density;
        if !stress.iter().all(|v| v.is_finite()) || !work_density.is_finite() {
            return Err("overflowing LAW19 shell response or work".into());
        }
        self.material = material;
        self.shell_stress = stress;
        self.work_density = work_density;
        Ok(Fabric19ShellResponse {
            stress,
            work_increment_density,
            compression_factor: response.compression_factor,
            sound_speed: response.sound_speed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_mesh_and_anisotropic_preloads_match_compiled_starter() {
        use super::super::fabric_reference::{FabricQuadReference, FabricTriReference};
        #[derive(serde::Deserialize)]
        struct Control {
            element: Option<i64>,
            folded: Vec<[f64; 3]>,
            reference: Vec<[f64; 3]>,
            iterations: usize,
            increment: [f64; 3],
            vector: [f64; 3],
            phi: f64,
            young: [f64; 2],
            poisson12: f64,
            shear: f64,
            compression_ratio: f64,
            zero_stress: f64,
            thickness: f64,
            area: f64,
            direction: [f64; 2],
            shell_stress: [f64; 3],
            reference_stress: [f64; 3],
            energy: f64,
            accumulated_strain: [f64; 3],
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            original_shell_energy: f64,
            controls: Vec<Control>,
        }
        let data: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/fabric_preload_source.json"
        ))
        .unwrap();
        assert_eq!(data.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(data.controls.len(), 618);
        let mut original_energy = 0.;
        let mut original_count = 0;
        for (id, c) in data.controls.iter().enumerate() {
            let (axes, increment, area) = match c.folded.len() {
                4 => {
                    let r = FabricQuadReference::from_corners(
                        c.folded.clone().try_into().unwrap(),
                        c.reference.clone().try_into().unwrap(),
                        c.iterations,
                    )
                    .unwrap();
                    (r.frame, r.increment, r.area)
                }
                3 => {
                    let r = FabricTriReference::from_corners(
                        c.folded.clone().try_into().unwrap(),
                        c.reference.clone().try_into().unwrap(),
                        c.iterations,
                    )
                    .unwrap();
                    (r.frame, r.increment, r.area)
                }
                _ => panic!("unexpected preload geometry"),
            };
            let frame = Fabric19Frame::from_global_vector(axes, c.vector, c.phi).unwrap();
            let law = ExplicitFabric19::new(
                c.young,
                c.poisson12,
                [c.shear; 3],
                8e-7,
                c.compression_ratio,
                c.zero_stress,
            )
            .unwrap();
            let actual_increment = if c.element.is_some() {
                increment
            } else {
                c.increment
            };
            let preload =
                Fabric19Preload::from_increment(law, frame, actual_increment, c.iterations)
                    .unwrap();
            let energy = preload.work_density * c.thickness * area;
            for (a, b) in frame
                .direction()
                .iter()
                .zip(c.direction)
                .chain(preload.strain.iter().zip(c.accumulated_strain))
                .chain(preload.shell_stress.iter().zip(c.shell_stress))
                .chain(preload.reference_stress.iter().zip(c.reference_stress))
                .chain([(&energy, c.energy), (&area, c.area)])
            {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1.),
                    "preload {id}: {a} != {b}"
                );
            }
            if c.element.is_some() {
                original_count += 1;
                original_energy += energy;
                for (a, b) in increment.iter().zip(c.increment) {
                    assert!((a - b).abs() <= 5e-13 * b.abs().max(1.));
                }
            }
        }
        assert_eq!(original_count, 612);
        assert!((original_energy - data.original_shell_energy).abs() < 1e-12);
        // Independent aggregate compared only with the engine's printed precision.
        assert!((original_energy - 4.470749).abs() < 5e-7);
    }

    #[test]
    fn preload_retains_work_before_runtime_zero_stress_reset() {
        let law = ExplicitFabric19::new([100.; 2], 0., [40.; 3], 1., 1., 1.).unwrap();
        let frame = Fabric19Frame::new([1., 0.]).unwrap();
        let preload = Fabric19Preload::from_increment(law, frame, [0.001, 0., 0.], 0).unwrap();
        assert!(preload.work_density > 0.);
        assert!((preload.shell_stress[0] - 10.).abs() < 1e-12);
        assert_eq!(preload.shell_stress, preload.reference_stress);
        let mut runtime = Fabric19ShellPoint::new(law, frame);
        let stress = runtime
            .update(Fabric19ShellStep {
                total_strain: [preload.strain[0], 0., 0., 0., 0.],
                strain_increment: [0.; 5],
                time: 0.,
                reference_start: 0.,
                shear_factor: 1.,
            })
            .unwrap()
            .stress;
        assert_eq!(stress, [0.; 5]);
        assert_eq!(runtime.work_density(), 0.);
        assert!(Fabric19Preload::from_increment(law, frame, [f64::NAN; 3], 0).is_err());
        let axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        assert!(Fabric19Frame::from_global_vector(axes, [0., 0., 1.], 0.).is_err());
        assert!(Fabric19Frame::from_global_vector([[0.; 3]; 3], [1., 0., 0.], 0.).is_err());
        assert!(Fabric19Frame::from_global_vector(axes, [1., 0., 0.], f64::NAN).is_err());
    }

    #[test]
    fn rotations_reference_offsets_and_independent_work_match_compiled_source() {
        #[derive(serde::Deserialize)]
        struct Step {
            time: f64,
            strain: [f64; 5],
            increment: [f64; 5],
            material_stress: [f64; 5],
            reference_stress: [f64; 3],
            shell_stress: [f64; 5],
            compression_factor: f64,
            sound_speed: f64,
            work_increment_density: f64,
            work_density: f64,
        }
        #[derive(serde::Deserialize)]
        struct Scenario {
            young: [f64; 2],
            poisson12: f64,
            shear: [f64; 3],
            density: f64,
            compression_ratio: f64,
            zero_stress: f64,
            reference_start: f64,
            shear_factor: f64,
            direction: [f64; 2],
            steps: Vec<Step>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            steps: usize,
            scenarios: Vec<Scenario>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/fabric19_shell_source.json"
        ))
        .unwrap();
        assert_eq!(fixture.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(fixture.scenarios.len(), 144);
        assert_eq!(fixture.steps, 1008);
        let mut updates = 0;
        for (scenario_id, scenario) in fixture.scenarios.iter().enumerate() {
            let law = ExplicitFabric19::new(
                scenario.young,
                scenario.poisson12,
                scenario.shear,
                scenario.density,
                scenario.compression_ratio,
                scenario.zero_stress,
            )
            .unwrap();
            let mut point =
                Fabric19ShellPoint::new(law, Fabric19Frame::new(scenario.direction).unwrap());
            for (step_id, step) in scenario.steps.iter().enumerate() {
                let response = point
                    .update(Fabric19ShellStep {
                        total_strain: step.strain,
                        strain_increment: step.increment,
                        time: step.time,
                        reference_start: scenario.reference_start,
                        shear_factor: scenario.shear_factor,
                    })
                    .unwrap();
                let state = point.material_state();
                for (component, (actual, expected)) in state
                    .stress
                    .iter()
                    .chain(&state.reference_stress)
                    .chain(&response.stress)
                    .chain([
                        &response.compression_factor,
                        &response.sound_speed,
                        &response.work_increment_density,
                        &point.work_density(),
                    ])
                    .zip(
                        step.material_stress
                            .iter()
                            .chain(&step.reference_stress)
                            .chain(&step.shell_stress)
                            .chain([
                                &step.compression_factor,
                                &step.sound_speed,
                                &step.work_increment_density,
                                &step.work_density,
                            ]),
                    )
                    .enumerate()
                {
                    assert!(
                        (actual - expected).abs() <= 5e-14 * expected.abs().max(1.),
                        "scenario {scenario_id} step {step_id} component {component}: {actual} != {expected}"
                    );
                }
                updates += 1;
            }
        }
        assert_eq!(updates, fixture.steps);
    }

    #[test]
    fn work_uses_the_supplied_increment_instead_of_differencing_total_strain() {
        let law = ExplicitFabric19::new([100.; 2], 0., [50.; 3], 1., 1., 0.).unwrap();
        let mut point = Fabric19ShellPoint::new(law, Fabric19Frame::new([1., 0.]).unwrap());
        let mut step = Fabric19ShellStep {
            total_strain: [0.01, 0., 0., 0., 0.],
            strain_increment: [0.; 5],
            time: 0.,
            reference_start: 0.,
            shear_factor: 1.,
        };
        assert_eq!(point.update(step).unwrap().work_increment_density, 0.);
        step.time = 1.;
        step.strain_increment[0] = 0.002;
        assert_eq!(point.update(step).unwrap().work_increment_density, 0.002);
        assert_eq!(point.work_density(), 0.002);
    }

    #[test]
    fn invalid_inputs_or_work_overflow_preserve_all_histories() {
        let law = ExplicitFabric19::new([100.; 2], 0., [50.; 3], 1., 1., 1.).unwrap();
        let mut point = Fabric19ShellPoint::new(law, Fabric19Frame::new([0.6, 0.8]).unwrap());
        let mut step = Fabric19ShellStep {
            total_strain: [0.02, 0., 0.01, 0., 0.],
            strain_increment: [0.; 5],
            time: 0.,
            reference_start: 0.,
            shear_factor: 1.,
        };
        point.update(step).unwrap();
        let old = point;
        step.time = 1.;
        step.total_strain[0] = 10.;
        step.strain_increment = [f64::MAX; 5];
        assert!(point.update(step).is_err());
        assert_eq!(point.material_state(), old.material_state());
        assert_eq!(point.shell_stress, old.shell_stress);
        assert_eq!(point.work_density(), old.work_density());
        assert!(Fabric19Frame::new([0.; 2]).is_err());
        assert!(Fabric19Frame::new([f64::NAN; 2]).is_err());
    }
}
