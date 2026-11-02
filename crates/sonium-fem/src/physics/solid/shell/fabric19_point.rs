//! LAW19 shell material points with orthotropic rotation and independent work increments.

// Rust guideline compliant 2026-02-21
use super::super::plasticity::fabric19::{ExplicitFabric19, Fabric19State};

/// Processed orthotropic direction in the corotational shell plane.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19Frame {
    direction: [f64; 2],
}

impl Fabric19Frame {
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
