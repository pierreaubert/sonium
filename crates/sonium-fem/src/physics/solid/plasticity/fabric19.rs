//! Explicit orthotropic LAW19 with principal compression and reference-state offsets.

// Rust guideline compliant 2026-02-21

/// Material-axis stress and reference offset at one fabric integration point.
///
/// Stress order is `[xx, yy, xy, yz, zx]`; the offset has only the three
/// membrane components, matching SIGEPS19C. Strain measures and material-axis
/// rotation belong to the shell caller and must be consistent between updates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Fabric19State {
    /// Committed physical stress after reference-offset subtraction.
    pub stress: [f64; 5],
    /// Initial membrane stress, progressively released during unloading.
    pub reference_stress: [f64; 3],
}

/// Explicit LAW19 response before shell force and work assembly.
#[derive(Debug, Clone, Copy)]
pub struct Fabric19Response {
    /// Physical stress in `[xx, yy, xy, yz, zx]` order.
    pub stress: [f64; 5],
    /// Principal compression reduction factor used by QEPH stabilization.
    pub compression_factor: f64,
    /// Original tensile elastic wave speed used by the timestep calculation.
    pub sound_speed: f64,
}

/// Source-equivalent total-strain orthotropic fabric law (`/MAT/FABRI`, LAW19).
///
/// This explicit update includes reciprocal Poisson coupling, principal-stress
/// compression reduction, transverse shear and the reference-state ZEROSTRESS
/// lifecycle. It neither applies gas leakage nor invents fabric failure limits.
#[derive(Debug, Clone, Copy)]
pub struct ExplicitFabric19 {
    stiffness: [f64; 3],
    shear: [f64; 3],
    compression: f64,
    zero_stress: f64,
    sound_speed: f64,
}

impl ExplicitFabric19 {
    /// Builds the law using the original starter's orthotropic parameter mapping.
    ///
    /// `shear` is `[G12,G23,G31]`. As in the starter, a zero compression ratio
    /// selects one, and ratios below `1e-3` are raised to that floor.
    ///
    /// # Errors
    /// Rejects nonfinite parameters, nonpositive moduli/density, an unstable
    /// Poisson pair, negative ZEROSTRESS, or overflowing derived coefficients.
    pub fn new(
        young: [f64; 2],
        poisson12: f64,
        shear: [f64; 3],
        density: f64,
        compression_ratio: f64,
        zero_stress: f64,
    ) -> Result<Self, String> {
        if !young.iter().chain(&shear).all(|v| v.is_finite() && *v > 0.)
            || !density.is_finite()
            || density <= 0.
            || !poisson12.is_finite()
            || !compression_ratio.is_finite()
            || !zero_stress.is_finite()
            || zero_stress < 0.
        {
            return Err("invalid explicit LAW19 parameters".into());
        }
        let reciprocal = poisson12 * young[1] / young[0];
        let determinant = 1. - poisson12 * reciprocal;
        if !determinant.is_finite() || determinant <= 0. {
            return Err("unstable LAW19 Poisson coupling".into());
        }
        let a11 = young[0] / determinant;
        let stiffness = [a11, young[1] / determinant, a11 * reciprocal];
        let sound_speed = (young[0].max(young[1]) / determinant / density).sqrt();
        if !stiffness.iter().all(|v| v.is_finite()) || !sound_speed.is_finite() {
            return Err("overflowing explicit LAW19 coefficients".into());
        }
        let compression = if compression_ratio == 0. {
            1.
        } else {
            compression_ratio.max(1e-3)
        };
        Ok(Self {
            stiffness,
            shear,
            compression,
            zero_stress,
            sound_speed,
        })
    }

    /// Evaluates CM19INI's unshifted membrane stress and saved reference offset.
    ///
    /// The starter retains trial stress for preload work even with ZEROSTRESS.
    /// Its runtime offset subtraction belongs to `update`, after initialization.
    pub(crate) fn preload_stress(&self, strain: [f64; 3]) -> Result<([f64; 3], [f64; 3]), String> {
        // Reuse the same reduced constitutive trial, bypassing only the runtime
        // offset lifecycle. This implements CM19INI, without changing deck data.
        let trial = Self {
            zero_stress: 0.,
            ..*self
        };
        let response = trial.update(
            &mut Fabric19State::default(),
            [strain[0], strain[1], strain[2], 0., 0.],
            0.,
            0.,
            0.,
        )?;
        let stress = [response.stress[0], response.stress[1], response.stress[2]];
        let reference = if self.zero_stress != 0. {
            stress
        } else {
            [0.; 3]
        };
        Ok((stress, reference))
    }

    /// Updates stress from current material-axis total engineering strains.
    ///
    /// `reference_start` is zero without a sensor, or the sensor's TSTART.
    /// At/before that time the reduced membrane trial becomes the reference
    /// offset and physical membrane stress is zero. Subsequent unloading
    /// releases each signed offset using the original ZEROSTRESS rule.
    /// `shear_factor` multiplies transverse shear only.
    ///
    /// # Errors
    /// Rejects nonfinite state/strain/time, invalid shear factors, or overflow.
    /// Rejection leaves the state unchanged.
    pub fn update(
        &self,
        state: &mut Fabric19State,
        total_strain: [f64; 5],
        time: f64,
        reference_start: f64,
        shear_factor: f64,
    ) -> Result<Fabric19Response, String> {
        if !total_strain
            .iter()
            .chain(&state.stress)
            .chain(&state.reference_stress)
            .all(|v| v.is_finite())
            || !time.is_finite()
            || !reference_start.is_finite()
            || !shear_factor.is_finite()
            || shear_factor < 0.
        {
            return Err("invalid explicit LAW19 integration-point state".into());
        }
        let [a11, a22, a12] = self.stiffness;
        let mut stress = [
            a11 * total_strain[0] + a12 * total_strain[1],
            a12 * total_strain[0] + a22 * total_strain[1],
            self.shear[0] * total_strain[2],
            self.shear[1] * total_strain[3] * shear_factor,
            self.shear[2] * total_strain[4] * shear_factor,
        ];
        let mean = 0.5 * (stress[0] + stress[1]);
        let difference = 0.5 * (stress[0] - stress[1]);
        let radius = (stress[2] * stress[2] + difference * difference).sqrt();
        let mut reduction = 1.;
        if mean - radius < 0. {
            let positive = mean + radius;
            if positive > 0. {
                reduction = 0.5 * ((1. - self.compression) * mean / radius + 1. + self.compression);
                stress[0] = reduction * (stress[0] - positive) + positive;
                stress[1] = reduction * (stress[1] - positive) + positive;
                stress[2] *= reduction;
            } else {
                reduction = self.compression;
                for value in &mut stress[..3] {
                    *value *= reduction;
                }
            }
        }
        let mut reference = state.reference_stress;
        if self.zero_stress != 0. {
            if time <= reference_start {
                reference.copy_from_slice(&stress[..3]);
                stress[..3].fill(0.);
            } else {
                for i in 0..3 {
                    let change = stress[i] - state.stress[i] - reference[i];
                    if reference[i] > 0. && change < 0. {
                        reference[i] = (reference[i] + self.zero_stress * change).max(0.);
                    } else if reference[i] < 0. && change > 0. {
                        reference[i] = (reference[i] + self.zero_stress * change).min(0.);
                    }
                    stress[i] -= reference[i];
                }
            }
        }
        if !stress.iter().chain(&reference).all(|v| v.is_finite()) || !reduction.is_finite() {
            return Err("overflowing explicit LAW19 response".into());
        }
        state.stress = stress;
        state.reference_stress = reference;
        Ok(Fabric19Response {
            stress,
            compression_factor: reduction,
            sound_speed: self.sound_speed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_source_loading_histories_include_reference_offset_feedback() {
        #[derive(serde::Deserialize)]
        struct Step {
            time: f64,
            strain: [f64; 5],
            stress: [f64; 5],
            reference_stress: [f64; 3],
            compression_factor: f64,
            sound_speed: f64,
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
            steps: Vec<Step>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            steps: usize,
            scenarios: Vec<Scenario>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/fabric19_source.json"
        ))
        .unwrap();
        assert_eq!(fixture.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(fixture.scenarios.len(), 576);
        assert_eq!(fixture.steps, 4032);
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
            let mut state = Fabric19State::default();
            for (step_id, step) in scenario.steps.iter().enumerate() {
                let response = law
                    .update(
                        &mut state,
                        step.strain,
                        step.time,
                        scenario.reference_start,
                        scenario.shear_factor,
                    )
                    .unwrap();
                for (component, (actual, expected)) in response
                    .stress
                    .iter()
                    .chain(&state.reference_stress)
                    .chain([&response.compression_factor, &response.sound_speed])
                    .zip(
                        step.stress
                            .iter()
                            .chain(&step.reference_stress)
                            .chain([&step.compression_factor, &step.sound_speed]),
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
    fn poisson_coupling_and_principal_wrinkling_are_not_diagonal_axis_rules() {
        let law = ExplicitFabric19::new([0.38; 2], 0.35, [0.14; 3], 8e-7, 0.01, 0.).unwrap();
        let tension = law
            .update(
                &mut Fabric19State::default(),
                [0.01, 0., 0., 0., 0.],
                1.,
                0.,
                1.,
            )
            .unwrap();
        let a = 0.38 / (1. - 0.35 * 0.35);
        assert!((tension.stress[0] - a * 0.01).abs() < 1e-15);
        assert!((tension.stress[1] - a * 0.35 * 0.01).abs() < 1e-15);
        let shear = law
            .update(
                &mut Fabric19State::default(),
                [0., 0., 0.1, 0., 0.],
                1.,
                0.,
                1.,
            )
            .unwrap();
        let positive = shear.stress[0] + shear.stress[2];
        let negative = shear.stress[0] - shear.stress[2];
        assert!((positive - 0.014).abs() < 1e-15);
        assert!((negative + 0.00014).abs() < 1e-15);
    }

    #[test]
    fn initial_reference_stress_releases_on_unloading_before_normal_elastic_response() {
        let law = ExplicitFabric19::new([100.; 2], 0., [40.; 3], 1., 1., 1.).unwrap();
        let mut state = Fabric19State::default();
        for (time, strain, expected_stress, expected_offset) in [
            (0., 0.02, 0., 2.),
            (1., 0.03, 1., 2.),
            (2., 0.025, 1., 1.5),
            (3., 0.01, 1., 0.),
            (4., 0., 0., 0.),
        ] {
            let response = law
                .update(&mut state, [strain, 0., 0., 0., 0.], time, 0., 1.)
                .unwrap();
            assert!((response.stress[0] - expected_stress).abs() < 1e-13);
            assert!((state.reference_stress[0] - expected_offset).abs() < 1e-13);
        }
    }

    #[test]
    fn invalid_update_is_atomic_and_zero_compression_ratio_is_the_starter_default() {
        let law = ExplicitFabric19::new([1.; 2], 0., [0.4; 3], 1., 0., 0.).unwrap();
        let mut state = Fabric19State::default();
        assert_eq!(
            law.update(&mut state, [-0.1, 0., 0., 0., 0.], 1., 0., 1.)
                .unwrap()
                .stress[0],
            -0.1
        );
        let old = state;
        assert!(law.update(&mut state, [f64::NAN; 5], 2., 0., 1.).is_err());
        assert_eq!(state, old);
        assert!(ExplicitFabric19::new([1.; 2], 1., [0.4; 3], 1., 1., 0.).is_err());
    }
}
