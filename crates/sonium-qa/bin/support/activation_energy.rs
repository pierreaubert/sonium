//! Lagrangian LAW4 energy integration and polynomial pressure-work coupling.
//!
//! Kinematics, corotation and bulk-viscosity evaluation belong to the element
//! driver. This component receives their outputs; it is not a transient gate.

// Rust guideline compliant 2026-02-21
use super::{eos::Eos, material};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Increment {
    pub active: bool,
    pub dt: f64,
    pub reference_volume: f64,
    pub volume: f64,
    pub volume_change: f64,
    pub energy: f64,
    pub old_viscosity: f64,
    pub new_viscosity: f64,
    pub pressure_shift: f64,
    /// Pre-rotation old total stress, excluding artificial bulk viscosity.
    pub old_stress: [f64; 6],
    pub new_deviator: [f64; 6],
    /// Normal rates followed by engineering shear rates.
    pub strain_rate: [f64; 6],
}

#[derive(Debug, serde::Serialize)]
pub struct Split {
    pub partial_energy: f64,
    pub reference_energy_density: f64,
    pub deviatoric_work: f64,
    pub viscosity: f64,
    pub external_work: f64,
}

impl Increment {
    /// Computes MEINT's first energy increment before EOS pressure correction.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, invalid volumes, timestep or viscosity.
    pub fn split(&self) -> Result<Split, String> {
        let scalars = [
            self.dt,
            self.reference_volume,
            self.volume,
            self.volume_change,
            self.energy,
            self.old_viscosity,
            self.new_viscosity,
            self.pressure_shift,
        ];
        if scalars
            .iter()
            .chain(&self.old_stress)
            .chain(&self.new_deviator)
            .chain(&self.strain_rate)
            .any(|v| !v.is_finite())
            || self.dt <= 0.
            || self.reference_volume <= 0.
            || self.volume <= 0.
            || self.volume - self.volume_change <= 0.
            || self.old_viscosity < 0.
            || self.new_viscosity < 0.
        {
            return Err("invalid ACTIV energy increment".into());
        }
        let old_mean = self.old_stress[..3].iter().sum::<f64>() / 3.;
        let mut old_deviator = self.old_stress;
        for s in &mut old_deviator[..3] {
            *s -= old_mean;
        }
        let average_volume = self.volume - 0.5 * self.volume_change;
        let deviatoric_work = 0.5
            * self.dt
            * average_volume
            * (0..6)
                .map(|i| self.strain_rate[i] * (old_deviator[i] + self.new_deviator[i]))
                .sum::<f64>();
        let partial_energy = self.energy
            + f64::from(self.active)
                * (deviatoric_work
                    + 0.5
                        * self.volume_change
                        * (old_mean
                            - self.pressure_shift
                            - self.old_viscosity
                            - self.new_viscosity));
        // MEINT uses a 1e-15 volume floor for EOS reference energy density.
        let reference_energy_density =
            partial_energy * (self.volume / self.reference_volume) / self.volume.max(1e-15);
        let external_work = -self.volume_change * self.pressure_shift;
        if [
            partial_energy,
            reference_energy_density,
            deviatoric_work,
            external_work,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("nonfinite ACTIV energy split".into());
        }
        Ok(Split {
            partial_energy,
            reference_energy_density,
            deviatoric_work,
            viscosity: self.new_viscosity,
            external_work,
        })
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Coupled {
    pub material: material::Update,
    pub split: Split,
    pub pressure: f64,
    pub energy: f64,
    /// Total stress excludes viscosity, which the force driver adds separately.
    pub stress: [f64; 6],
    pub shock_heat: f64,
}

/// Couples M4LAW, MEINT and EOSPOLYNO with the original shock heating step.
///
/// `old.deviator` carries QROTA2's rotated stress for M4LAW. The increment keeps
/// the pre-rotation total stress for MEINT. Its `new_deviator` field is replaced
/// by M4LAW's result. Viscosity must be supplied by the
/// element driver, using the original MQVISCB predictor at this step.
///
/// # Errors
/// Rejects invalid material, EOS or energy inputs.
pub fn update(
    material: &material::Material,
    eos: &Eos,
    old: &material::State,
    increment: &Increment,
) -> Result<Coupled, String> {
    increment.split()?;
    let mut result = material.update(
        old,
        increment.strain_rate.map(|rate| rate * increment.dt),
        increment.dt,
        increment.active,
    )?;
    let mut work = increment.clone();
    work.new_deviator = result.state.deviator;
    if work.pressure_shift != eos.pressure_shift {
        return Err("inconsistent ACTIV pressure shift".into());
    }
    let split = work.split()?;
    let corrected = eos.correct(
        work.reference_volume,
        work.volume,
        work.volume_change,
        split.partial_energy,
        work.active,
    )?;
    let mut stress = result.state.deviator.map(|s| s * f64::from(work.active));
    for s in &mut stress[..3] {
        *s -= corrected.pressure;
    }
    result.state.temperature = eos.temperature(
        result.state.temperature,
        work.reference_volume,
        work.volume,
        work.volume_change,
        corrected.pressure,
        work.active,
    )?;
    // MMAIN deposits bulk-viscosity entropy only in enabled elements.
    let shock_heat = -0.5
        * (work.old_viscosity + work.new_viscosity)
        * work.volume_change
        * f64::from(work.active);
    if material.volumetric_heat_capacity > 0. {
        result.state.temperature = (result.state.temperature
            + shock_heat / (work.reference_volume * material.volumetric_heat_capacity))
            .max(0.);
    }
    if !result.state.temperature.is_finite() || stress.iter().any(|s| !s.is_finite()) {
        return Err("nonfinite ACTIV coupled state".into());
    }
    Ok(Coupled {
        material: result,
        split,
        pressure: corrected.pressure,
        energy: corrected.energy,
        stress,
        shock_heat,
    })
}

#[cfg(test)]
mod tests {
    use super::super::model::Model;
    use super::*;
    #[test]
    fn energy_split_matches_original_meint() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/energy_reference.json"
        ))
        .unwrap();
        for record in reference["records"].as_array().unwrap() {
            let input: Increment = serde_json::from_value(record.clone()).unwrap();
            let actual = serde_json::to_value(input.split().unwrap()).unwrap();
            for (key, value) in record["expected"].as_object().unwrap() {
                let expected = value.as_f64().unwrap();
                assert!(
                    (actual[key].as_f64().unwrap() - expected).abs()
                        < 1e-14 + 1e-12 * expected.abs(),
                    "{key}: {record}"
                );
            }
        }
    }
    fn compression() -> Increment {
        Increment {
            active: true,
            dt: 0.01,
            reference_volume: 2.,
            volume: 1.98,
            volume_change: -0.02,
            energy: 0.,
            old_viscosity: 0.001,
            new_viscosity: 0.002,
            pressure_shift: 0.,
            old_stress: [0.; 6],
            new_deviator: [0.; 6],
            strain_rate: [-1. / 3., -1. / 3., -1. / 3., 0., 0., 0.],
        }
    }
    #[test]
    fn hydrostatic_compression_closes_pressure_work_and_shock_heat() {
        let model = Model::original().unwrap();
        for part in 1..=3 {
            let material = material::Material::original(&model, part).unwrap();
            let eos = Eos::original(&model, part).unwrap();
            let input = compression();
            let value = update(&material, &eos, &material::State::default(), &input).unwrap();
            assert!(value.pressure > 0.);
            assert_eq!(value.material.plastic_increment, 0.);
            assert!(
                (value.energy - value.shock_heat + 0.5 * input.volume_change * value.pressure)
                    .abs()
                    < 1e-14
            );
            assert!(
                (value.material.state.temperature
                    - eos
                        .temperature(
                            300.,
                            input.reference_volume,
                            input.volume,
                            input.volume_change,
                            value.pressure,
                            true
                        )
                        .unwrap()
                    - value.shock_heat
                        / (input.reference_volume * material.volumetric_heat_capacity))
                    .abs()
                    < 1e-12
            );
            let check = eos
                .predict(input.reference_volume, input.volume, value.energy, true)
                .unwrap();
            assert!((check.pressure - value.pressure).abs() < 1e-14);
        }
    }
    #[test]
    fn inactive_energy_and_temperature_are_held_and_total_stress_is_zero() {
        let model = Model::original().unwrap();
        let material = material::Material::original(&model, 1).unwrap();
        let eos = Eos::original(&model, 1).unwrap();
        let mut input = compression();
        input.active = false;
        input.energy = 0.01;
        input.old_stress = [0.001, -0.001, 0., 0., 0., 0.];
        let value = update(&material, &eos, &material::State::default(), &input).unwrap();
        assert_eq!(value.energy, input.energy);
        assert_eq!(value.material.state.temperature, 300.);
        assert_eq!(value.stress, [0.; 6]);
        input.volume_change = input.volume;
        assert!(input.split().is_err());
        input = compression();
        input.strain_rate[0] = f64::NAN;
        assert!(input.split().is_err());
    }
}
