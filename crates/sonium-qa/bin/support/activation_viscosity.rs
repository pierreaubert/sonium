//! Original ACTIV bulk viscosity, wave speed and local stability estimate.

// Rust guideline compliant 2026-02-21
use super::{energy, eos::Eos, material, model::Model};

#[derive(Debug, serde::Serialize)]
pub struct Viscosity {
    pub quadratic: f64,
    pub linear: f64,
}
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Input {
    pub active: bool,
    pub density: f64,
    pub sound_speed: f64,
    pub area: f64,
    pub characteristic_length: f64,
    pub normal_rates: [f64; 3],
    pub velocity_squared: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct Prediction {
    pub bulk_pressure: f64,
    pub equivalent_speed: f64,
    /// Unscaled local timestep; the driver must apply original control factors.
    pub stable_dt: f64,
    /// Original two-dimensional nodal stiffness contribution before assembly.
    pub stiffness: f64,
}
impl Viscosity {
    /// Reads the original solid-property viscosity defaults.
    ///
    /// # Errors
    /// Rejects unsupported physical viscosity or non-original property fields.
    pub fn original(model: &Model, part: usize) -> Result<Self, String> {
        let rows = model
            .cards
            .get(&format!("/PROP/SOLID/{part}"))
            .ok_or("missing ACTIV solid property")?;
        let values = rows
            .get(2)
            .ok_or("missing viscosity row")?
            .split_whitespace()
            .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        if values != [0.; 5] {
            return Err("unsupported ACTIV solid viscosity fields".into());
        }
        // HM_READ_PROP14 supplies these defaults for zero QA/QB cards.
        Ok(Self {
            quadratic: 1.1,
            linear: 0.05,
        })
    }
    /// Evaluates MQVISCB's compressible two-dimensional Lagrangian branch.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, nonpositive geometry/density, or negative speeds.
    pub fn predict(&self, input: &Input) -> Result<Prediction, String> {
        let scalars = [
            input.density,
            input.sound_speed,
            input.area,
            input.characteristic_length,
            input.velocity_squared,
            self.quadratic,
            self.linear,
        ];
        if scalars
            .iter()
            .chain(&input.normal_rates)
            .any(|v| !v.is_finite())
            || input.density <= 0.
            || input.area <= 0.
            || input.characteristic_length <= 0.
            || input.sound_speed < 0.
            || input.velocity_squared < 0.
            || self.quadratic < 0.
            || self.linear < 0.
        {
            return Err("invalid ACTIV bulk-viscosity input".into());
        }
        let active = f64::from(input.active);
        let length = input.area.sqrt() * active;
        let compression = (-input.normal_rates.iter().sum::<f64>()).max(0.) * active;
        let damping_speed =
            self.linear * input.sound_speed + length * self.quadratic.powi(2) * compression;
        let bulk_pressure = input.density * compression * length * damping_speed;
        let transport_speed = input.sound_speed + input.velocity_squared.sqrt();
        // MQVISCB floors the effective speed at EM20 even for disabled cells.
        let equivalent_speed =
            (damping_speed + (damping_speed.powi(2) + transport_speed.powi(2)).sqrt()).max(1e-20);
        let stable_dt = input.characteristic_length / equivalent_speed;
        let stiffness = active * 0.5 * input.density * input.area / stable_dt.powi(2);
        if [bulk_pressure, equivalent_speed, stable_dt, stiffness]
            .iter()
            .any(|v| !v.is_finite())
            || stable_dt <= 0.
        {
            return Err("nonfinite ACTIV bulk-viscosity prediction".into());
        }
        Ok(Prediction {
            bulk_pressure,
            equivalent_speed,
            stable_dt,
            stiffness,
        })
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Coupled {
    pub sound_speed: f64,
    pub viscosity: Prediction,
    pub state: energy::Coupled,
}

fn longitudinal_speed(material: &material::Material, eos_derivative: f64) -> f64 {
    // Original constant_mod defines ONEP333 as 1.333, not the fraction 4/3.
    ((eos_derivative + 1.333 * material.shear).abs() / material.density).sqrt()
}

/// Predicts EOS stiffness and viscosity before the coupled LAW4 energy update.
///
/// `geometry` carries area, characteristic length and transport-speed squared.
/// Their evaluation, strain kinematics and stress corotation belong to the
/// element driver. Other input fields are derived from the material state.
///
/// # Errors
/// Propagates invalid material, geometry, EOS and energy states.
pub fn update(
    material: &material::Material,
    eos: &Eos,
    viscosity: &Viscosity,
    old: &material::State,
    increment: &energy::Increment,
    geometry: [f64; 3],
) -> Result<Coupled, String> {
    increment.split()?;
    let eos_prediction = eos.predict(
        increment.reference_volume,
        increment.volume,
        increment.energy,
        increment.active,
    )?;
    let sound_speed = longitudinal_speed(material, eos_prediction.dp_dmu);
    let predicted = viscosity.predict(&Input {
        active: increment.active,
        density: material.density * increment.reference_volume / increment.volume,
        sound_speed,
        area: geometry[0],
        characteristic_length: geometry[1],
        velocity_squared: geometry[2],
        normal_rates: [
            increment.strain_rate[0],
            increment.strain_rate[1],
            increment.strain_rate[2],
        ],
    })?;
    let mut work = increment.clone();
    work.new_viscosity = predicted.bulk_pressure;
    let state = energy::update(material, eos, old, &work)?;
    Ok(Coupled {
        sound_speed,
        viscosity: predicted,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn material_sound_speed_matches_original_m4law_constant() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/material_reference.json"
        ))
        .unwrap();
        let model = Model::original().unwrap();
        for record in reference["records"].as_array().unwrap() {
            let material =
                material::Material::original(&model, record["part"].as_u64().unwrap() as usize)
                    .unwrap();
            let expected = record["expected"]["sound_speed"].as_f64().unwrap();
            assert!((longitudinal_speed(&material, 0.) - expected).abs() < 1e-14);
        }
    }
    #[test]
    fn pressure_and_local_stability_match_unmodified_mqviscb() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/viscosity_reference.json"
        ))
        .unwrap();
        let model = Model::original().unwrap();
        for part in 1..=3 {
            let viscosity = Viscosity::original(&model, part).unwrap();
            for record in reference["records"].as_array().unwrap() {
                let input: Input = serde_json::from_value(record.clone()).unwrap();
                let actual = serde_json::to_value(viscosity.predict(&input).unwrap()).unwrap();
                for (key, value) in record["expected"].as_object().unwrap() {
                    let expected = value.as_f64().unwrap();
                    assert!(
                        (actual[key].as_f64().unwrap() - expected).abs()
                            < 1e-14 + 2e-12 * expected.abs(),
                        "{key}: {record}"
                    );
                }
            }
        }
    }
    #[test]
    fn coupled_compression_uses_predictor_viscosity_and_deposits_its_work() {
        let model = Model::original().unwrap();
        let material = material::Material::original(&model, 1).unwrap();
        let eos = Eos::original(&model, 1).unwrap();
        let viscosity = Viscosity::original(&model, 1).unwrap();
        let mut input = energy::Increment {
            active: true,
            dt: 0.01,
            reference_volume: 1.,
            volume: 0.99,
            volume_change: -0.01,
            energy: 0.,
            old_viscosity: 0.,
            new_viscosity: 0.,
            pressure_shift: 0.,
            old_stress: [0.; 6],
            new_deviator: [0.; 6],
            strain_rate: [-1. / 3., -1. / 3., -1. / 3., 0., 0., 0.],
        };
        let state = update(
            &material,
            &eos,
            &viscosity,
            &material::State::default(),
            &input,
            [0.01, 0.08, 0.],
        )
        .unwrap();
        assert!(state.viscosity.bulk_pressure > 0.);
        assert_eq!(state.state.split.viscosity, state.viscosity.bulk_pressure);
        assert!(
            (state.state.shock_heat + 0.5 * input.volume_change * state.viscosity.bulk_pressure)
                .abs()
                < 1e-14
        );
        input.active = false;
        let off = update(
            &material,
            &eos,
            &viscosity,
            &material::State::default(),
            &input,
            [0.01, 0.08, 0.],
        )
        .unwrap();
        assert_eq!(off.viscosity.bulk_pressure, 0.);
        assert_eq!(off.viscosity.stiffness, 0.);
        assert_eq!(off.state.energy, 0.);
        assert!(
            update(
                &material,
                &eos,
                &viscosity,
                &material::State::default(),
                &input,
                [0., 0.08, 0.]
            )
            .is_err()
        );
    }
}
