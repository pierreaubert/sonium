//! Original M4LAW deviatoric update for the ACTIV impact materials.
//!
//! Corotation, polynomial-EOS pressure/energy and shock heating belong to the
//! coupled element driver. This component implements internal IPLA=1, matching
//! the original starter's printed solid plasticity flag 2.

// Rust guideline compliant 2026-02-21
use super::model::Model;
#[derive(Debug, Clone, serde::Serialize)]
pub struct Material {
    pub density: f64,
    pub shear: f64,
    pub yield_initial: f64,
    pub hardening: f64,
    pub exponent: f64,
    pub rate_coefficient: f64,
    pub reference_rate: f64,
    pub thermal_exponent: f64,
    pub melt_temperature: f64,
    pub maximum_temperature: f64,
    pub room_temperature: f64,
    pub volumetric_heat_capacity: f64,
    pub maximum_plastic_strain: f64,
    pub maximum_yield: f64,
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct State {
    /// Voigt order rr, zz, hoop, rz, z-hoop, hoop-r; shear increments are engineering.
    pub deviator: [f64; 6],
    pub plastic_strain: f64,
    pub temperature: f64,
}
impl Default for State {
    fn default() -> Self {
        Self {
            deviator: [0.; 6],
            plastic_strain: 0.,
            temperature: 300.,
        }
    }
}
#[derive(Debug, serde::Serialize)]
pub struct Update {
    pub state: State,
    pub plastic_increment: f64,
    pub yield_stress: f64,
    pub strain_rate: f64,
    pub plastic_work_density: f64,
}
impl Material {
    /// Reads the original LAW4 constants and starter defaults.
    ///
    /// # Errors
    /// Rejects unknown parts or malformed material rows.
    pub fn original(model: &Model, part: usize) -> Result<Self, String> {
        if !(1..=3).contains(&part) {
            return Err("unknown ACTIV material".into());
        }
        let rows = model
            .cards
            .get(&format!("/MAT/HYD_JCOOK/{part}"))
            .ok_or("missing LAW4 card")?;
        let values = |row: usize| -> Result<Vec<f64>, String> {
            rows.get(row)
                .ok_or("missing LAW4 row")?
                .split_whitespace()
                .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
                .collect()
        };
        let rho = values(1)?;
        let elastic = values(2)?;
        let hard = values(3)?;
        let rate = values(5)?;
        let heat = values(6)?;
        if rho.len() != 2
            || elastic.len() != 2
            || hard.len() != 5
            || rate.len() != 5
            || heat.len() != 2
        {
            return Err("invalid original LAW4 row length".into());
        }
        let default_cap = |v: f64| if v == 0. { 1e20 } else { v };
        Ok(Self {
            density: rho[0],
            shear: elastic[0] / (2. * (1. + elastic[1])),
            yield_initial: hard[0],
            hardening: hard[1],
            exponent: if hard[2] == 0. || hard[2] == 1. {
                1.0001
            } else {
                hard[2]
            },
            maximum_plastic_strain: default_cap(hard[3]),
            maximum_yield: default_cap(hard[4]),
            rate_coefficient: rate[0],
            reference_rate: if rate[0] == 0. { 1. } else { rate[1] },
            thermal_exponent: if rate[2] == 0. { 1. } else { rate[2] },
            melt_temperature: default_cap(rate[3]),
            maximum_temperature: default_cap(rate[4]),
            volumetric_heat_capacity: heat[0],
            room_temperature: if heat[1] <= 0. { 300. } else { heat[1] },
        })
    }
    /// Advances the original deviatoric stress, plastic strain and plastic heating.
    ///
    /// # Errors
    /// Rejects nonfinite state/strain, negative plastic strain or invalid dt.
    pub fn update(
        &self,
        old: &State,
        strain: [f64; 6],
        dt: f64,
        active: bool,
    ) -> Result<Update, String> {
        if !dt.is_finite()
            || dt <= 0.
            || !old.plastic_strain.is_finite()
            || old.plastic_strain < 0.
            || !old.temperature.is_finite()
            || old.deviator.iter().chain(&strain).any(|v| !v.is_finite())
        {
            return Err("invalid ACTIV LAW4 update".into());
        }
        let off = f64::from(active);
        let mean = old.deviator[..3].iter().sum::<f64>() / 3.;
        let dilatation = strain[..3].iter().sum::<f64>() / 3.;
        let trial: [f64; 6] = std::array::from_fn(|d| {
            if d < 3 {
                old.deviator[d] - mean + 2. * self.shear * off * (strain[d] - dilatation)
            } else {
                old.deviator[d] + self.shear * off * strain[d]
            }
        });
        let mut equivalent = (1.5 * trial[..3].iter().map(|s| s * s).sum::<f64>()
            + 3. * trial[3..].iter().map(|s| s * s).sum::<f64>())
        .sqrt();
        // M4LAW uses maximum tensor strain-rate component, not equivalent rate.
        let strain_rate = off
            * strain
                .iter()
                .enumerate()
                .map(|(d, v)| v.abs() * if d < 3 { 1. } else { 0.5 })
                .fold(0_f64, f64::max)
            / dt;
        let (mut yield_stress, slope, scale) = if old.temperature >= self.melt_temperature {
            equivalent = 0.;
            (0., 0., 0.)
        } else {
            let thermal = if old.temperature > self.room_temperature {
                let exponent = if old.temperature > self.maximum_temperature {
                    1.
                } else {
                    self.thermal_exponent
                };
                1. - ((old.temperature - self.room_temperature)
                    / (self.melt_temperature - self.room_temperature))
                    .powf(exponent)
            } else {
                1.
            };
            let rate = if strain_rate <= self.reference_rate {
                1.
            } else {
                1. + self.rate_coefficient * (strain_rate / self.reference_rate).ln()
            };
            let hard = if old.plastic_strain <= 0. {
                self.yield_initial
            } else if old.plastic_strain > self.maximum_plastic_strain {
                0.
            } else {
                self.yield_initial + self.hardening * old.plastic_strain.powf(self.exponent)
            };
            let yield_stress = hard.min(self.maximum_yield) * rate * thermal;
            let slope = if self.exponent >= 1. || old.plastic_strain > 0. {
                self.hardening
                    * self.exponent
                    * old.plastic_strain.powf(self.exponent - 1.)
                    * rate
                    * thermal
            } else {
                0.
            };
            let scale = if equivalent <= yield_stress {
                1.
            } else if equivalent != 0. {
                yield_stress / equivalent
            } else {
                0.
            };
            (yield_stress, slope, scale)
        };
        let plastic_increment = (1. - scale) * equivalent / (3. * self.shear + slope);
        yield_stress += plastic_increment * slope;
        let scale = (yield_stress / equivalent.max(1e-15)).min(1.);
        let plastic_work_density = yield_stress * plastic_increment;
        let state = State {
            deviator: trial.map(|s| s * scale),
            plastic_strain: (old.plastic_strain + plastic_increment) * off,
            temperature: old.temperature + plastic_work_density / self.volumetric_heat_capacity,
        };
        if state.deviator.iter().any(|s| !s.is_finite())
            || !state.plastic_strain.is_finite()
            || !state.temperature.is_finite()
        {
            return Err("nonfinite ACTIV LAW4 state".into());
        }
        Ok(Update {
            state,
            plastic_increment,
            yield_stress,
            strain_rate,
            plastic_work_density,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_update_matches_unmodified_original_m4law() {
        let source = include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/material_reference.json"
        );
        let reference: serde_json::Value = serde_json::from_str(source).unwrap();
        let model = Model::original().unwrap();
        for record in reference["records"].as_array().unwrap() {
            let array = |key: &serde_json::Value| std::array::from_fn(|i| key[i].as_f64().unwrap());
            let old = State {
                deviator: array(&record["old"]["deviator"]),
                plastic_strain: record["old"]["plastic_strain"].as_f64().unwrap(),
                temperature: record["old"]["temperature"].as_f64().unwrap(),
            };
            let m = Material::original(&model, record["part"].as_u64().unwrap() as usize).unwrap();
            let update = m
                .update(
                    &old,
                    array(&record["strain"]),
                    record["dt"].as_f64().unwrap(),
                    record["active"].as_bool().unwrap(),
                )
                .unwrap();
            let expected = &record["expected"];
            let mut actual = update.state.deviator.to_vec();
            actual.extend([
                update.state.plastic_strain,
                update.state.temperature,
                update.plastic_increment,
                update.yield_stress,
                update.strain_rate,
            ]);
            let mut target: Vec<f64> = expected["deviator"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            for name in [
                "plastic_strain",
                "temperature",
                "plastic_increment",
                "yield_stress",
                "strain_rate",
            ] {
                target.push(expected[name].as_f64().unwrap());
            }
            for (a, b) in actual.into_iter().zip(target) {
                assert!(
                    (a - b).abs() <= 1e-13 + 2e-12 * b.abs(),
                    "native={a} original={b}"
                );
            }
        }
    }
    #[test]
    fn original_material_defaults_and_tensor_shear_rate() {
        let model = Model::original().unwrap();
        let aluminum = Material::original(&model, 1).unwrap();
        let steel = Material::original(&model, 2).unwrap();
        assert_eq!(aluminum.room_temperature, 300.);
        assert_eq!(aluminum.melt_temperature, 1075.);
        assert_eq!(aluminum.maximum_temperature, 1e20);
        assert_eq!(steel.maximum_temperature, 2000.);
        let shear = aluminum
            .update(&State::default(), [0., 0., 0., 2e-6, 0., 0.], 1e-3, true)
            .unwrap();
        assert_eq!(shear.strain_rate, 0.001);
        assert_eq!(shear.plastic_increment, 0.);
        assert!((shear.state.deviator[3] - aluminum.shear * 2e-6).abs() < 1e-20);
    }
    #[test]
    fn plastic_heating_melt_and_disabled_history_follow_m4law() {
        let m = Material::original(&Model::original().unwrap(), 1).unwrap();
        let update = m
            .update(
                &State::default(),
                [0.02, -0.01, -0.01, 0., 0., 0.],
                0.1,
                true,
            )
            .unwrap();
        assert!(update.plastic_increment > 0.);
        assert!(
            (m.volumetric_heat_capacity * (update.state.temperature - 300.)
                - update.plastic_work_density)
                .abs()
                < 1e-18
        );
        let mut old = update.state;
        old.temperature = m.melt_temperature;
        let melted = m.update(&old, [0.; 6], 0.1, true).unwrap();
        assert_eq!(melted.state.deviator, [0.; 6]);
        assert_eq!(melted.plastic_increment, 0.);
        let disabled = m.update(&old, [0.; 6], 0.1, false).unwrap();
        assert_eq!(disabled.state.plastic_strain, 0.);
        assert_eq!(disabled.strain_rate, 0.);
        assert!(m.update(&old, [0.; 6], 0., true).is_err());
    }
}
