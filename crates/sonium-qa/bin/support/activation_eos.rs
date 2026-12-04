//! Original polynomial-EOS prediction and staggered pressure-work correction.

// Rust guideline compliant 2026-02-21
use super::model::Model;
use sonium_fem::physics::solid::plasticity::eos::PolynomialEos;
#[derive(Debug, serde::Serialize)]
pub struct Eos {
    pub coefficients: [f64; 6],
    pub reference_density: f64,
    pub initial_energy_density: f64,
    pub pressure_shift: f64,
    pub minimum_pressure: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct Prediction {
    pub pressure: f64,
    pub dp_dmu: f64,
    pub dp_de: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct Correction {
    pub pressure: f64,
    pub energy: f64,
    pub dp_de: f64,
}
impl Eos {
    /// EOSMAIN's solid polynomial-EOS temperature update, after pressure closure
    /// and plastic heating, before MMAIN adds shock entropy. Expansion beyond
    /// reference volume and pressure at the tensile cutoff suppress this term.
    ///
    /// # Errors
    /// Rejects nonfinite states or invalid volumes/temperature.
    pub fn temperature(
        &self,
        temperature: f64,
        reference_volume: f64,
        volume: f64,
        volume_change: f64,
        pressure: f64,
        active: bool,
    ) -> Result<f64, String> {
        let (mu, df, _) = self.variables(reference_volume, volume, 0.)?;
        if !temperature.is_finite()
            || temperature < 0.
            || !volume_change.is_finite()
            || !pressure.is_finite()
        {
            return Err("invalid ACTIV EOS temperature state".into());
        }
        let delta = if active && mu > 0. && pressure > self.minimum_pressure {
            let dp_de = self.coefficients[4] + self.coefficients[5] * mu;
            -(temperature * dp_de * df) * volume_change / volume
        } else {
            0.
        };
        let result = (temperature + delta).max(0.);
        if !result.is_finite() {
            return Err("nonfinite ACTIV EOS temperature".into());
        }
        Ok(result)
    }
    /// Reads the hash-admitted original polynomial and material cutoff cards.
    ///
    /// # Errors
    /// Rejects unknown parts or unsupported EOS fields.
    pub fn original(model: &Model, part: usize) -> Result<Self, String> {
        let rows = model
            .cards
            .get(&format!("/EOS/POLYNOMIAL/{part}"))
            .ok_or("missing polynomial EOS")?;
        let parse = |row: &str| -> Result<Vec<f64>, String> {
            row.split_whitespace()
                .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
                .collect()
        };
        let first = parse(&rows[1])?;
        let second = parse(&rows[2])?;
        let material = model
            .cards
            .get(&format!("/MAT/HYD_JCOOK/{part}"))
            .ok_or("missing EOS material")?;
        if first.len() != 4 || second.len() != 5 {
            return Err("invalid polynomial EOS fields".into());
        }
        let reference_density = if second[4] == 0. {
            parse(&material[1])?[0]
        } else {
            second[4]
        };
        let minimum_pressure = parse(&material[4])?[0];
        Ok(Self {
            coefficients: [first[0], first[1], first[2], first[3], second[0], second[1]],
            reference_density,
            initial_energy_density: second[2],
            pressure_shift: second[3],
            minimum_pressure: if minimum_pressure == 0. {
                -1e20
            } else {
                minimum_pressure
            },
        })
    }
    fn law(&self) -> PolynomialEos {
        let c = self.coefficients;
        PolynomialEos {
            c0: c[0],
            c1: c[1],
            c2: c[2],
            c3: c[3],
            c4: c[4],
            c5: c[5],
            rho0: self.reference_density,
            e0: self.initial_energy_density,
            psh: self.pressure_shift,
        }
    }
    fn variables(
        &self,
        reference_volume: f64,
        volume: f64,
        energy: f64,
    ) -> Result<(f64, f64, f64), String> {
        if !reference_volume.is_finite()
            || reference_volume <= 0.
            || !volume.is_finite()
            || volume <= 0.
            || !energy.is_finite()
        {
            return Err("invalid ACTIV EOS volume or energy".into());
        }
        let df = volume / reference_volume;
        let mu = 1. / df - 1.;
        let density_energy = df * energy / volume.max(1e-15);
        Ok((mu, df, density_energy))
    }
    /// EOSPOLYNO IFLAG=0: pressure and adiabatic compression derivative.
    /// Energy is total cell internal energy, not specific energy.
    ///
    /// # Errors
    /// Rejects invalid volume/energy or nonfinite prediction.
    pub fn predict(
        &self,
        reference_volume: f64,
        volume: f64,
        energy: f64,
        active: bool,
    ) -> Result<Prediction, String> {
        let (mu, df, e) = self.variables(reference_volume, volume, energy)?;
        let c = self.coefficients;
        let law = self.law();
        let raw = law.pressure(mu, e);
        let dp_de = c[4] + c[5] * mu;
        let dp_dmu = c[1]
            + 2. * c[2] * mu.max(0.)
            + 3. * c[3] * mu * mu
            + c[5] * e
            + dp_de * df * df * (raw + self.pressure_shift);
        let pressure = raw.max(self.minimum_pressure) * f64::from(active);
        if !pressure.is_finite() || !dp_dmu.is_finite() || !dp_de.is_finite() {
            return Err("nonfinite ACTIV EOS prediction".into());
        }
        Ok(Prediction {
            pressure,
            dp_dmu,
            dp_de,
        })
    }
    /// EOSPOLYNO IFLAG=1: solves pressure and its remaining half-work together.
    /// `partial_energy` must already include old pressure, deviatoric work and
    /// the original bulk-viscosity work contributions from MEINT.
    ///
    /// # Errors
    /// Rejects invalid volume/work inputs or singular/nonfinite closure.
    pub fn correct(
        &self,
        reference_volume: f64,
        volume: f64,
        volume_change: f64,
        partial_energy: f64,
        active: bool,
    ) -> Result<Correction, String> {
        let (mu, df, e) = self.variables(reference_volume, volume, partial_energy)?;
        if !volume_change.is_finite() {
            return Err("nonfinite ACTIV volume change".into());
        }
        let law = self.law();
        let a = law.pressure(mu, 0.);
        let b = self.coefficients[4] + self.coefficients[5] * mu;
        let dvv = 0.5 * volume_change * df / volume.max(1e-15);
        let denominator = 1. + b * dvv;
        if denominator == 0. || !denominator.is_finite() {
            return Err("singular ACTIV pressure-energy closure".into());
        }
        let raw = (a + b * (e - self.pressure_shift * dvv)) / denominator;
        let pressure = raw.max(self.minimum_pressure) * f64::from(active);
        let energy = partial_energy - 0.5 * volume_change * (pressure + self.pressure_shift);
        if !pressure.is_finite() || !energy.is_finite() {
            return Err("nonfinite ACTIV pressure-energy closure".into());
        }
        Ok(Correction {
            pressure,
            energy,
            dp_de: b,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solid_temperature_matches_original_eosmain_block() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/temperature_reference.json"
        )).unwrap();
        let model = Model::original().unwrap();
        for record in reference["records"].as_array().unwrap() {
            let number = |key: &str| record[key].as_f64().unwrap();
            let eos = Eos::original(&model, record["part"].as_u64().unwrap() as usize).unwrap();
            let actual = eos
                .temperature(
                    number("temperature"),
                    number("reference_volume"),
                    number("volume"),
                    number("volume_change"),
                    number("pressure"),
                    record["active"].as_bool().unwrap(),
                )
                .unwrap();
            assert!((actual - number("expected")).abs() < 1e-11);
        }
    }
    #[test]
    fn predictions_and_corrections_match_original_eospolyno() {
        let source = include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/eos_reference.json"
        );
        let reference: serde_json::Value = serde_json::from_str(source).unwrap();
        let model = Model::original().unwrap();
        for record in reference["records"].as_array().unwrap() {
            let number = |key: &str| record[key].as_f64().unwrap();
            let eos = Eos::original(&model, record["part"].as_u64().unwrap() as usize).unwrap();
            let active = record["active"].as_bool().unwrap();
            let actual = if record["flag"].as_u64().unwrap() == 0 {
                let value = eos
                    .predict(
                        number("reference_volume"),
                        number("volume"),
                        number("energy"),
                        active,
                    )
                    .unwrap();
                [value.pressure, number("energy"), value.dp_dmu, value.dp_de]
            } else {
                let value = eos
                    .correct(
                        number("reference_volume"),
                        number("volume"),
                        number("volume_change"),
                        number("energy"),
                        active,
                    )
                    .unwrap();
                [value.pressure, value.energy, 0., value.dp_de]
            };
            for (a, key) in actual
                .into_iter()
                .zip(["pressure", "energy", "dp_dmu", "dp_de"])
            {
                let b = record["expected"][key].as_f64().unwrap();
                assert!(
                    (a - b).abs() <= 1e-14 + 1e-12 * b.abs(),
                    "{key}: native={a} original={b}"
                );
            }
        }
    }
    #[test]
    fn original_pressure_work_closure_is_self_consistent() {
        let m = Model::original().unwrap();
        for part in 1..=3 {
            let eos = Eos::original(&m, part).unwrap();
            let result = eos.correct(2., 1.8, -0.2, 0.1, true).unwrap();
            let check = eos.predict(2., 1.8, result.energy, true).unwrap();
            assert!((check.pressure - result.pressure).abs() < 1e-14);
            assert!((result.energy - 0.1 - 0.1 * result.pressure).abs() < 1e-14);
            assert!(result.energy > 0.1);
        }
    }
    #[test]
    fn expansion_cutoff_and_inactive_pressure_preserve_original_contract() {
        let eos = Eos::original(&Model::original().unwrap(), 1).unwrap();
        assert_eq!(eos.predict(1., 2., 0., true).unwrap().pressure, -0.005);
        let off = eos.correct(1., 0.9, -0.1, 0.01, false).unwrap();
        assert_eq!(off.pressure, 0.);
        assert_eq!(off.energy, 0.01);
        assert!(eos.predict(1., 0., 0., true).is_err());
        assert!(eos.correct(1., 1., f64::NAN, 0., true).is_err());
    }
}
