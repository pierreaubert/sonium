//! Original LAW49 and paired LAW4 material updates with their polynomial EOS.
//!
//! The models are fixture-specific, admitted through the original deck hash.
//! The caller supplies corotated strain increments and current mass density;
//! objective rotation, ALE transport, and element energy integration are separate.

// Rust guideline compliant 2026-02-21
use super::native::Model;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub enum Law {
    SteinbergGuinan,
    JohnsonCook,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Material {
    pub law: Law,
    pub reference_density: f64,
    pub shear: f64,
    pub initial_yield: f64,
    pub hardening: f64,
    pub exponent: f64,
    pub heat_capacity: f64,
    pub eos_slope: f64,
    pub minimum_pressure: f64,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct State {
    /// Spatial Voigt order rr, zz, hoop, rz, z-hoop, hoop-r; engineering shear.
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub temperature: f64,
}
impl Default for State {
    fn default() -> Self {
        Self {
            stress: [0.; 6],
            plastic_strain: 0.,
            temperature: 300.,
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Update {
    pub state: State,
    pub plastic_increment: f64,
    pub yield_stress: f64,
    pub pressure: f64,
    pub sound_speed: f64,
}

fn numbers(row: &str) -> Result<Vec<f64>, String> {
    row.split_whitespace()
        .map(|s| {
            s.parse::<f64>()
                .map_err(|_| "invalid material field".into())
        })
        .collect()
}

impl Material {
    /// Computes MMAIN's trapezoidal bulk-viscosity temperature increment.
    ///
    /// The original polynomial EOS supplies no Cv, so Cv=rhoCp/rho0.
    /// `volume_change` is ALERO2's material change, including relative face flux.
    ///
    /// # Errors
    /// Rejects invalid mass, heat capacity, pressure, or volume change.
    pub fn shock_temperature_increment(
        &self,
        previous_pressure: f64,
        current_pressure: f64,
        volume_change: f64,
        mass: f64,
    ) -> Result<f64, String> {
        let capacity = mass * self.heat_capacity / self.reference_density;
        if !capacity.is_finite()
            || capacity <= 0.
            || !mass.is_finite()
            || mass <= 0.
            || !volume_change.is_finite()
            || !previous_pressure.is_finite()
            || previous_pressure < 0.
            || !current_pressure.is_finite()
            || current_pressure < 0.
        {
            return Err("invalid shock heating state".into());
        }
        let increment = -0.5 * (previous_pressure + current_pressure) * volume_change / capacity;
        if !increment.is_finite() {
            return Err("nonfinite shock temperature increment".into());
        }
        Ok(increment)
    }

    /// Loads fixture material constants and applies the original starter defaults.
    ///
    /// # Errors
    /// Rejects other part identifiers and unsupported nonzero constitutive terms.
    pub fn original(model: &Model, part: usize) -> Result<Self, String> {
        let (law, name) = match part {
            4 => (Law::SteinbergGuinan, "/MAT/LAW49/4"),
            5 => (Law::JohnsonCook, "/MAT/HYD_JCOOK/5"),
            _ => return Err("unsupported LAW49 fixture part".into()),
        };
        let rows = model.cards.get(name).ok_or("missing material card")?;
        let density = numbers(&rows[1])?[0];
        let elastic = numbers(&rows[2])?;
        let hard = numbers(&rows[3])?;
        let heat_capacity = match law {
            Law::SteinbergGuinan => {
                if numbers(&rows[5])?.iter().any(|v| *v != 0.) {
                    return Err("pressure/thermal-dependent LAW49 is not this fixture".into());
                }
                numbers(&rows[4])?[2]
            }
            Law::JohnsonCook => {
                if numbers(&rows[5])?[0] != 0. {
                    return Err("rate-dependent LAW4 is not this fixture".into());
                }
                numbers(&rows[6])?[0]
            }
        };
        let eos = model
            .cards
            .get(&format!("/EOS/POLYNOMIAL/{part}"))
            .ok_or("missing polynomial EOS")?;
        let first = numbers(&eos[1])?;
        let second = numbers(&eos[2])?;
        if first.len() != 4
            || second.len() != 5
            || first[0] != 0.
            || first[2] != 0.
            || first[3] != 0.
            || second[..4].iter().any(|v| *v != 0.)
        {
            return Err("nonlinear or energy-dependent EOS is not this fixture".into());
        }
        // HM_READ_MAT04 changes exactly zero/one CN to 1.0001. LAW49 keeps n=1.
        let exponent = match law {
            Law::JohnsonCook if hard[2] == 0. || hard[2] == 1. => 1.0001,
            _ => hard[2],
        };
        Ok(Self {
            law,
            reference_density: density,
            shear: elastic[0] / (2. * (1. + elastic[1])),
            initial_yield: hard[0],
            hardening: hard[1],
            exponent,
            heat_capacity,
            eos_slope: first[1],
            minimum_pressure: if part == 4 { -1e30 } else { -1e20 },
        })
    }

    /// Advances the fixture's deviatoric law, then applies current EOS pressure.
    ///
    /// Preserves M49LAW's old-yield stress projection and hardening denominator;
    /// paired LAW4 uses internal JPLASOL=1 (printed IPLAS=2 minus one).
    ///
    /// # Errors
    /// Rejects nonfinite state/increments, invalid density, or temperatures at melt.
    pub fn update(&self, old: State, strain: [f64; 6], density: f64) -> Result<Update, String> {
        if !density.is_finite()
            || density <= 0.
            || old.stress.iter().chain(&strain).any(|v| !v.is_finite())
            || !old.plastic_strain.is_finite()
            || old.plastic_strain < 0.
            || !old.temperature.is_finite()
            || old.temperature >= 1e30
        {
            return Err("invalid original material state".into());
        }
        let mean_stress = old.stress[..3].iter().sum::<f64>() / 3.;
        let mean_strain = strain[..3].iter().sum::<f64>() / 3.;
        let mut deviator = std::array::from_fn(|d| {
            if d < 3 {
                old.stress[d] - mean_stress + 2. * self.shear * (strain[d] - mean_strain)
            } else {
                old.stress[d] + self.shear * strain[d]
            }
        });
        let trial = (1.5 * deviator[..3].iter().map(|s| s * s).sum::<f64>()
            + 3. * deviator[3..].iter().map(|s| s * s).sum::<f64>())
        .sqrt();
        let (yield_before, slope) = match self.law {
            Law::SteinbergGuinan => (
                self.initial_yield * (1. + self.hardening * old.plastic_strain).powf(self.exponent),
                self.initial_yield
                    * self.hardening
                    * self.exponent
                    * (1. + self.hardening * old.plastic_strain).powf(self.exponent - 1.),
            ),
            Law::JohnsonCook => {
                let thermal = 1. - ((old.temperature - 300.) / (1e30 - 300.)).max(0.);
                (
                    (self.initial_yield + self.hardening * old.plastic_strain.powf(self.exponent))
                        * thermal,
                    self.hardening
                        * self.exponent
                        * old.plastic_strain.powf(self.exponent - 1.)
                        * thermal,
                )
            }
        };
        let scale = if trial > yield_before {
            yield_before / trial
        } else {
            1.
        };
        let denominator = 3. * self.shear + slope;
        let plastic_increment = (1. - scale) * trial / denominator;
        let yield_stress = yield_before + slope * plastic_increment;
        // M49LAW projects at old yield. M4LAW internal JPLASOL=1 recomputes
        // its projection with the corrected yield (HM_READ_PROP14 stores IPLAS-1).
        let scale = if matches!(self.law, Law::JohnsonCook) {
            (yield_stress / trial.max(1e-15)).min(1.)
        } else {
            scale
        };
        let pressure =
            (self.eos_slope * (density / self.reference_density - 1.)).max(self.minimum_pressure);
        for (d, s) in deviator.iter_mut().enumerate() {
            *s = *s * scale - if d < 3 { pressure } else { 0. };
        }
        let state = State {
            stress: deviator,
            plastic_strain: old.plastic_strain + plastic_increment,
            temperature: old.temperature + yield_stress * plastic_increment / self.heat_capacity,
        };
        let sound_speed = ((self.eos_slope + 4. * self.shear / 3.) / self.reference_density).sqrt();
        if state.stress.iter().any(|v| !v.is_finite())
            || !state.temperature.is_finite()
            || !state.plastic_strain.is_finite()
        {
            return Err("nonfinite material update".into());
        }
        Ok(Update {
            state,
            plastic_increment,
            yield_stress,
            pressure,
            sound_speed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn materials() -> [Material; 2] {
        let m = Model::original().unwrap();
        [
            Material::original(&m, 4).unwrap(),
            Material::original(&m, 5).unwrap(),
        ]
    }

    #[test]
    fn processed_parameters_match_independent_starter_report() {
        let [a, b] = materials();
        assert_eq!(a.exponent, 1.);
        assert_eq!(b.exponent, 1.0001);
        assert!((a.shear - 0.4296296296296).abs() < 1e-13);
        assert_eq!(a.reference_density, 8.93000031);
        assert_eq!(b.reference_density, 8.93);
    }

    #[test]
    fn shock_heating_uses_average_pressure_and_current_mass() {
        for m in materials() {
            // Two reference-volume units give m*Cv=2*rhoCp.
            let mass = 2. * m.reference_density;
            let delta = m
                .shock_temperature_increment(0.002, 0.006, -0.01, mass)
                .unwrap();
            assert!((delta - 0.00004 / (2. * m.heat_capacity)).abs() < 1e-13);
            assert_eq!(
                m.shock_temperature_increment(0., 0., -0.01, mass).unwrap(),
                0.
            );
            assert_eq!(
                m.shock_temperature_increment(0.002, 0.006, 0.01, mass)
                    .unwrap(),
                -delta
            );
            assert!(m.shock_temperature_increment(0., 0., 0., 0.).is_err());
        }
    }
    #[test]
    fn hydrostatic_compression_uses_polynomial_eos_without_plasticity() {
        for m in materials() {
            let u = m
                .update(
                    State::default(),
                    [-0.001, -0.001, -0.001, 0., 0., 0.],
                    m.reference_density * 1.01,
                )
                .unwrap();
            assert!((u.pressure - 0.013).abs() < 1e-14);
            assert_eq!(u.plastic_increment, 0.);
            for s in &u.state.stress[..3] {
                assert!((s + 0.013).abs() < 1e-14);
            }
        }
    }
    #[test]
    fn law49_uses_old_yield_projection_and_hardening_denominator() {
        let m = materials()[0];
        let shear = 0.02;
        let u = m
            .update(
                State::default(),
                [0., 0., 0., shear, 0., 0.],
                m.reference_density,
            )
            .unwrap();
        let trial = 3_f64.sqrt() * m.shear * shear;
        let dp = (trial - 0.004) / (3. * m.shear + 0.001);
        assert!((u.plastic_increment - dp).abs() < 1e-14);
        assert!((u.state.stress[3] - 0.004 / 3_f64.sqrt()).abs() < 1e-14);
        assert!((u.yield_stress - (0.004 + 0.001 * dp)).abs() < 1e-14);
        assert!((u.state.temperature - (300. + u.yield_stress * dp / 3.409e-5)).abs() < 1e-12);
    }
    #[test]
    fn hardened_law4_uses_full_return_after_property_flag_conversion() {
        let m = materials()[1];
        let old = State {
            plastic_strain: 0.1,
            ..State::default()
        };
        let u = m
            .update(old, [0., 0., 0., 0.02, 0., 0.], m.reference_density)
            .unwrap();
        let trial = 3_f64.sqrt() * m.shear * 0.02;
        let y = 0.004 + 0.001 * 0.1_f64.powf(1.0001);
        let h = 0.001 * 1.0001 * 0.1_f64.powf(0.0001);
        let dp = (trial - y) / (3. * m.shear + h);
        assert!((u.plastic_increment - dp).abs() < 1e-14);
        assert!((u.state.stress[3] * 3_f64.sqrt() - (y + h * dp)).abs() < 1e-14);
        assert!(u.state.stress[3] * 3_f64.sqrt() > y);
    }

    #[test]
    fn paired_law4_keeps_its_distinct_plastic_increment() {
        let [a, b] = materials();
        let e = [0., 0., 0., 0.02, 0., 0.];
        let ua = a.update(State::default(), e, a.reference_density).unwrap();
        let ub = b.update(State::default(), e, b.reference_density).unwrap();
        assert!(ub.plastic_increment > ua.plastic_increment);
        assert_eq!(ub.yield_stress, 0.004);
        let unloaded = b.update(ub.state, [0.; 6], b.reference_density).unwrap();
        assert_eq!(unloaded.plastic_increment, 0.);
        assert!(b.update(State::default(), e, -1.).is_err());
    }
}
