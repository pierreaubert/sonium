//! Tabulated compaction and pressure-dependent, isochoric radial plasticity.
//!
//! Pressure is positive in compression; Cauchy stress is positive in tension.
//! Updates use an already-corotated engineering strain increment in the order
//! `[xx, yy, zz, xy, yz, zx]`. The caller owns objective rotation, volume,
//! nodal equilibrium, and stress-work integration. This model does not use
//! associated Drucker–Prager dilatancy: the pressure/compaction law and the
//! deviatoric radial projection are independent.

// Rust guideline compliant 2026-02-21

use super::funct::Funct1D;

/// Resolved parameters for a tabulated soil compaction model.
#[derive(Clone, Debug)]
pub struct CompactionSoil {
    /// Positive shear modulus.
    pub shear: f64,
    /// Loading pressure versus density ratio minus one; endpoints extrapolate.
    pub pressure_curve: Funct1D,
    /// Positive multiplier applied to the entire pressure curve.
    pub pressure_scale: f64,
    /// Unloading bulk modulus at zero compaction and at the compaction limit.
    pub unloading_bulk: [f64; 2],
    /// Positive maximum stored compaction, expressed as density ratio minus one.
    pub compaction_limit: f64,
    /// Lower bound for compressive pressure (negative values allow tension).
    pub minimum_pressure: f64,
    /// Coefficients of the yield envelope `J2 = a0 + a1*p + a2*p*p`.
    pub yield_coefficients: [f64; 3],
    /// Nonnegative upper bound for the yield envelope, in stress squared.
    pub maximum_j2: f64,
    /// Pressure shift used only in evaluating the yield envelope.
    pub yield_pressure_shift: f64,
    /// No deviatoric strength at or below this shifted pressure.
    pub strength_cutoff: f64,
}

/// History at one corotated integration point.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompactionSoilState {
    /// Deviatoric Cauchy stress in tensor-shear order.
    pub deviatoric: [f64; 6],
    /// Compressive pressure, including the lower pressure bound.
    pub pressure: f64,
    /// Largest previous density ratio minus one, capped by the material limit.
    pub maximum_compaction: f64,
    /// Accumulated equivalent plastic strain, using `sqrt(2/3 ep:ep)`.
    pub equivalent_plastic_strain: f64,
}

impl CompactionSoilState {
    /// Return tensile-positive total Cauchy stress.
    pub fn stress(&self) -> [f64; 6] {
        let mut stress = self.deviatoric;
        for value in &mut stress[..3] {
            *value -= self.pressure;
        }
        stress
    }
}

impl CompactionSoil {
    /// Advance compaction history and project the trial deviatoric stress.
    ///
    /// `density_ratio` is current density divided by reference density.
    /// `strain_increment` is the corotated logarithmic strain increment with
    /// engineering shear. Initial state assumes an uncompacted material at
    /// zero pressure. Pressure loading and unloading use the same scaled
    /// curve, so nonunit scaling preserves continuity at reversal.
    ///
    /// # Errors
    /// Returns an error for invalid parameters, state, density, or strain,
    /// including nonfinite arithmetic. The input state is never mutated.
    pub fn update(
        &self,
        previous: &CompactionSoilState,
        density_ratio: f64,
        strain_increment: [f64; 6],
    ) -> Result<CompactionSoilState, String> {
        let constants = [
            self.shear,
            self.pressure_scale,
            self.unloading_bulk[0],
            self.unloading_bulk[1],
            self.compaction_limit,
            self.minimum_pressure,
            self.maximum_j2,
            self.yield_pressure_shift,
            self.strength_cutoff,
        ];
        if !constants
            .iter()
            .chain(&self.yield_coefficients)
            .all(|x| x.is_finite())
            || self.shear <= 0.0
            || self.pressure_scale <= 0.0
            || self.unloading_bulk.iter().any(|x| *x <= 0.0)
            || self.compaction_limit <= 0.0
            || self.maximum_j2 < 0.0
            || !density_ratio.is_finite()
            || density_ratio <= 0.0
            || !strain_increment
                .iter()
                .chain(&previous.deviatoric)
                .all(|x| x.is_finite())
            || !previous.pressure.is_finite()
            || !previous.maximum_compaction.is_finite()
            || !(0.0..=self.compaction_limit).contains(&previous.maximum_compaction)
            || !previous.equivalent_plastic_strain.is_finite()
            || previous.equivalent_plastic_strain < 0.0
        {
            return Err("invalid compaction-soil parameters or state".into());
        }
        let mu = density_ratio - 1.0;
        let peak = previous.maximum_compaction;
        let fraction = peak / self.compaction_limit;
        let bulk =
            self.unloading_bulk[0] + fraction * (self.unloading_bulk[1] - self.unloading_bulk[0]);
        let loading = self.pressure_scale * self.pressure_curve.eval_extrapolated(mu);
        let unloading =
            self.pressure_scale * self.pressure_curve.eval_extrapolated(peak) + bulk * (mu - peak);
        let pressure = if mu < peak {
            loading.min(unloading)
        } else {
            loading
        }
        .max(self.minimum_pressure);
        let mean = strain_increment[..3].iter().sum::<f64>() / 3.0;
        let trial: [f64; 6] = std::array::from_fn(|i| {
            previous.deviatoric[i]
                + if i < 3 {
                    2.0 * self.shear * (strain_increment[i] - mean)
                } else {
                    self.shear * strain_increment[i]
                }
        });
        let j2 = 0.5 * trial[..3].iter().map(|x| x * x).sum::<f64>()
            + trial[3..].iter().map(|x| x * x).sum::<f64>();
        let p = pressure + self.yield_pressure_shift;
        let [a0, a1, a2] = self.yield_coefficients;
        let envelope = a0 + p * (a1 + p * a2);
        if !loading.is_finite()
            || !unloading.is_finite()
            || !j2.is_finite()
            || !envelope.is_finite()
        {
            return Err("nonfinite compaction-soil update".into());
        }
        let limit = if p <= self.strength_cutoff {
            0.0
        } else {
            envelope.clamp(0.0, self.maximum_j2)
        };
        let ratio = if j2 > limit { (limit / j2).sqrt() } else { 1.0 };
        let plastic_increment = (1.0 - ratio) * j2.sqrt() / (3.0_f64.sqrt() * self.shear);
        let result = CompactionSoilState {
            deviatoric: trial.map(|x| ratio * x),
            pressure,
            maximum_compaction: peak.max(mu.min(self.compaction_limit)),
            equivalent_plastic_strain: previous.equivalent_plastic_strain + plastic_increment,
        };
        if !result.equivalent_plastic_strain.is_finite()
            || !result.stress().iter().all(|x| x.is_finite())
        {
            return Err("nonfinite compaction-soil state".into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material() -> CompactionSoil {
        CompactionSoil {
            shear: 15.5e9,
            pressure_curve: Funct1D::new(
                vec![0.0, 0.0099999998, 0.1, 2.0],
                vec![0.0, 1e8, 2e8, 1e10],
            )
            .unwrap(),
            pressure_scale: 1.0,
            unloading_bulk: [1e10; 2],
            compaction_limit: 1e20,
            minimum_pressure: -1e20,
            yield_coefficients: [0.0, 0.0, 3.0],
            maximum_j2: 1e20,
            yield_pressure_shift: 0.0,
            strength_cutoff: 0.0,
        }
    }

    #[test]
    fn original_compression_has_uniaxial_stress_and_positive_plastic_flow() {
        let law = material();
        let mut state = CompactionSoilState::default();
        let dt = 1e-5;
        for step in 0..50_000 {
            let old_length = 1.0 - step as f64 * dt;
            let length = old_length - dt;
            state = law
                .update(
                    &state,
                    1.0 / length,
                    [(length / old_length).ln(), 0.0, 0.0, 0.0, 0.0, 0.0],
                )
                .unwrap();
            let stress = state.stress();
            assert!((stress[0] + 3.0 * state.pressure).abs() < 1e-5);
            assert!(stress[1].abs() < 1e-5 && stress[2].abs() < 1e-5);
        }
        let p = law.pressure_curve.eval(1.0);
        assert!((state.pressure / p - 1.0).abs() < 1e-12);
        // Independent uniaxial deviatoric elastic/plastic strain decomposition.
        let expected = 2.0 / 3.0 * 2.0_f64.ln() - p / law.shear;
        assert!((state.equivalent_plastic_strain - expected).abs() < 1e-11);
    }

    #[test]
    fn unloading_reloading_retains_compaction_and_scaled_pressure_continuity() {
        let mut law = material();
        law.pressure_scale = 2.0;
        let loaded = law
            .update(&CompactionSoilState::default(), 1.1, [0.0; 6])
            .unwrap();
        let unloaded = law.update(&loaded, 1.09, [0.0; 6]).unwrap();
        assert!((unloaded.pressure - (4e8 - 1e8)).abs() < 1e-5);
        assert_eq!(unloaded.maximum_compaction, loaded.maximum_compaction);
        let reloaded = law.update(&unloaded, 1.1, [0.0; 6]).unwrap();
        assert!((reloaded.pressure - loaded.pressure).abs() < 1e-5);
    }

    #[test]
    fn hydrostatic_loading_and_shear_projection_use_tensor_norms() {
        let law = material();
        let hydro = law
            .update(
                &CompactionSoilState::default(),
                1.01,
                [-0.01, -0.01, -0.01, 0.0, 0.0, 0.0],
            )
            .unwrap();
        assert_eq!(hydro.deviatoric, [0.0; 6]);
        let sheared = law
            .update(&hydro, 1.01, [0.0, 0.0, 0.0, 0.1, 0.0, 0.0])
            .unwrap();
        let yield_shear = 3.0_f64.sqrt() * hydro.pressure;
        assert!((sheared.deviatoric[3] / yield_shear - 1.0).abs() < 1e-12);
        let plastic_shear = 0.1 - yield_shear / law.shear;
        assert!((sheared.equivalent_plastic_strain - plastic_shear / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn tension_loses_shear_strength_and_respects_pressure_floor() {
        let mut law = material();
        law.minimum_pressure = -100.0;
        let state = law
            .update(
                &CompactionSoilState::default(),
                0.9,
                [0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            )
            .unwrap();
        assert_eq!(state.pressure, -100.0);
        assert_eq!(state.deviatoric, [0.0; 6]);
        assert!(state.equivalent_plastic_strain > 0.0);
    }

    #[test]
    fn invalid_input_is_rejected_without_modifying_history() {
        let law = material();
        let state = CompactionSoilState::default();
        for density in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(law.update(&state, density, [0.0; 6]).is_err());
        }
        assert!(law.update(&state, 1.0, [f64::NAN; 6]).is_err());
        assert_eq!(state.pressure, 0.0);
    }
}
