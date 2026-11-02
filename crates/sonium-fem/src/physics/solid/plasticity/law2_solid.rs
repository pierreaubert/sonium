//! Rate-independent explicit LAW2 deviatoric update for solid elements.
//!
//! Uses the old-state power-law slope and one linear correction, as in M2LAW's
//! explicit isotropic branch. Pressure, objective stress rotation, viscosity,
//! thermal/rate effects, failure and energy bookkeeping belong to the caller.

// Rust guideline compliant 2026-02-21

/// Isotropic power-hardening parameters for the explicit solid update.
#[derive(Debug, Clone, Copy)]
pub struct ExplicitLaw2Solid {
    shear: f64,
    a: f64,
    b: f64,
    exponent: f64,
    cap: f64,
}

/// Updated deviatoric stress and plastic-strain increment.
#[derive(Debug, Clone, Copy)]
pub struct ExplicitLaw2Update {
    /// Deviatoric Cauchy stress in xx, yy, zz, xy, yz, zx order.
    pub deviator: [f64; 6],
    /// Nonnegative equivalent plastic-strain increment.
    pub plastic_increment: f64,
    /// Yield stress evaluated at the previous plastic strain.
    pub previous_yield: f64,
}

impl ExplicitLaw2Solid {
    /// Validates shear modulus, hardening coefficients, exponent and stress cap.
    ///
    /// Stress parameters use consistent model units. The cap may be infinity.
    /// Zero shear admits the source's fully faded material visit; the caller
    /// still applies activity to the final stress and accounts for energy.
    ///
    /// # Errors
    /// Rejects nonfinite parameters except the cap, negative shear, nonpositive exponent,
    /// negative hardening coefficients, and nonpositive or NaN caps.
    pub fn new(shear: f64, a: f64, b: f64, exponent: f64, cap: f64) -> Result<Self, &'static str> {
        if ![shear, a, b, exponent].into_iter().all(f64::is_finite)
            || shear < 0.
            || a < 0.
            || b < 0.
            || exponent <= 0.
            || cap.is_nan()
            || cap <= 0.
        {
            return Err("invalid explicit LAW2 solid parameters");
        }
        Ok(Self {
            shear,
            a,
            b,
            exponent,
            cap,
        })
    }

    /// Computes the explicit deviatoric update without mutating caller history.
    ///
    /// `old_stress` may include pressure, which is removed before prediction.
    /// Strain increments use engineering shear and the same Voigt order as
    /// stress. The caller supplies already rotated stress for finite motion.
    /// The power-law slope is zero at zero plastic strain unless the exponent
    /// is exactly one, matching the explicit source's virgin-state branch.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, negative plastic strain, or overflow in the
    /// predictor, hardening law or updated stress.
    pub fn update(
        &self,
        old_stress: [f64; 6],
        plastic_strain: f64,
        increment: [f64; 6],
    ) -> Result<ExplicitLaw2Update, &'static str> {
        if !old_stress.into_iter().chain(increment).all(f64::is_finite)
            || !plastic_strain.is_finite()
            || plastic_strain < 0.
        {
            return Err("invalid explicit LAW2 solid history");
        }
        let mean_stress = old_stress[..3].iter().sum::<f64>() / 3.;
        let mean_increment = increment[..3].iter().sum::<f64>() / 3.;
        let trial: [f64; 6] = std::array::from_fn(|i| {
            if i < 3 {
                old_stress[i] - mean_stress + 2. * self.shear * (increment[i] - mean_increment)
            } else {
                old_stress[i] + self.shear * increment[i]
            }
        });
        let q = (1.5 * trial[..3].iter().map(|s| s * s).sum::<f64>()
            + 3. * trial[3..].iter().map(|s| s * s).sum::<f64>())
        .sqrt();
        let yield_stress = self.a + self.b * plastic_strain.powf(self.exponent);
        let slope = if self.exponent == 1. {
            self.b
        } else if plastic_strain > 0. {
            self.b * self.exponent * plastic_strain.powf(self.exponent - 1.)
        } else {
            0.
        };
        self.finish_update(trial, q, yield_stress, slope)
    }

    /// Computes the explicit update from strain rates in original source order.
    ///
    /// Rates use engineering shear in xx, yy, zz, xy, yz, zx order.
    /// This follows M2LAW's isotropic predictor, including timestep scaling
    /// before contraction and the positive-power hardening denominator when
    /// the exponent is below one. Use this entry point when rates are already
    /// available; converting them to increments changes arithmetic rounding.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, nonpositive timesteps, negative plastic strain,
    /// and overflow in the predictor, hardening law or updated stress.
    pub fn update_rates(
        &self,
        old_stress: [f64; 6],
        plastic_strain: f64,
        rate: [f64; 6],
        dt: f64,
    ) -> Result<ExplicitLaw2Update, &'static str> {
        if !old_stress.into_iter().chain(rate).all(f64::is_finite)
            || !plastic_strain.is_finite()
            || plastic_strain < 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return Err("invalid explicit LAW2 solid rate history");
        }
        let third = 1. / 3.;
        let pressure = -third * (old_stress[0] + old_stress[1] + old_stress[2]);
        let mean_rate = -third * (rate[0] + rate[1] + rate[2]);
        let g1 = dt * self.shear;
        let g2 = 2. * g1;
        let trial: [f64; 6] = std::array::from_fn(|i| {
            if i < 3 {
                old_stress[i] + pressure + g2 * (rate[i] + mean_rate)
            } else {
                old_stress[i] + g1 * rate[i]
            }
        });
        let invariant = 0.5 * (trial[0] * trial[0] + trial[1] * trial[1] + trial[2] * trial[2])
            + trial[3] * trial[3]
            + trial[4] * trial[4]
            + trial[5] * trial[5];
        let q = (3. * invariant).sqrt();
        let yield_stress = self.a + self.b * plastic_strain.powf(self.exponent);
        let slope = if self.exponent == 1. {
            self.b
        } else if plastic_strain <= 0. {
            0.
        } else if self.exponent > 1. {
            self.b * self.exponent * plastic_strain.powf(self.exponent - 1.)
        } else {
            self.b * self.exponent / plastic_strain.powf(1. - self.exponent)
        };
        self.finish_update(trial, q, yield_stress, slope)
    }

    fn finish_update(
        &self,
        trial: [f64; 6],
        q: f64,
        mut yield_stress: f64,
        mut slope: f64,
    ) -> Result<ExplicitLaw2Update, &'static str> {
        if !q.is_finite() || !yield_stress.is_finite() || !slope.is_finite() {
            return Err("overflow in explicit LAW2 solid predictor");
        }
        if self.cap < yield_stress {
            yield_stress = self.cap;
            slope = 0.;
        }
        // M2LAW uses EM15 in both denominators, including near zero stress.
        let scale = (yield_stress / q.max(1e-15)).min(1.);
        let plastic_increment = (1. - scale) * q / (3. * self.shear + slope).max(1e-15);
        let corrected_yield = yield_stress + plastic_increment * slope;
        let factor = (corrected_yield / q.max(1e-15)).min(1.);
        let deviator = trial.map(|s| factor * s);
        if !plastic_increment.is_finite()
            || !corrected_yield.is_finite()
            || !deviator.into_iter().all(f64::is_finite)
        {
            return Err("overflow in explicit LAW2 solid correction");
        }
        Ok(ExplicitLaw2Update {
            deviator,
            plastic_increment,
            previous_yield: yield_stress,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_update_preserves_elastic_shear_work_and_rejects_invalid_timesteps() {
        let law = ExplicitLaw2Solid::new(35., 1., 0., 1., f64::INFINITY).unwrap();
        let mut rate = [0.; 6];
        rate[3] = 0.01;
        let update = law.update_rates([0.; 6], 0., rate, 0.02).unwrap();
        assert_eq!(update.deviator[3], (0.02 * 35.) * 0.01);
        assert_eq!(update.plastic_increment, 0.);
        let work = 0.5 * update.deviator[3] * rate[3] * 0.02;
        assert!((work - 0.5 * 35. * (0.01_f64 * 0.02).powi(2)).abs() < 1e-20);
        for dt in [0., -0.01, f64::NAN, f64::INFINITY] {
            assert!(law.update_rates([0.; 6], 0., rate, dt).is_err());
        }
        assert!(law.update_rates([f64::NAN; 6], 0., rate, 0.02).is_err());
        assert!(law.update_rates([0.; 6], -1., rate, 0.02).is_err());
        assert!(
            law.update_rates([0.; 6], 0., [f64::INFINITY; 6], 0.02)
                .is_err()
        );
        assert!(law.update_rates([0.; 6], 0., [f64::MAX; 6], 0.02).is_err());
    }

    #[test]
    fn zero_shear_preserves_source_return_mapping_for_a_faded_visit() {
        let law = ExplicitLaw2Solid::new(0., 0.15, 0.2, 0.6, 1e30).unwrap();
        let old = [0.4, -0.2, -0.2, 0., 0., 0.];
        let out = law.update(old, 0.1, [0.01; 6]).unwrap();
        let yield_stress = 0.15 + 0.2 * 0.1_f64.powf(0.6);
        let slope = 0.12 / 0.1_f64.powf(0.4);
        assert!((out.plastic_increment - (0.6 - yield_stress) / slope).abs() < 1e-14);
        for (actual, want) in out.deviator.iter().zip(old) {
            assert!((actual - want).abs() < 1e-14);
        }
        assert!(ExplicitLaw2Solid::new(-1., 0.15, 0.2, 0.6, 1e30).is_err());
    }

    #[test]
    fn original_type25_virgin_shear_uses_zero_initial_slope() {
        let law = ExplicitLaw2Solid::new(35., 0.15, 0.2, 0.6, f64::INFINITY).unwrap();
        let result = law.update([0.; 6], 0., [0., 0., 0., 0.01, 0., 0.]).unwrap();
        let trial_q = 3_f64.sqrt() * 0.35;
        assert!((result.deviator[3] - 0.15 / 3_f64.sqrt()).abs() < 1e-14);
        assert!((result.plastic_increment - (trial_q - 0.15) / 105.).abs() < 1e-14);
        assert_eq!(result.previous_yield, 0.15);
    }

    #[test]
    fn hydrostatic_increment_and_pressure_do_not_change_deviator() {
        let law = ExplicitLaw2Solid::new(35., 0.15, 0.2, 0.6, f64::INFINITY).unwrap();
        let out = law
            .update([4., 4., 4., 0., 0., 0.], 0., [0.01, 0.01, 0.01, 0., 0., 0.])
            .unwrap();
        assert_eq!(out.deviator, [0.; 6]);
        assert_eq!(out.plastic_increment, 0.);
    }

    #[test]
    fn linear_hardening_has_exact_closed_form_and_cap_removes_slope() {
        let law = ExplicitLaw2Solid::new(10., 1., 5., 1., 1.5).unwrap();
        let old = [2., -1., -1., 0., 0., 0.];
        let out = law.update(old, 0., [0.; 6]).unwrap();
        assert!((out.plastic_increment - 2. / 35.).abs() < 1e-14);
        assert!((1.5 * out.deviator[0] - (1. + 5. * 2. / 35.)).abs() < 1e-14);
        let capped = law.update(old, 1., [0.; 6]).unwrap();
        assert!((capped.plastic_increment - 0.05).abs() < 1e-14);
        assert!((capped.deviator[0] - 1.).abs() < 1e-14);
        assert!(law.update(old, -1., [0.; 6]).is_err());
    }
}
