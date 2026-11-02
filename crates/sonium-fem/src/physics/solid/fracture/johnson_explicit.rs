//! Explicit Johnson-Cook solid failure with cycle-based fading.
//!
//! Matches FAIL_JOHNSON's Ifail_so=1 lifecycle. The caller applies the
//! returned activity to its solid assembly and handles contact topology and
//! energy accounting. This is not the instantaneous generic erosion policy.

// Rust guideline compliant 2026-02-21
use super::ductile::JohnsonCookDamage;

/// Validated Johnson-Cook parameters for explicit solid deletion.
#[derive(Debug, Clone, Copy)]
pub struct JohnsonExplicitFailure {
    law: JohnsonCookDamage,
    minimum_strain: f64,
}

/// Irreversible failure history for one solid material point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JohnsonFailureState {
    damage: f64,
    activity: f64,
    failure_time: Option<f64>,
}

impl Default for JohnsonFailureState {
    fn default() -> Self {
        Self {
            damage: 0.,
            activity: 1.,
            failure_time: None,
        }
    }
}

impl JohnsonFailureState {
    /// Limits activity to a shared element factor without changing point damage.
    ///
    /// Multi-point solids propagate their minimum activity between material
    /// cycles. This operation cannot reactivate a faded point or mark an
    /// undamaged point as ruptured. Call it before advancing the next cycle.
    ///
    /// # Errors
    /// Rejects nonfinite factors or values outside zero through one unchanged.
    pub fn limit_activity(&mut self, activity: f64) -> Result<(), &'static str> {
        if !activity.is_finite() || !(0. ..=1.).contains(&activity) {
            return Err("invalid shared failure activity");
        }
        self.activity = self.activity.min(activity);
        Ok(())
    }

    /// Returns accumulated damage, capped at one.
    pub fn damage(&self) -> f64 {
        self.damage
    }

    /// Returns the current fading factor; zero denotes completed deletion.
    pub fn activity(&self) -> f64 {
        self.activity
    }

    /// Returns the time damage first reached one, before fading completed.
    pub fn failure_time(&self) -> Option<f64> {
        self.failure_time
    }
}

impl JohnsonExplicitFailure {
    /// Validates a failure law and its nonnegative fracture-strain floor.
    ///
    /// Zero reference rate is accepted when rate dependence is disabled.
    ///
    /// # Errors
    /// Rejects nonfinite parameters, negative strain floors, and a nonpositive
    /// reference rate when D4 is nonzero.
    pub fn new(law: JohnsonCookDamage, minimum_strain: f64) -> Result<Self, &'static str> {
        if ![
            law.d1,
            law.d2,
            law.d3,
            law.d4,
            law.d5,
            law.reference_strain_rate,
            minimum_strain,
        ]
        .into_iter()
        .all(f64::is_finite)
            || minimum_strain < 0.
            || (law.d4 != 0. && law.reference_strain_rate <= 0.)
        {
            return Err("invalid explicit Johnson-Cook failure parameters");
        }
        Ok(Self {
            law,
            minimum_strain,
        })
    }

    /// Advances damage and fading once per explicit material cycle.
    ///
    /// Stress order is xx, yy, zz, xy, yz, zx, with tension positive.
    /// `plastic_increment` is equivalent plastic strain, `rate` its rate in
    /// the model's time units, and `temperature` the homologous temperature.
    /// Rate and temperature inputs are unused when D4 and D5 respectively
    /// vanish. Damage stops accumulating after rupture; fading continues even
    /// during elastic cycles. No stress or energy is silently discarded here.
    ///
    /// # Errors
    /// Rejects invalid active inputs or nonfinite fracture strain without
    /// changing the state. Time must be finite and strain increments nonnegative.
    pub fn advance(
        &self,
        state: &mut JohnsonFailureState,
        stress: [f64; 6],
        plastic_increment: f64,
        rate: f64,
        temperature: f64,
        time: f64,
    ) -> Result<(), &'static str> {
        if !time.is_finite() || !plastic_increment.is_finite() || plastic_increment < 0. {
            return Err("invalid explicit failure cycle");
        }
        let mut next = *state;
        // FAIL_JOHNSON checks the 0.1 cutoff BEFORE multiplying by 0.8.
        // Unsuffixed source literals are default REAL (f32), even in MYREAL8
        // builds. The rupture FOUR_OVER_5 constant below is instead real*8.
        if next.activity < f64::from(0.1_f32) {
            next.activity = 0.;
        }
        if next.activity < 1. {
            next.activity *= f64::from(0.8_f32);
        }
        if next.activity == 1. && plastic_increment != 0. {
            if !stress.into_iter().all(f64::is_finite)
                || (self.law.d4 != 0. && (!rate.is_finite() || rate < 0.))
                || (self.law.d5 != 0. && !temperature.is_finite())
            {
                return Err("invalid explicit failure material input");
            }
            let mean = (stress[0] + stress[1] + stress[2]) / 3.;
            let q = (1.5 * stress[..3].iter().map(|s| (s - mean).powi(2)).sum::<f64>()
                + 3. * stress[3..].iter().map(|s| s * s).sum::<f64>())
            .sqrt();
            // Source EM20 protects zero equivalent stress, without changing p.
            let mut strain = self.law.d1 + self.law.d2 * (self.law.d3 * mean / q.max(1e-20)).exp();
            if self.law.d4 != 0. {
                strain *= 1. + self.law.d4 * (rate / self.law.reference_strain_rate).max(1.).ln();
            }
            if self.law.d5 != 0. {
                strain *= 1. + self.law.d5 * temperature;
            }
            if !strain.is_finite() {
                return Err("nonfinite explicit fracture strain");
            }
            strain = strain.max(self.minimum_strain);
            if strain > 0. {
                next.damage = (next.damage + plastic_increment / strain).min(1.);
            }
        }
        if next.activity == 1. && next.damage >= 1. {
            next.activity = 0.8;
            next.failure_time = Some(time);
        }
        *state = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_activity_preserves_local_damage_and_cannot_reactivate() {
        let mut state = JohnsonFailureState::default();
        state.limit_activity(0.8).unwrap();
        assert_eq!(state.damage(), 0.);
        assert_eq!(state.failure_time(), None);
        state.limit_activity(1.).unwrap();
        assert_eq!(state.activity(), 0.8);
        for invalid in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let saved = state;
            assert!(state.limit_activity(invalid).is_err());
            assert_eq!(state, saved);
        }
        state.limit_activity(0.).unwrap();
        state.limit_activity(1.).unwrap();
        assert_eq!(state.activity(), 0.);
    }

    #[test]
    fn original_type25_locus_and_cycle_fade() {
        let model =
            JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 0.), 0.)
                .unwrap();
        let mut s = JohnsonFailureState::default();
        // Uniaxial tension has triaxiality 1/3, independent of stress scale.
        let fracture = 0.1 + 0.1 * (-0.1_f64 / 3.).exp();
        model
            .advance(
                &mut s,
                [3., 0., 0., 0., 0., 0.],
                fracture / 2.,
                f64::NAN,
                f64::NAN,
                1.,
            )
            .unwrap();
        assert!((s.damage() - 0.5).abs() < 1e-14);
        assert_eq!(s.activity(), 1.);
        model
            .advance(
                &mut s,
                [3., 0., 0., 0., 0., 0.],
                fracture,
                f64::NAN,
                f64::NAN,
                2.,
            )
            .unwrap();
        assert_eq!(s.failure_time(), Some(2.));
        for cycle in 1..=11 {
            assert!((s.activity() - 0.8 * f64::from(0.8_f32).powi(cycle - 1)).abs() < 1e-14);
            model
                .advance(&mut s, [0.; 6], 0., 0., 0., 2. + f64::from(cycle))
                .unwrap();
        }
        assert_eq!(s.activity(), 0.);
        assert_eq!(s.damage(), 1.);
        assert_eq!(s.failure_time(), Some(2.));
    }

    #[test]
    fn rate_floor_and_invalid_update_are_explicit() {
        let model =
            JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.2, 0., 0., 0.1, 0., 1.), 0.)
                .unwrap();
        let mut slow = JohnsonFailureState::default();
        model
            .advance(&mut slow, [0.; 6], 0.1, 0.01, 0., 0.)
            .unwrap();
        assert_eq!(slow.damage(), 0.5);
        let saved = slow;
        assert!(
            model
                .advance(&mut slow, [f64::NAN; 6], 0.1, 1., 0., 1.)
                .is_err()
        );
        assert_eq!(slow, saved);
        let mut fast = JohnsonFailureState::default();
        model.advance(&mut fast, [0.; 6], 0.1, 10., 0., 0.).unwrap();
        assert!((fast.damage() - 0.5 / (1. + 0.1 * 10_f64.ln())).abs() < 1e-14);
    }
}
