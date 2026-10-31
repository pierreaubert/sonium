//! Six-mode elastic springs with damping and irreversible coupled rupture.
//!
//! Coordinates are relative translations followed by relative rotations in a
//! fixed frame. This model does not rotate the frame or implement plasticity.
//! Rupture is evaluated at step endpoints; refine the timestep to converge the
//! event and the energy dissipated when the spring breaks.

// Rust guideline compliant 2026-02-21

/// A six-mode spring with an ellipsoidal deformation failure surface.
#[derive(Debug, Clone)]
pub struct CoupledSpring6D {
    stiffness: [f64; 6],
    damping: [f64; 6],
    tension_limits: [f64; 6],
    compression_limits: [f64; 6],
}

/// History owned by one spring element.
#[derive(Debug, Clone, Default)]
pub struct CoupledSpringState {
    deformation: [f64; 6],
    failed: bool,
    work: f64,
    dissipated: f64,
}

/// Forces and energy at the end of one update.
#[derive(Debug, Clone, Copy)]
pub struct CoupledSpringResponse {
    /// Three forces followed by three moments, opposing positive deformation.
    pub restoring_force: [f64; 6],
    /// Recoverable elastic energy; zero after rupture.
    pub elastic_energy: f64,
    /// Cumulative work absorbed by the spring, including rupture dissipation.
    pub work: f64,
    /// Cumulative viscous and rupture dissipation.
    pub dissipated_energy: f64,
    /// Whether rupture has occurred, including on an earlier step.
    pub failed: bool,
}

impl CoupledSpring6D {
    /// Creates a spring with signed-direction deformation limits.
    ///
    /// Limits are positive magnitudes; positive infinity disables a direction.
    /// Failure occurs when the sum of squared normalized coordinates reaches one.
    ///
    /// # Panics
    /// Panics for nonfinite or negative coefficients, or nonpositive/NaN limits.
    pub fn new(
        stiffness: [f64; 6],
        damping: [f64; 6],
        tension_limits: [f64; 6],
        compression_limits: [f64; 6],
    ) -> Self {
        assert!(
            stiffness
                .iter()
                .chain(&damping)
                .all(|x| x.is_finite() && *x >= 0.0)
        );
        assert!(
            tension_limits
                .iter()
                .chain(&compression_limits)
                .all(|x| *x > 0.0)
        );
        Self {
            stiffness,
            damping,
            tension_limits,
            compression_limits,
        }
    }

    /// Advances one straight deformation increment and evaluates endpoint rupture.
    ///
    /// Start with a default, stress-free state. The increment's constant velocity
    /// drives dashpots; elastic work is integrated exactly and viscous work is
    /// nonnegative. On rupture, all remaining elastic energy becomes dissipation.
    /// An already broken spring absorbs no further work and cannot heal.
    ///
    /// # Panics
    /// Panics if `dt` is nonpositive/nonfinite or any coordinate is nonfinite.
    pub fn advance(
        &self,
        state: &mut CoupledSpringState,
        deformation: [f64; 6],
        dt: f64,
    ) -> CoupledSpringResponse {
        assert!(dt.is_finite() && dt > 0.0);
        assert!(deformation.iter().all(|x| x.is_finite()));
        let mut force = [0.0; 6];
        let mut elastic = 0.0;
        if !state.failed {
            let mut criterion = 0.0;
            for i in 0..6 {
                let q = deformation[i];
                let previous = state.deformation[i];
                let delta = q - previous;
                let viscous = self.damping[i] * delta * delta / dt;
                state.work += 0.5 * self.stiffness[i] * (q + previous) * delta + viscous;
                state.dissipated += viscous;
                elastic += 0.5 * self.stiffness[i] * q * q;
                force[i] = -self.stiffness[i] * q - self.damping[i] * delta / dt;
                let limit = if q >= 0.0 {
                    self.tension_limits[i]
                } else {
                    self.compression_limits[i]
                };
                criterion += (q / limit).powi(2);
            }
            if criterion >= 1.0 {
                state.failed = true;
                state.dissipated += elastic;
                elastic = 0.0;
                force = [0.0; 6];
            }
        }
        state.deformation = deformation;
        CoupledSpringResponse {
            restoring_force: force,
            elastic_energy: elastic,
            work: state.work,
            dissipated_energy: state.dissipated,
            failed: state.failed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_modes_fail_below_individual_limits_and_do_not_heal() {
        let spring = CoupledSpring6D::new([2.0; 6], [0.0; 6], [1.0; 6], [f64::INFINITY; 6]);
        let mut state = CoupledSpringState::default();
        let before = spring.advance(&mut state, [0.4; 6], 0.4);
        assert!(!before.failed);
        let broken = spring.advance(&mut state, [0.5; 6], 0.1);
        assert!(broken.failed);
        assert_eq!(broken.restoring_force, [0.0; 6]);
        assert!((broken.dissipated_energy - 1.5).abs() < 1e-12);
        let unloaded = spring.advance(&mut state, [0.0; 6], 1.0);
        assert!(unloaded.failed);
        assert_eq!(unloaded.work, broken.work);
        assert_eq!(unloaded.elastic_energy, 0.0);
    }

    #[test]
    fn signed_limits_and_elastic_viscous_energy_balance() {
        let spring = CoupledSpring6D::new([2.0; 6], [3.0; 6], [1.0; 6], [f64::INFINITY; 6]);
        let mut state = CoupledSpringState::default();
        for q in [-2.0, -1.0, 0.0, 0.2] {
            let result = spring.advance(&mut state, [q; 6], 0.5);
            assert!(!result.failed);
            assert!((result.work - result.elastic_energy - result.dissipated_energy).abs() < 1e-12);
        }
    }

    #[test]
    fn rupture_time_and_energy_converge() {
        let run = |dt: f64| {
            let spring = CoupledSpring6D::new([1.0; 6], [0.0; 6], [1.0; 6], [1.0; 6]);
            let mut state = CoupledSpringState::default();
            for step in 1..10000 {
                let t = step as f64 * dt;
                let response = spring.advance(&mut state, [t; 6], dt);
                if response.failed {
                    return (t, response.work);
                }
            }
            panic!("rupture was not reached");
        };
        let exact = 1.0 / 6.0_f64.sqrt();
        for dt in [0.01, 0.001, 0.0001] {
            let (time, energy) = run(dt);
            assert!((exact..exact + dt).contains(&time));
            assert!((energy - 0.5).abs() <= 6.0 * (exact + dt) * dt);
        }
    }
}
