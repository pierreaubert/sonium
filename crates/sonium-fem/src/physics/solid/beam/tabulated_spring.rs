//! History-dependent scalar spring laws with tabulated force envelopes.
//!
//! Coordinates may be translations or rotations. Curves extrapolate linearly;
//! these spring laws must not use clamped material-table evaluation. Each mode
//! owns independent history. Damping, frame evolution and rupture are separate.

// Rust guideline compliant 2026-02-21

use crate::physics::solid::plasticity::funct::Funct1D;

/// Loading and unloading rule for a tabulated spring mode.
#[derive(Debug, Clone)]
pub enum SpringHardening {
    /// Reversible nonlinear force as a function of total deformation (H=0).
    Elastic,
    /// Accumulated plastic deformation expands both yield directions (H=1).
    Isotropic,
    /// Isotropic hardening with a force-dependent unloading stiffness (H=6).
    IsotropicNonlinear {
        /// Inverse unloading curve: force abscissae and deformation ordinates.
        ///
        /// All segment slopes must be strictly positive. The reciprocal slope
        /// at the previous force is the elastic predictor's tangent stiffness.
        compliance: Funct1D,
    },
    /// Independent positive and negative residual deformations (H=2).
    Separate,
    /// Elastic unloading between upper and lower force envelopes (H=4).
    Kinematic {
        /// Lower force envelope as a function of total deformation.
        lower: Funct1D,
    },
    /// Direction-dependent loading and unloading envelopes with elastic reversals (H=7).
    ElasticHysteresis {
        /// Signed unloading envelope as a function of total deformation.
        unloading: Funct1D,
    },
    /// Nonlinear unloading between residual deformation and the prior maximum (H=5).
    NonlinearUnloading {
        /// Residual deformation as a function of peak deformation.
        residual: Funct1D,
    },
}

/// A scalar spring with tabulated, history-dependent forces.
#[derive(Debug, Clone)]
pub struct TabulatedSpring {
    stiffness: f64,
    envelope: Funct1D,
    hardening: SpringHardening,
}

/// Independent deformation and force history for one spring mode.
#[derive(Debug, Clone, Default)]
pub struct TabulatedSpringState {
    deformation: f64,
    force: f64,
    accumulated_plastic: f64,
    hardening_coordinate: f64,
    yield_force: f64,
    positive_history: f64,
    negative_history: f64,
    work: f64,
}

impl TabulatedSpringState {
    /// Returns the current internal force, positive in tension.
    pub fn force(&self) -> f64 {
        self.force
    }

    /// Returns cumulative trapezoidal force-displacement work.
    pub fn work(&self) -> f64 {
        self.work
    }
}

impl TabulatedSpring {
    /// Creates a spring from an envelope and an unloading rule.
    ///
    /// Curves describe signed force versus signed deformation. Isotropic and
    /// separate hardening require envelopes through the origin with tensile
    /// forces positive and compressive forces negative. Kinematic bounds must
    /// remain ordered throughout the intended deformation range. Nonlinear
    /// unloading additionally requires signed residual deformations and a
    /// positive secant stiffness at the reached loading extrema.
    ///
    /// # Panics
    /// Panics if `stiffness` is not finite and strictly positive.
    pub fn new(stiffness: f64, envelope: Funct1D, hardening: SpringHardening) -> Self {
        assert!(stiffness.is_finite() && stiffness > 0.0);
        Self {
            stiffness,
            envelope,
            hardening,
        }
    }

    /// Advances an axial element and returns equal-and-opposite nodal forces.
    ///
    /// The deformation is current separation minus `reference_length`; the
    /// forces follow the current element axis, permitting finite rotations.
    /// Forces act on the nodes, so positive tensile force pulls them together.
    ///
    /// # Panics
    /// Panics for nonpositive/nonfinite lengths, invalid coordinates, coincident
    /// nodes, or the constitutive contract violations of [`Self::advance`].
    pub fn advance_axial(
        &self,
        state: &mut TabulatedSpringState,
        nodes: [[f64; 3]; 2],
        reference_length: f64,
    ) -> [[f64; 3]; 2] {
        assert!(reference_length.is_finite() && reference_length > 0.0);
        assert!(nodes.iter().flatten().all(|x| x.is_finite()));
        let separation: [f64; 3] = std::array::from_fn(|i| nodes[1][i] - nodes[0][i]);
        let length = separation.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(length.is_finite() && length > 0.0);
        let tension = self.advance(state, length - reference_length);
        let first: [f64; 3] = std::array::from_fn(|i| tension * separation[i] / length);
        [first, first.map(|x| -x)]
    }

    /// Advances the mode to a new relative deformation.
    ///
    /// The isotropic rule uses an elastic predictor followed by an explicit
    /// envelope projection; timestep refinement is required for changing yield
    /// forces. Work uses endpoint quadrature and also requires refinement at
    /// reversals and curve knots. Reusing a state with another law is invalid.
    ///
    /// # Panics
    /// Panics for nonfinite deformation, crossed envelopes, or invalid unloading compliance.
    pub fn advance(&self, state: &mut TabulatedSpringState, deformation: f64) -> f64 {
        assert!(deformation.is_finite());
        let delta = deformation - state.deformation;
        let trial = state.force + self.stiffness * delta;
        let envelope = |q| self.envelope.eval_extrapolated(q);
        let force = match &self.hardening {
            SpringHardening::Elastic => envelope(deformation),
            SpringHardening::Isotropic => {
                let direction = if trial >= 0.0 { 1.0 } else { -1.0 };
                let equivalent = direction * state.accumulated_plastic + trial / self.stiffness;
                let bound = envelope(equivalent);
                let correction = (direction * (trial - bound)).max(0.0);
                state.accumulated_plastic += correction / self.stiffness;
                trial - direction * correction
            }
            SpringHardening::IsotropicNonlinear { compliance } => {
                let tangent_compliance = compliance.slope(state.force);
                assert!(tangent_compliance.is_finite() && tangent_compliance > 0.0);
                let predictor = state.force + delta / tangent_compliance;
                if predictor.abs() > state.yield_force {
                    let direction = if predictor >= 0.0 { 1.0 } else { -1.0 };
                    let coordinate = direction * state.hardening_coordinate + delta;
                    let projected = envelope(coordinate);
                    state.yield_force = projected.abs();
                    state.hardening_coordinate += delta.abs();
                    projected
                } else {
                    predictor
                }
            }
            SpringHardening::Separate => {
                if deformation > state.positive_history {
                    let force = (self.stiffness * (deformation - state.positive_history))
                        .min(envelope(deformation));
                    state.positive_history = deformation - force / self.stiffness;
                    force
                } else if deformation < state.negative_history {
                    let force = (self.stiffness * (deformation - state.negative_history))
                        .max(envelope(deformation));
                    state.negative_history = deformation - force / self.stiffness;
                    force
                } else {
                    0.0
                }
            }
            SpringHardening::Kinematic { lower } => {
                let lo = lower.eval_extrapolated(deformation);
                let hi = envelope(deformation);
                assert!(lo <= hi, "crossed spring force envelopes");
                trial.clamp(lo, hi)
            }
            SpringHardening::ElasticHysteresis { unloading } => {
                let loading = envelope(deformation);
                let unloading = unloading.eval_extrapolated(deformation);
                match (deformation >= 0.0, delta >= 0.0) {
                    (true, true) => trial.min(loading),
                    (true, false) => trial.max(unloading),
                    (false, true) => trial.min(unloading),
                    (false, false) => trial.max(loading),
                }
            }
            SpringHardening::NonlinearUnloading { residual } => {
                if deformation > state.positive_history {
                    state.positive_history = deformation;
                    envelope(deformation)
                } else if deformation < state.negative_history {
                    state.negative_history = deformation;
                    envelope(deformation)
                } else if deformation == 0.0 {
                    0.0
                } else {
                    // Reflect compression into positive coordinates, then use
                    // the same residual/peak interval and unloading envelope.
                    let sign = deformation.signum();
                    let peak = if sign > 0.0 {
                        state.positive_history
                    } else {
                        state.negative_history
                    };
                    let peak_force = sign * envelope(peak);
                    let residual_q = (sign * residual.eval_extrapolated(peak)).max(0.0);
                    let q = sign * deformation;
                    if q <= residual_q || peak_force <= 0.0 {
                        0.0
                    } else {
                        let residual_q = residual_q.min(sign * peak - peak_force / self.stiffness);
                        let span = sign * peak - residual_q;
                        let fraction = ((q - residual_q) / span).clamp(0.0, 1.0);
                        let exponent = span * self.stiffness / peak_force;
                        let lower = peak_force * fraction.powf(exponent);
                        let upper = (peak_force * fraction).min(sign * envelope(deformation));
                        sign * (sign * trial).max(lower).max(0.0).min(upper)
                    }
                }
            }
        };
        state.work += 0.5 * (state.force + force) * delta;
        state.force = force;
        state.deformation = deformation;
        force
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn envelope() -> Funct1D {
        Funct1D::new(
            vec![-10.0, -0.1, 0.0, 0.1, 10.0],
            vec![-200.0, -100.0, 0.0, 100.0, 200.0],
        )
        .unwrap()
    }

    #[test]
    fn elastic_curve_extrapolates_and_recovers_work() {
        let spring = TabulatedSpring::new(1000.0, envelope(), SpringHardening::Elastic);
        let mut state = TabulatedSpringState::default();
        for q in [0.1, 10.0, 20.0] {
            spring.advance(&mut state, q);
        }
        assert!((state.force() - (200.0 + 100.0 / 9.9 * 10.0)).abs() < 1e-12);
        for q in [10.0, 0.1, 0.0] {
            spring.advance(&mut state, q);
        }
        assert!(state.work().abs() < 1e-10);
    }

    #[test]
    fn kinematic_unloading_uses_elastic_slope_and_both_envelopes() {
        let upper = Funct1D::new(vec![-10.0, 10.0], vec![0.0, 200.0]).unwrap();
        let lower = Funct1D::new(vec![-10.0, 10.0], vec![-200.0, 0.0]).unwrap();
        let spring = TabulatedSpring::new(1000.0, upper, SpringHardening::Kinematic { lower });
        let mut state = TabulatedSpringState::default();
        assert!((spring.advance(&mut state, 1.0) - 110.0).abs() < 1e-10);
        assert!((spring.advance(&mut state, 0.95) - 60.0).abs() < 1e-10);
        assert!((spring.advance(&mut state, 0.5) + 95.0).abs() < 1e-10);
    }

    #[test]
    fn extrapolation_does_not_change_existing_clamped_evaluation() {
        let function = envelope();
        assert_eq!(function.eval(20.0), 200.0);
        assert_eq!(function.eval(-20.0), -200.0);
        assert!(function.eval_extrapolated(20.0) > 200.0);
        assert!(function.eval_extrapolated(-20.0) < -200.0);
        assert!(function.eval_extrapolated(f64::NAN).is_nan());
    }

    #[test]
    fn nonlinear_isotropic_uses_unloading_tangent_and_retains_yield_on_reversal() {
        let envelope = Funct1D::new(vec![-3.0, 3.0], vec![-100.0, 100.0]).unwrap();
        let compliance = Funct1D::new(vec![-70.0, 70.0], vec![-1.0, 1.0]).unwrap();
        let spring = TabulatedSpring::new(
            500.0,
            envelope,
            SpringHardening::IsotropicNonlinear { compliance },
        );
        let mut state = TabulatedSpringState::default();
        assert!((spring.advance(&mut state, 1.0) - 100.0 / 3.0).abs() < 1e-10);
        assert!((spring.advance(&mut state, 0.9) - (100.0 / 3.0 - 7.0)).abs() < 1e-10);
        assert_eq!(state.hardening_coordinate, 1.0);
        let reverse = spring.advance(&mut state, -1.0);
        assert!(reverse < -100.0 / 3.0);
        assert!(state.hardening_coordinate > 1.0);
    }

    #[test]
    fn axial_force_follows_rotated_axis_and_preserves_action_reaction() {
        let law = TabulatedSpring::new(
            100.0,
            Funct1D::new(vec![-1.0, 1.0], vec![-100.0, 100.0]).unwrap(),
            SpringHardening::Elastic,
        );
        let mut state = TabulatedSpringState::default();
        let forces = law.advance_axial(&mut state, [[4.0, 2.0, 3.0], [4.72, 2.96, 3.0]], 1.0);
        for i in 0..3 {
            assert!((forces[0][i] + forces[1][i]).abs() < 1e-12);
        }
        assert!((forces[0][0] - 12.0).abs() < 1e-10);
        assert!((forces[0][1] - 16.0).abs() < 1e-10);
        assert!((state.work() - 2.0).abs() < 1e-10);
    }

    #[test]
    fn elastic_hysteresis_has_distinct_loading_unloading_and_positive_cycle_work() {
        let spring = TabulatedSpring::new(
            100.0,
            Funct1D::new(vec![-2.0, 2.0], vec![-20.0, 20.0]).unwrap(),
            SpringHardening::ElasticHysteresis {
                unloading: Funct1D::new(vec![-2.0, 2.0], vec![-10.0, 10.0]).unwrap(),
            },
        );
        let mut state = TabulatedSpringState::default();
        assert!((spring.advance(&mut state, 1.0) - 10.0).abs() < 1e-10);
        assert!((spring.advance(&mut state, 0.99) - 9.0).abs() < 1e-10);
        assert!((spring.advance(&mut state, 0.5) - 2.5).abs() < 1e-10);
        spring.advance(&mut state, 0.0);
        assert!(state.work() > 0.0);
        assert!(state.force().abs() < 1e-10);
    }

    #[test]
    fn separate_hardening_has_a_slack_interval() {
        let spring = TabulatedSpring::new(1000.0, envelope(), SpringHardening::Separate);
        let mut state = TabulatedSpringState::default();
        spring.advance(&mut state, 1.0);
        assert_eq!(spring.advance(&mut state, 0.5), 0.0);
        assert!(spring.advance(&mut state, -1.0) < 0.0);
        assert_eq!(spring.advance(&mut state, 0.0), 0.0);
    }

    #[test]
    fn isotropic_cycling_expands_yield_and_retains_dissipation() {
        let spring = TabulatedSpring::new(1000.0, envelope(), SpringHardening::Isotropic);
        let mut state = TabulatedSpringState::default();
        for i in 1..=1000 {
            spring.advance(&mut state, i as f64 / 1000.0);
        }
        let first = state.force();
        for i in 1..=2000 {
            spring.advance(&mut state, 1.0 - i as f64 / 1000.0);
        }
        assert!(-state.force() > first);
        assert!(state.work() > 0.0);
    }

    #[test]
    fn nonlinear_unloading_is_symmetric_and_stress_free_at_residual() {
        let residual = Funct1D::new(vec![-10.0, 10.0], vec![-5.0, 5.0]).unwrap();
        let spring = TabulatedSpring::new(
            1000.0,
            envelope(),
            SpringHardening::NonlinearUnloading { residual },
        );
        let mut positive = TabulatedSpringState::default();
        let mut negative = TabulatedSpringState::default();
        for q in [0.1, 1.0, 2.0, 1.5, 1.0, 0.0] {
            let a = spring.advance(&mut positive, q);
            let b = spring.advance(&mut negative, -q);
            assert!((a + b).abs() < 1e-10);
        }
        assert_eq!(positive.force(), 0.0);
        assert!(positive.work() > 0.0);
    }
}
