//! Yield surfaces and work hardening for CRASURV orthotropic shell plasticity.
//!
//! These models use material-axis stresses `[xx, yy, xy]`. The rate-independent
//! update supports tensile damage and global plastic-work failure. Directional
//! plastic softening, rate effects, XFEM, and shell integration are not included.
//! The asymmetric quadratic surface is `linear · stress + stress · Q · stress`.
//! Work hardening uses normalized accumulated plastic work, not plastic strain.

// Rust guideline compliant 2026-02-21
use super::OrthotropicStrength;

/// Convex plane-stress Tsai-Wu surface with distinct tensile and compressive strengths.
#[derive(Debug, Clone, Copy)]
pub struct TsaiWuSurface {
    linear: [f64; 2],
    quadratic: [f64; 3],
    interaction: f64,
}

impl TsaiWuSurface {
    /// Constructs the surface using the LAW25 interaction coefficient `alpha`.
    ///
    /// The mixed coefficient is `-alpha / (2 sqrt(Xt Xc Yt Yc))`.
    /// Strict convexity requires `abs(alpha) < 2`.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite strengths, nonconvex interaction, and
    /// strengths whose coefficient arithmetic is not representable.
    pub fn new(strength: OrthotropicStrength, alpha: f64) -> Result<Self, &'static str> {
        let OrthotropicStrength {
            x_tension: xt,
            x_compression: xc,
            y_tension: yt,
            y_compression: yc,
            shear,
        } = strength;
        if ![xt, xc, yt, yc, shear]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
            || !alpha.is_finite()
            || alpha.abs() >= 2.0
        {
            return Err("Tsai-Wu needs positive strengths and abs(alpha) < 2");
        }
        let quadratic = [(1.0 / xt) / xc, (1.0 / yt) / yc, (1.0 / shear) / shear];
        let linear = [1.0 / xt - 1.0 / xc, 1.0 / yt - 1.0 / yc];
        let interaction = -0.5 * alpha * quadratic[0].sqrt() * quadratic[1].sqrt();
        if !quadratic.iter().all(|v| v.is_finite() && *v > 0.0)
            || !linear.iter().all(|v| v.is_finite())
            || !interaction.is_finite()
        {
            return Err("unrepresentable Tsai-Wu coefficients");
        }
        Ok(Self {
            linear,
            quadratic,
            interaction,
        })
    }

    fn terms(&self, stress: [f64; 3]) -> Result<(f64, f64), &'static str> {
        let [x, y, xy] = stress;
        let linear = self.linear[0] * x + self.linear[1] * y;
        let quadratic = self.quadratic[0] * x * x
            + self.quadratic[1] * y * y
            + self.quadratic[2] * xy * xy
            + 2.0 * self.interaction * x * y;
        if !stress.iter().all(|v| v.is_finite())
            || !linear.is_finite()
            || !quadratic.is_finite()
            || quadratic < 0.0
        {
            return Err("unrepresentable Tsai-Wu stress evaluation");
        }
        Ok((linear, quadratic))
    }

    /// Evaluates the yield index; values above one lie outside the surface.
    ///
    /// # Errors
    /// Rejects nonfinite inputs and unrepresentable evaluations.
    pub fn index(&self, stress: [f64; 3]) -> Result<f64, &'static str> {
        let (linear, quadratic) = self.terms(stress)?;
        let value = linear + quadratic;
        if !value.is_finite() {
            return Err("unrepresentable Tsai-Wu index");
        }
        Ok(value)
    }

    /// Computes the stress gradient, with shear conjugate to engineering shear strain.
    ///
    /// # Errors
    /// Rejects nonfinite inputs and unrepresentable gradients.
    pub fn gradient(&self, stress: [f64; 3]) -> Result<[f64; 3], &'static str> {
        self.terms(stress)?;
        let [x, y, xy] = stress;
        let gradient = [
            self.linear[0] + 2.0 * (self.quadratic[0] * x + self.interaction * y),
            self.linear[1] + 2.0 * (self.quadratic[1] * y + self.interaction * x),
            2.0 * self.quadratic[2] * xy,
        ];
        if !gradient.iter().all(|v| v.is_finite()) {
            return Err("unrepresentable Tsai-Wu gradient");
        }
        Ok(gradient)
    }

    /// Radially projects an exterior stress onto the surface, preserving interior states.
    ///
    /// This geometric projection does not perform an associative plastic return
    /// or advance plastic work. The positive quadratic root is evaluated without
    /// subtractive cancellation when the linear coefficient is positive.
    ///
    /// # Errors
    /// Rejects nonfinite inputs and unrepresentable projection arithmetic.
    pub fn project(&self, stress: [f64; 3]) -> Result<[f64; 3], &'static str> {
        let (b, a) = self.terms(stress)?;
        if self.index(stress)? <= 1.0 {
            return Ok(stress);
        }
        let root = b.hypot(2.0 * a.sqrt());
        let scale = if b >= 0.0 {
            2.0 / (b + root)
        } else {
            (root - b) / (2.0 * a)
        };
        if !scale.is_finite() || !(0.0..=1.0).contains(&scale) || scale == 0.0 {
            return Err("unrepresentable Tsai-Wu radial projection");
        }
        Ok(stress.map(|v| scale * v))
    }
    /// Finds the surface intersection on the stress line nearest to the input.
    ///
    /// Unlike `project`, this also extends interior stresses to the boundary.
    /// Both roots are considered because CRASURV anchors its explicit plastic
    /// correction at the intersection nearest to the committed stress.
    ///
    /// # Errors
    /// Rejects the zero direction, nonfinite input, and unrepresentable roots.
    pub fn nearest_radial_intersection(&self, stress: [f64; 3]) -> Result<[f64; 3], &'static str> {
        let (b, a) = self.terms(stress)?;
        if a <= 0.0 {
            return Err("zero Tsai-Wu intersection direction");
        }
        let discriminant = b.hypot(2.0 * a.sqrt());
        let positive = if b >= 0.0 {
            2.0 / (b + discriminant)
        } else {
            (discriminant - b) / (2.0 * a)
        };
        let negative = -(1.0 / a) / positive;
        let scale = if (positive - 1.0).abs() <= (negative - 1.0).abs() {
            positive
        } else {
            negative
        };
        let result = stress.map(|v| scale * v);
        if !scale.is_finite() || !result.iter().all(|v| v.is_finite()) {
            return Err("unrepresentable Tsai-Wu intersection");
        }
        Ok(result)
    }
}

/// Capped power-law strength driven by normalized plastic work.
#[derive(Debug, Clone, Copy)]
pub struct PlasticWorkHardening {
    initial: f64,
    coefficient: f64,
    exponent: f64,
    cap: f64,
}
impl PlasticWorkHardening {
    /// Constructs `min(initial * (1 + coefficient * work^exponent), cap)`.
    ///
    /// # Errors
    /// Rejects nonfinite parameters, nonpositive initial strength or exponent,
    /// negative hardening coefficient, and caps below the initial strength.
    pub fn new(
        initial: f64,
        coefficient: f64,
        exponent: f64,
        cap: f64,
    ) -> Result<Self, &'static str> {
        if ![initial, coefficient, exponent, cap]
            .iter()
            .all(|v| v.is_finite())
            || initial <= 0.0
            || coefficient < 0.0
            || exponent <= 0.0
            || cap < initial
        {
            return Err("invalid plastic-work hardening parameters");
        }
        Ok(Self {
            initial,
            coefficient,
            exponent,
            cap,
        })
    }

    /// Evaluates strength from plastic-work density divided by reference work density.
    ///
    /// # Errors
    /// Rejects negative or nonfinite normalized accumulated plastic work.
    pub fn strength(&self, work: f64) -> Result<f64, &'static str> {
        if !work.is_finite() || work < 0.0 {
            return Err("invalid normalized plastic work");
        }
        if self.coefficient == 0.0 || work == 0.0 {
            return Ok(self.initial);
        }
        Ok((self.initial * (1.0 + self.coefficient * work.powf(self.exponent))).min(self.cap))
    }
}

/// Tensile damage thresholds for one orthotropic direction.
#[derive(Debug, Clone, Copy)]
pub struct TensileDamage {
    onset: f64,
    final_strain: f64,
    cap: f64,
}
impl TensileDamage {
    /// Constructs linear tensile stress softening with a residual stiffness cap.
    ///
    /// # Errors
    /// Requires finite `0 < onset < final_strain` and `0 < cap < 1`.
    pub fn new(onset: f64, final_strain: f64, cap: f64) -> Result<Self, &'static str> {
        if ![onset, final_strain, cap].iter().all(|v| v.is_finite())
            || onset <= 0.0
            || final_strain <= onset
            || cap <= 0.0
            || cap >= 1.0
        {
            return Err("invalid tensile damage thresholds");
        }
        Ok(Self {
            onset,
            final_strain,
            cap,
        })
    }
    fn value(&self, strain: f64) -> f64 {
        if strain <= self.onset {
            return 0.0;
        }
        ((1.0 - self.onset / strain) * self.final_strain / (self.final_strain - self.onset))
            .min(self.cap)
    }
}

/// Committed rate-independent CRASURV material-axis history.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CrasurvState {
    /// In-plane Cauchy stress `[xx, yy, xy]`.
    pub stress: [f64; 3],
    /// Accumulated strains `[xx, yy, engineering_xy]`.
    pub strain: [f64; 3],
    /// Irreversible tensile damage in the two material directions.
    pub damage: [f64; 2],
    /// Nonnegative opening strain accumulated after damage initiation.
    pub opening: [f64; 2],
    /// Accumulated plastic-work density divided by reference work density.
    pub normalized_work: f64,
    /// Whether global plastic-work or tensile-damage failure has occurred.
    pub failed: bool,
    /// Whether plastic-work failure requires subsequent stress decay.
    pub work_failed: bool,
}

/// Rate-independent CRASURV plane-stress update with unilateral tensile damage.
///
/// Strength curves are ordered `[Xt, Yt, Xc, Yc, shear]`. The explicit
/// tangent-plane plastic correction uses the committed stress as its surface
/// anchor and evaluates hardening from committed work. Damage closes under
/// compression. Failure initiates a per-update 0.8 stress decay on later steps;
/// this legacy algorithm is deliberately step-dependent after failure.
/// Directional plastic softening, strain-rate effects and XFEM are unsupported.
#[derive(Debug, Clone)]
pub struct CrasurvPlaneStress {
    elastic: [f64; 4],
    hardening: [PlasticWorkHardening; 5],
    damage: [TensileDamage; 2],
    alpha: f64,
    reference_work: f64,
    failure_work: f64,
}
impl CrasurvPlaneStress {
    /// Creates a model with `[E1,E2,nu12,G12]` and normalized failure-work threshold.
    ///
    /// # Errors
    /// Rejects nonfinite or non-positive-definite elastic constants, nonconvex
    /// interaction, and nonpositive work scales.
    pub fn new(
        elastic: [f64; 4],
        hardening: [PlasticWorkHardening; 5],
        damage: [TensileDamage; 2],
        alpha: f64,
        reference_work: f64,
        failure_work: f64,
    ) -> Result<Self, &'static str> {
        let [e1, e2, nu, g] = elastic;
        if !elastic.iter().all(|v| v.is_finite())
            || e1 <= 0.0
            || e2 <= 0.0
            || g <= 0.0
            || !alpha.is_finite()
            || alpha.abs() >= 2.0
            || !reference_work.is_finite()
            || reference_work <= 0.0
            || !failure_work.is_finite()
            || failure_work <= 0.0
            || !((1.0 - nu * nu * e2 / e1).is_finite() && 1.0 - nu * nu * e2 / e1 > 0.0)
        {
            return Err("invalid CRASURV material parameters");
        }
        let model = Self {
            elastic,
            hardening,
            damage,
            alpha,
            reference_work,
            failure_work,
        };
        model.surface(0.0)?;
        Ok(model)
    }
    fn surface(&self, work: f64) -> Result<TsaiWuSurface, &'static str> {
        TsaiWuSurface::new(
            OrthotropicStrength {
                x_tension: self.hardening[0].strength(work)?,
                y_tension: self.hardening[1].strength(work)?,
                x_compression: self.hardening[2].strength(work)?,
                y_compression: self.hardening[3].strength(work)?,
                shear: self.hardening[4].strength(work)?,
            },
            self.alpha,
        )
    }
    fn validate_state(&self, state: &CrasurvState) -> Result<(), &'static str> {
        if !state
            .stress
            .iter()
            .chain(&state.strain)
            .all(|v| v.is_finite())
            || !state.normalized_work.is_finite()
            || state.normalized_work < 0.0
            || !(0..2).all(|i| {
                state.damage[i].is_finite()
                    && state.damage[i] >= 0.0
                    && state.damage[i] <= self.damage[i].cap
                    && state.opening[i].is_finite()
                    && state.opening[i] >= 0.0
            })
        {
            return Err("invalid CRASURV history");
        }
        Ok(())
    }
    /// Computes a complete candidate state without changing committed history.
    ///
    /// The increment uses engineering shear. Commit the returned value only
    /// after the containing element has successfully updated all layers.
    ///
    /// # Errors
    /// Rejects invalid history, nonfinite strain increments, and unrepresentable
    /// elastic, plastic, damage or work arithmetic.
    pub fn advance(
        &self,
        state: &CrasurvState,
        increment: [f64; 3],
    ) -> Result<CrasurvState, &'static str> {
        self.validate_state(state)?;
        if !increment.iter().all(|v| v.is_finite()) {
            return Err("invalid CRASURV strain increment");
        }
        let mut next = *state;
        next.strain = std::array::from_fn(|i| state.strain[i] + increment[i]);
        if state.work_failed {
            // Legacy post-failure stress relaxation, applied once per update.
            next.stress = state.stress.map(|v| 0.8 * v);
            self.validate_state(&next)?;
            return Ok(next);
        }
        let [e1, e2, nu, g] = self.elastic;
        let nu21 = nu * e2 / e1;
        let retention = |damage: [f64; 2]| -> [f64; 2] {
            std::array::from_fn(|i| {
                if state.stress[i] >= 0.0 {
                    1.0 - damage[i]
                } else {
                    1.0
                }
            })
        };
        let old = retention(state.damage);
        let coupled = if old == [1.0, 1.0] { 1.0 } else { 0.0 };
        let elastic_strain = [
            (state.stress[0] / old[0] - nu * state.stress[1] * coupled) / e1 + increment[0],
            (state.stress[1] / old[1] - nu21 * state.stress[0] * coupled) / e2 + increment[1],
            state.stress[2] / (old[0] * old[1] * g) + increment[2],
        ];
        for (i, &delta) in increment.iter().take(2).enumerate() {
            if state.damage[i] > 0.0 {
                next.opening[i] = (state.opening[i] + delta).max(0.0);
                next.damage[i] = state.damage[i]
                    .max(self.damage[i].value(self.damage[i].onset + next.opening[i]));
            }
        }
        let retained = retention(next.damage);
        let coupled = if retained == [1.0, 1.0] { 1.0 } else { 0.0 };
        let denominator = 1.0 - nu * nu21 * coupled;
        let q11 = e1 * retained[0] / denominator;
        let q22 = e2 * retained[1] / denominator;
        let q12 = nu21 * q11 * coupled;
        let q66 = g * retained[0] * retained[1];
        let apply = |v: [f64; 3]| [q11 * v[0] + q12 * v[1], q12 * v[0] + q22 * v[1], q66 * v[2]];
        let trial = apply(elastic_strain);
        next.stress = trial;
        let surface = self.surface(state.normalized_work)?;
        if surface.index(trial)? > 1.0 {
            let anchor = if state.stress == [0.0; 3] {
                state.stress
            } else {
                surface.nearest_radial_intersection(state.stress)?
            };
            let normal = surface.gradient(anchor)?;
            // CRASURV's shear plastic increment is tensorial. Convert to the
            // engineering-shear coordinate used by stiffness and work here.
            let direction = [normal[0], normal[1], 2.0 * normal[2]];
            let correction = apply(direction);
            let numerator = (0..3)
                .map(|i| normal[i] * (trial[i] - anchor[i]))
                .sum::<f64>();
            let denominator = (0..3).map(|i| normal[i] * correction[i]).sum::<f64>();
            if denominator > 0.0 {
                let multiplier = numerator / denominator;
                next.stress = std::array::from_fn(|i| trial[i] - multiplier * correction[i]);
                let work = 0.5
                    * multiplier
                    * (0..3)
                        .map(|i| direction[i] * (next.stress[i] + anchor[i]))
                        .sum::<f64>();
                if !work.is_finite() {
                    return Err("unrepresentable CRASURV plastic work");
                }
                next.normalized_work += work.max(0.0) / self.reference_work;
            } else if denominator != 0.0 || !numerator.is_finite() {
                return Err("unrepresentable CRASURV plastic correction");
            }
        }
        next.work_failed = next.normalized_work >= self.failure_work;
        next.failed = state.failed
            || next.work_failed
            || (0..2).any(|i| next.damage[i] >= self.damage[i].cap);
        // Initiation follows the constitutive failure check. A newly reached
        // damage cap is therefore reported as failed on the following update.
        for i in 0..2 {
            if state.damage[i] == 0.0 {
                next.damage[i] = self.damage[i].value(next.strain[i]);
            }
        }
        self.validate_state(&next)?;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn surface(scale: f64) -> TsaiWuSurface {
        TsaiWuSurface::new(
            OrthotropicStrength {
                x_tension: 20.0 * scale,
                x_compression: 40.0 * scale,
                y_tension: 30.0 * scale,
                y_compression: 50.0 * scale,
                shear: 60.0 * scale,
            },
            0.5,
        )
        .unwrap()
    }
    #[test]
    fn original_strength_intercepts_and_interior() {
        let s = surface(1.0);
        for stress in [
            [20.0, 0.0, 0.0],
            [-40.0, 0.0, 0.0],
            [0.0, 30.0, 0.0],
            [0.0, -50.0, 0.0],
            [0.0, 0.0, 60.0],
            [0.0, 0.0, -60.0],
        ] {
            assert!((s.index(stress).unwrap() - 1.0).abs() < 1e-14);
        }
        assert_eq!(s.project([0.0; 3]).unwrap(), [0.0; 3]);
        let interior = [1.0, -2.0, 3.0];
        assert_eq!(s.project(interior).unwrap(), interior);
    }
    #[test]
    fn mixed_projection_and_units_are_consistent() {
        for stress in [
            [90.0, 20.0, 30.0],
            [-80.0, -100.0, -90.0],
            [80.0, -100.0, 50.0],
        ] {
            let projected = surface(1.0).project(stress).unwrap();
            assert!((surface(1.0).index(projected).unwrap() - 1.0).abs() < 1e-13);
            for scale in [1e-6, 1e6] {
                let scaled = surface(scale).project(stress.map(|x| x * scale)).unwrap();
                for i in 0..3 {
                    assert!((scaled[i] / scale - projected[i]).abs() < 1e-12);
                }
            }
        }
    }
    #[test]
    fn gradient_matches_finite_differences() {
        let s = surface(1.0);
        let stress = [10.0, -20.0, 30.0];
        let g = s.gradient(stress).unwrap();
        for i in 0..3 {
            let mut a = stress;
            let mut b = stress;
            a[i] += 1e-4;
            b[i] -= 1e-4;
            let fd = (s.index(a).unwrap() - s.index(b).unwrap()) / 2e-4;
            assert!((fd - g[i]).abs() < 1e-10);
        }
    }
    #[test]
    fn original_work_hardening_and_cap() {
        let law = PlasticWorkHardening::new(20.0, 200.0, 0.8, 1700.0).unwrap();
        assert_eq!(law.strength(0.0).unwrap(), 20.0);
        assert!(
            (law.strength(0.01).unwrap() - (20.0 * (1.0 + 200.0 * 0.01_f64.powf(0.8)))).abs()
                < 1e-12
        );
        assert_eq!(law.strength(1.0).unwrap(), 1700.0);
        assert_eq!(law.strength(f64::MAX).unwrap(), 1700.0);
        assert!(law.strength(-1.0).is_err());
        assert!(law.strength(f64::NAN).is_err());
        let perfect = PlasticWorkHardening::new(20.0, 0.0, 2.0, 1700.0).unwrap();
        assert_eq!(perfect.strength(f64::MAX).unwrap(), 20.0);
    }
    #[test]
    fn invalid_materials_and_inputs_are_rejected() {
        let strength = OrthotropicStrength {
            x_tension: 20.0,
            x_compression: 40.0,
            y_tension: 30.0,
            y_compression: 50.0,
            shear: 60.0,
        };
        assert!(TsaiWuSurface::new(strength, 2.0).is_err());
        assert!(
            TsaiWuSurface::new(
                OrthotropicStrength {
                    shear: 0.0,
                    ..strength
                },
                0.0
            )
            .is_err()
        );
        assert!(surface(1.0).project([f64::NAN, 0.0, 0.0]).is_err());
        assert!(PlasticWorkHardening::new(20.0, 2.0, 0.8, 10.0).is_err());
    }

    fn material(failure: f64) -> CrasurvPlaneStress {
        let hardening = PlasticWorkHardening::new(10.0, 0.2, 0.8, 100.0).unwrap();
        let damage = TensileDamage::new(0.1, 0.2, 0.999).unwrap();
        CrasurvPlaneStress::new(
            [1000.0, 500.0, 0.2, 200.0],
            [hardening; 5],
            [damage; 2],
            1.0,
            1.0,
            failure,
        )
        .unwrap()
    }
    #[test]
    fn elastic_update_is_pure_and_matches_orthotropic_compliance() {
        let m = material(100.0);
        let state = CrasurvState::default();
        // Uniaxial stress with the exact reciprocal Poisson contraction.
        let next = m.advance(&state, [0.001, -0.0002, 0.0]).unwrap();
        assert!((next.stress[0] - 1.0).abs() < 1e-14);
        assert!(next.stress[1].abs() < 1e-14);
        assert_eq!(next.normalized_work, 0.0);
        assert_eq!(state, CrasurvState::default());
        let zero = m.advance(&next, [-0.001, 0.0002, 0.0]).unwrap();
        assert!(zero.stress.iter().all(|v| v.abs() < 1e-14));
    }
    #[test]
    fn plastic_loading_accumulates_work_and_failed_stress_decays() {
        let m = material(0.001);
        let mut state = CrasurvState::default();
        for _ in 0..2000 {
            let next = m.advance(&state, [1e-4, -2e-5, 0.0]).unwrap();
            assert!(next.normalized_work >= state.normalized_work);
            state = next;
            if state.work_failed {
                break;
            }
        }
        assert!(state.work_failed && state.failed);
        let relaxed = m.advance(&state, [0.1, 0.2, 0.3]).unwrap();
        for i in 0..3 {
            assert_eq!(relaxed.stress[i], 0.8 * state.stress[i]);
        }
        assert_eq!(relaxed.normalized_work, state.normalized_work);
    }
    #[test]
    fn damaged_compression_recovers_stiffness_without_healing() {
        let m = material(100.0);
        let state = CrasurvState {
            stress: [-1.0, 0.0, 0.0],
            damage: [0.5, 0.0],
            ..Default::default()
        };
        let next = m.advance(&state, [-0.001, 0.0002, 0.0]).unwrap();
        assert!((next.stress[0] + 2.0).abs() < 1e-14);
        assert!(next.stress[1].abs() < 1e-14);
        assert_eq!(next.damage, state.damage);
        assert_eq!(next.opening, [0.0; 2]);
    }
    #[test]
    fn damage_initiation_is_delayed_and_failure_does_not_imply_work_decay() {
        let high = PlasticWorkHardening::new(1e6, 0.0, 1.0, 1e6).unwrap();
        let damage = TensileDamage::new(0.1, 0.2, 0.999).unwrap();
        let m = CrasurvPlaneStress::new(
            [100.0, 100.0, 0.0, 50.0],
            [high; 5],
            [damage; 2],
            1.0,
            1.0,
            100.0,
        )
        .unwrap();
        let first = m
            .advance(&CrasurvState::default(), [0.15, 0.0, 0.0])
            .unwrap();
        assert_eq!(first.stress[0], 15.0);
        assert!((first.damage[0] - 2.0 / 3.0).abs() < 1e-14);
        assert!(!first.failed);
        let mut state = first;
        for _ in 0..100 {
            state = m.advance(&state, [0.002, 0.0, 0.0]).unwrap();
        }
        assert!(state.failed);
        assert!(!state.work_failed);
        assert_eq!(state.damage[0], 0.999);
        let held = m.advance(&state, [0.0; 3]).unwrap();
        assert!((held.stress[0] - state.stress[0]).abs() < 1e-10);
        assert_eq!(held.normalized_work, 0.0);
    }
    #[test]
    fn invalid_update_preserves_committed_state() {
        let m = material(100.0);
        let state = CrasurvState::default();
        assert!(m.advance(&state, [f64::NAN, 0.0, 0.0]).is_err());
        assert_eq!(state, CrasurvState::default());
        let corrupt = CrasurvState {
            damage: [1.0, 0.0],
            ..state
        };
        assert!(m.advance(&corrupt, [0.0; 3]).is_err());
    }

    #[test]
    fn plastic_anchor_extends_interior_stress_to_nearest_intersection() {
        let s = surface(1.0);
        assert_eq!(s.project([10.0, 0.0, 0.0]).unwrap(), [10.0, 0.0, 0.0]);
        let anchor = s.nearest_radial_intersection([10.0, 0.0, 0.0]).unwrap();
        assert!((anchor[0] - 20.0).abs() < 1e-13);
        let near_compression = s.nearest_radial_intersection([-39.0, 0.0, 0.0]).unwrap();
        assert!((near_compression[0] + 40.0).abs() < 1e-13);
        assert!(s.nearest_radial_intersection([0.0; 3]).is_err());
    }
}
