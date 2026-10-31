//! Time-domain viscoelastic solids with passive internal strains.
//!
//! In `StandardLinearSolid`, an elastic spring is in series with a Kelvin spring and
//! dashpot in parallel. Bulk and shear relaxation times are independent.
//! The state is Kelvin strain, so energy and dashpot dissipation can be
//! checked independently of the caller's time integrator. Components use
//! `[xx, yy, zz, xy, yz, zx]`, with engineering shear strains and tensor
//! shear stresses. Finite-rotation callers must rotate both strain and state
//! into the same corotated frame before evaluating this small-strain law.
//! [`BoltzmannSolid`] supplies constant bulk stiffness and exponential shear
//! relaxation, including the elastic and Maxwell limits.

// Rust guideline compliant 2026-02-21

use super::IsotropicMaterial;

/// Passive, constant-modulus, uncapped relaxation branch of LAW33 foam.
///
/// Normal components obey `s_dot + (E+Et)/eta_n s = E e_dot + E Et/eta_n e`.
/// Engineering shear obeys `s_dot + (E+Et)/eta_s s = E/2 gamma_dot + E Et/eta_s gamma`.
/// These distinct equations are not an isotropic
/// Boltzmann solid. Gas pressure, rate-dependent E and principal-stress caps
/// are outside this branch; callers must enforce their applicable domain.
#[derive(Clone, Copy, Debug)]
pub struct FoamRelaxation {
    instantaneous: [f64; 6],
    equilibrium: f64,
    decay: [f64; 6],
}

/// Total and relaxing elastic engineering strains for constant-modulus foam.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FoamRelaxationState {
    /// Total normal and engineering shear strains.
    pub strain: [f64; 6],
    /// Elastic strains of the relaxing branches, in the same frame.
    pub branch_strain: [f64; 6],
}

impl FoamRelaxation {
    /// Construct the passive branch from E, Et, and normal/shear viscosities.
    ///
    /// Et must not exceed E: the shear relaxation strength would otherwise
    /// be negative. A zero Et permits complete stress relaxation.
    ///
    /// # Errors
    /// Rejects nonfinite values, nonpositive E or viscosities, Et outside
    /// `[0,E]`, or overflow in derived coefficients.
    pub fn new(
        e: f64,
        et: f64,
        normal_viscosity: f64,
        shear_viscosity: f64,
    ) -> Result<Self, String> {
        if ![e, et, normal_viscosity, shear_viscosity]
            .iter()
            .all(|v| v.is_finite())
            || e <= 0.0
            || !(0.0..=e).contains(&et)
            || normal_viscosity <= 0.0
            || shear_viscosity <= 0.0
        {
            return Err("invalid passive foam relaxation parameters".into());
        }
        let equilibrium = et / (1.0 + et / e);
        let decay = std::array::from_fn(|i| {
            (e + et)
                / if i < 3 {
                    normal_viscosity
                } else {
                    shear_viscosity
                }
        });
        if !decay.iter().all(|v| v.is_finite()) {
            return Err("foam relaxation coefficient overflow".into());
        }
        Ok(Self {
            instantaneous: [e, e, e, e / 2.0, e / 2.0, e / 2.0],
            equilibrium,
            decay,
        })
    }

    /// Evaluate stress and independent spring energy and dashpot power.
    ///
    /// # Errors
    /// Rejects nonfinite state and response overflow.
    pub fn response(&self, state: &FoamRelaxationState) -> Result<RelaxationResponse, String> {
        if !state
            .strain
            .iter()
            .chain(&state.branch_strain)
            .all(|v| v.is_finite())
        {
            return Err("nonfinite foam relaxation state".into());
        }
        let branch: [f64; 6] = std::array::from_fn(|i| {
            (self.instantaneous[i] - self.equilibrium) * state.branch_strain[i]
        });
        let stress: [f64; 6] =
            std::array::from_fn(|i| self.equilibrium * state.strain[i] + branch[i]);
        let stored_energy = 0.5
            * (0..6)
                .map(|i| {
                    self.equilibrium * state.strain[i].powi(2) + branch[i] * state.branch_strain[i]
                })
                .sum::<f64>();
        let dissipation_rate = (0..6)
            .map(|i| self.decay[i] * branch[i] * state.branch_strain[i])
            .sum::<f64>();
        if !stress.iter().all(|v| v.is_finite())
            || !stored_energy.is_finite()
            || !dissipation_rate.is_finite()
        {
            return Err("foam relaxation response overflow".into());
        }
        Ok(RelaxationResponse {
            stress,
            stored_energy,
            dissipation_rate,
        })
    }

    /// Integrate the uncapped branch exactly for constant engineering strain rate.
    ///
    /// Zero time applies an instantaneous strain jump. No state is mutated.
    ///
    /// # Errors
    /// Rejects invalid state, increments, timestep, or nonfinite results.
    pub fn advance(
        &self,
        state: &FoamRelaxationState,
        increment: [f64; 6],
        dt: f64,
    ) -> Result<FoamRelaxationState, String> {
        self.response(state)?;
        if !dt.is_finite() || dt < 0.0 || !increment.iter().all(|v| v.is_finite()) {
            return Err("invalid foam relaxation step".into());
        }
        let next = FoamRelaxationState {
            strain: std::array::from_fn(|i| state.strain[i] + increment[i]),
            branch_strain: std::array::from_fn(|i| {
                let x = self.decay[i] * dt;
                let gain = if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
                (-x).exp() * state.branch_strain[i] + gain * increment[i]
            }),
        };
        self.response(&next)?;
        Ok(next)
    }
}

/// Elastic spring in series with an isotropic Kelvin element.
#[derive(Clone, Copy, Debug)]
pub struct StandardLinearSolid {
    /// Instantaneous elastic spring constants.
    pub instantaneous: IsotropicMaterial,
    /// Elastic spring constants inside the Kelvin element.
    pub kelvin: IsotropicMaterial,
    /// Positive shear viscosity eta, in stress times time.
    pub shear_viscosity: f64,
    /// Positive bulk viscosity zeta, in stress times time.
    ///
    /// For a dashpot written as `lambda_v tr(D) I + 2 eta D`, use
    /// `zeta = lambda_v + 2 eta / 3`.
    pub bulk_viscosity: f64,
}

/// Kelvin-element strain in the common corotated engineering-strain frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct KelvinState {
    /// Normal and engineering shear strains of the parallel spring/dashpot.
    pub strain: [f64; 6],
}

/// Stress, internal-state derivative, and independent thermodynamic checks.
#[derive(Clone, Copy, Debug)]
pub struct ViscoelasticResponse {
    /// Tensile-positive Cauchy stress, with tensor shear components.
    pub stress: [f64; 6],
    /// Derivative of the Kelvin engineering strain; integrate to advance state.
    pub kelvin_rate: [f64; 6],
    /// Recoverable energy in both elastic springs, per unit reference volume.
    pub stored_energy: f64,
    /// Nonnegative dashpot power density.
    pub dissipation_rate: f64,
}

/// Plane-stress response and its compatible full three-dimensional strain.
#[derive(Clone, Copy, Debug)]
pub struct PlaneStressResponse {
    /// Full engineering strain, including solved transverse components.
    pub strain: [f64; 6],
    /// Constitutive response; `zz`, `yz`, and `zx` stresses are exactly zero.
    pub response: ViscoelasticResponse,
}

fn elastic(material: IsotropicMaterial, strain: [f64; 6]) -> [f64; 6] {
    let g = material.mu();
    let mean = material.bulk_modulus() * strain[..3].iter().sum::<f64>();
    let trace_third = strain[..3].iter().sum::<f64>() / 3.0;
    std::array::from_fn(|i| {
        if i < 3 {
            mean + 2.0 * g * (strain[i] - trace_third)
        } else {
            g * strain[i]
        }
    })
}
fn work(stress: [f64; 6], strain: [f64; 6]) -> f64 {
    stress.iter().zip(strain).map(|(s, e)| s * e).sum()
}

/// Constant bulk stiffness with one exponentially relaxing shear branch.
///
/// The shear relaxation function is `G(t) = G_inf + (G_0-G_inf) exp(-beta*t)`.
/// This is the air-free Boltzmann solid used by the LAW34 miniqa bricks.
/// No finite-strain measure, objective rotation, or gas pressure is implied.
#[derive(Clone, Copy, Debug)]
pub struct BoltzmannSolid {
    bulk: f64,
    instantaneous_shear: f64,
    relaxed_shear: f64,
    decay_rate: f64,
}

/// Total strain and elastic strain in the relaxing Maxwell branch.
///
/// Both arrays use engineering shear. The branch strain must be deviatoric.
/// Rotate both tensors together when changing the constitutive frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoltzmannState {
    /// Total normal and engineering shear strains.
    pub strain: [f64; 6],
    /// Deviatoric elastic engineering strain in the Maxwell branch.
    pub branch_strain: [f64; 6],
}

/// Relaxation stress and independent stored-energy and dissipation densities.
#[derive(Clone, Copy, Debug)]
pub struct RelaxationResponse {
    /// Tensile-positive stress in `[xx, yy, zz, xy, yz, zx]` order.
    pub stress: [f64; 6],
    /// Recoverable energy per unit reference volume.
    pub stored_energy: f64,
    /// Nonnegative instantaneous dashpot power per unit reference volume.
    pub dissipation_rate: f64,
}

fn deviatoric_strain(strain: [f64; 6]) -> [f64; 6] {
    let mean = strain[..3].iter().sum::<f64>() / 3.0;
    std::array::from_fn(|i| strain[i] - if i < 3 { mean } else { 0.0 })
}

impl BoltzmannSolid {
    /// Construct a passive material from bulk modulus, shear moduli, and decay rate.
    ///
    /// `relaxed_shear=0` gives the Maxwell limit; equal shear moduli or zero
    /// decay rate give an elastic solid.
    ///
    /// # Errors
    /// Rejects nonfinite parameters, nonpositive bulk/instantaneous shear,
    /// negative decay rate, or relaxed shear outside `[0, instantaneous_shear]`.
    pub fn new(
        bulk: f64,
        instantaneous_shear: f64,
        relaxed_shear: f64,
        decay_rate: f64,
    ) -> Result<Self, String> {
        if ![bulk, instantaneous_shear, relaxed_shear, decay_rate]
            .iter()
            .all(|v| v.is_finite())
            || bulk <= 0.0
            || instantaneous_shear <= 0.0
            || decay_rate < 0.0
            || !(0.0..=instantaneous_shear).contains(&relaxed_shear)
        {
            return Err("invalid Boltzmann solid parameters".into());
        }
        Ok(Self {
            bulk,
            instantaneous_shear,
            relaxed_shear,
            decay_rate,
        })
    }

    /// Evaluate stress, stored energy, and instantaneous dissipation without mutation.
    ///
    /// # Errors
    /// Rejects nonfinite state, nondeviatoric branch strain, and overflow.
    pub fn response(&self, state: &BoltzmannState) -> Result<RelaxationResponse, String> {
        if !state
            .strain
            .iter()
            .chain(&state.branch_strain)
            .all(|v| v.is_finite())
        {
            return Err("nonfinite Boltzmann state".into());
        }
        let branch_trace = state.branch_strain[..3].iter().sum::<f64>();
        let branch_scale = state
            .branch_strain
            .iter()
            .map(|v| v.abs())
            .fold(1.0, f64::max);
        if branch_trace.abs() > 64.0 * f64::EPSILON * branch_scale {
            return Err("Boltzmann branch strain must be deviatoric".into());
        }
        let dev = deviatoric_strain(state.strain);
        let trace = state.strain[..3].iter().sum::<f64>();
        let branch_modulus = self.instantaneous_shear - self.relaxed_shear;
        let branch_stress: [f64; 6] = std::array::from_fn(|i| {
            branch_modulus * state.branch_strain[i] * if i < 3 { 2.0 } else { 1.0 }
        });
        let equilibrium: [f64; 6] =
            std::array::from_fn(|i| self.relaxed_shear * dev[i] * if i < 3 { 2.0 } else { 1.0 });
        let stress = std::array::from_fn(|i| {
            equilibrium[i] + branch_stress[i] + if i < 3 { self.bulk * trace } else { 0.0 }
        });
        let branch_energy = 0.5 * work(branch_stress, state.branch_strain);
        let stored_energy =
            0.5 * self.bulk * trace * trace + 0.5 * work(equilibrium, dev) + branch_energy;
        let dissipation_rate = self.decay_rate * (2.0 * branch_energy);
        if !stress.iter().all(|v| v.is_finite())
            || !stored_energy.is_finite()
            || !dissipation_rate.is_finite()
        {
            return Err("Boltzmann response overflow".into());
        }
        Ok(RelaxationResponse {
            stress,
            stored_energy,
            dissipation_rate,
        })
    }

    /// Integrate exactly over a constant engineering-strain-rate step.
    ///
    /// Returns a new state; rejected updates never mutate the supplied state.
    /// A zero timestep applies an instantaneous strain jump. Finite rotations
    /// must be handled by the caller in a common constitutive frame.
    ///
    /// # Errors
    /// Rejects invalid state, nonfinite increments, negative/nonfinite timestep,
    /// or nonfinite output.
    pub fn advance(
        &self,
        state: &BoltzmannState,
        increment: [f64; 6],
        dt: f64,
    ) -> Result<BoltzmannState, String> {
        self.response(state)?;
        if !dt.is_finite() || dt < 0.0 || !increment.iter().all(|v| v.is_finite()) {
            return Err("invalid Boltzmann step".into());
        }
        let x = self.decay_rate * dt;
        let decay = (-x).exp();
        // exp_m1 preserves the instantaneous limit without cancellation.
        let gain = if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
        let dev = deviatoric_strain(increment);
        let next = BoltzmannState {
            strain: std::array::from_fn(|i| state.strain[i] + increment[i]),
            branch_strain: deviatoric_strain(std::array::from_fn(|i| {
                decay * state.branch_strain[i] + gain * dev[i]
            })),
        };
        self.response(&next)?;
        Ok(next)
    }
}

impl StandardLinearSolid {
    fn validate(&self, state: &KelvinState, strain: &[f64]) -> Result<(), String> {
        for material in [self.instantaneous, self.kelvin] {
            if !material.youngs_modulus.is_finite()
                || material.youngs_modulus <= 0.0
                || !material.poisson_ratio.is_finite()
                || material.poisson_ratio <= -1.0
                || material.poisson_ratio >= 0.5
            {
                return Err("invalid standard-linear-solid elastic constants".into());
            }
        }
        if [self.shear_viscosity, self.bulk_viscosity]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
            || !state.strain.iter().chain(strain).all(|v| v.is_finite())
        {
            return Err("invalid standard-linear-solid viscosity or strain".into());
        }
        Ok(())
    }

    fn evaluate(
        &self,
        state: &KelvinState,
        strain: [f64; 6],
        stress: [f64; 6],
    ) -> Result<ViscoelasticResponse, String> {
        let kelvin_stress = elastic(self.kelvin, state.strain);
        let dashpot: [f64; 6] = std::array::from_fn(|i| stress[i] - kelvin_stress[i]);
        let mean = dashpot[..3].iter().sum::<f64>() / 3.0;
        let kelvin_rate = std::array::from_fn(|i| {
            if i < 3 {
                (dashpot[i] - mean) / (2.0 * self.shear_viscosity)
                    + mean / (3.0 * self.bulk_viscosity)
            } else {
                dashpot[i] / self.shear_viscosity
            }
        });
        let spring_strain = std::array::from_fn(|i| strain[i] - state.strain[i]);
        let stored_energy = 0.5 * (work(stress, spring_strain) + work(kelvin_stress, state.strain));
        let dissipation_rate = work(dashpot, kelvin_rate);
        if !stress.iter().chain(&kelvin_rate).all(|x| x.is_finite())
            || !stored_energy.is_finite()
            || !dissipation_rate.is_finite()
            || stored_energy < 0.0
            || dissipation_rate < 0.0
        {
            return Err("nonfinite or nonpassive standard-linear-solid response".into());
        }
        Ok(ViscoelasticResponse {
            stress,
            kelvin_rate,
            stored_energy,
            dissipation_rate,
        })
    }

    /// Evaluate full three-dimensional stress and Kelvin-state rate.
    ///
    /// No time step is taken and the supplied state is never mutated.
    ///
    /// # Errors
    /// Returns an error for invalid material constants, nonfinite strains,
    /// overflow, or a nonpassive numerical response.
    pub fn response(
        &self,
        state: &KelvinState,
        strain: [f64; 6],
    ) -> Result<ViscoelasticResponse, String> {
        self.validate(state, &strain)?;
        let spring_strain = std::array::from_fn(|i| strain[i] - state.strain[i]);
        self.evaluate(state, strain, elastic(self.instantaneous, spring_strain))
    }

    /// Eliminate transverse strain under instantaneous plane stress.
    ///
    /// Input order is `[xx, yy, engineering_xy]`. The Kelvin state retains
    /// all six components: transverse viscous strain continues to evolve
    /// even though transverse total stress vanishes. Integrate the returned
    /// `kelvin_rate` with the mechanical degrees of freedom.
    ///
    /// # Errors
    /// Returns the same validation and arithmetic errors as [`Self::response`].
    pub fn plane_stress_response(
        &self,
        state: &KelvinState,
        in_plane: [f64; 3],
    ) -> Result<PlaneStressResponse, String> {
        self.validate(state, &in_plane)?;
        let nu = self.instantaneous.poisson_ratio;
        let ex = in_plane[0] - state.strain[0];
        let ey = in_plane[1] - state.strain[1];
        let strain = [
            in_plane[0],
            in_plane[1],
            state.strain[2] - nu / (1.0 - nu) * (ex + ey),
            in_plane[2],
            state.strain[4],
            state.strain[5],
        ];
        let scale = self.instantaneous.youngs_modulus / (1.0 - nu * nu);
        let stress = [
            scale * (ex + nu * ey),
            scale * (ey + nu * ex),
            0.0,
            self.instantaneous.mu() * (in_plane[2] - state.strain[3]),
            0.0,
            0.0,
        ];
        Ok(PlaneStressResponse {
            strain,
            response: self.evaluate(state, strain, stress)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn foam_relaxation_retains_distinct_normal_and_shear_odes() {
        let law = FoamRelaxation::new(200.0, 2.0, 0.2, 0.1).unwrap();
        let jump = law
            .advance(&FoamRelaxationState::default(), [0.01; 6], 0.0)
            .unwrap();
        assert_eq!(
            law.response(&jump).unwrap().stress,
            [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]
        );
        let held = law.advance(&jump, [0.0; 6], 0.001).unwrap();
        let response = law.response(&held).unwrap();
        let equilibrium = 400.0 / 202.0;
        for i in 0..6 {
            let (instantaneous, decay) = if i < 3 {
                (200.0, 1010.0)
            } else {
                (100.0, 2020.0)
            };
            let expected =
                0.01 * (equilibrium + (instantaneous - equilibrium) * (-decay * 0.001_f64).exp());
            assert!((response.stress[i] - expected).abs() < 1e-14);
        }
        assert!(response.stored_energy < law.response(&jump).unwrap().stored_energy);
        assert!(response.dissipation_rate > 0.0);
    }

    #[test]
    fn foam_relaxation_constant_rate_subdivision_and_power_balance() {
        let law = FoamRelaxation::new(200.0, 2.0, 0.2, 0.1).unwrap();
        let rate = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let whole = law
            .advance(
                &FoamRelaxationState::default(),
                rate.map(|v| v * 0.002),
                0.002,
            )
            .unwrap();
        let mut split = FoamRelaxationState::default();
        for _ in 0..100 {
            split = law
                .advance(&split, rate.map(|v| v * 0.00002), 0.00002)
                .unwrap();
        }
        let response = law.response(&whole).unwrap();
        let other = law.response(&split).unwrap();
        for i in 0..6 {
            assert!((response.stress[i] - other.stress[i]).abs() < 1e-14);
        }
        let energy = |h: f64| {
            law.response(&FoamRelaxationState {
                strain: std::array::from_fn(|i| whole.strain[i] + h * rate[i]),
                branch_strain: std::array::from_fn(|i| {
                    whole.branch_strain[i] + h * (rate[i] - law.decay[i] * whole.branch_strain[i])
                }),
            })
            .unwrap()
            .stored_energy
        };
        let energy_rate = (energy(1e-8) - energy(-1e-8)) / 2e-8;
        assert!(
            (work(response.stress, rate) - energy_rate - response.dissipation_rate).abs() < 1e-10
        );
    }

    #[test]
    fn foam_relaxation_checks_passivity_and_invalid_steps() {
        assert!(FoamRelaxation::new(200.0, 201.0, 0.2, 0.1).is_err());
        assert!(FoamRelaxation::new(200.0, 2.0, 0.0, 0.1).is_err());
        assert!(FoamRelaxation::new(f64::NAN, 2.0, 0.2, 0.1).is_err());
        let law = FoamRelaxation::new(200.0, 0.0, 0.2, 0.1).unwrap();
        let state = FoamRelaxationState::default();
        assert!(law.advance(&state, [0.0; 6], -1.0).is_err());
        assert!(law.advance(&state, [f64::NAN; 6], 1.0).is_err());
        let jump = law.advance(&state, [0.01; 6], 0.0).unwrap();
        let held = law.advance(&jump, [0.0; 6], 10.0).unwrap();
        assert_eq!(law.response(&held).unwrap().stress, [0.0; 6]);
        assert_eq!(state, FoamRelaxationState::default());
    }

    #[test]
    fn boltzmann_step_strain_relaxes_to_long_term_shear() {
        let law = BoltzmannSolid::new(66.6666667, 100.0, 1.0, 1000.0).unwrap();
        let strain = [0.0, 0.0, 0.0, 0.02, 0.0, 0.0];
        let jump = law
            .advance(&BoltzmannState::default(), strain, 0.0)
            .unwrap();
        assert_eq!(law.response(&jump).unwrap().stress[3], 2.0);
        let held = law.advance(&jump, [0.0; 6], 0.003).unwrap();
        let r = law.response(&held).unwrap();
        assert!((r.stress[3] - 0.02 * (1.0 + 99.0 * (-3.0_f64).exp())).abs() < 1e-14);
        assert!(r.stored_energy < law.response(&jump).unwrap().stored_energy);
        assert!(r.dissipation_rate > 0.0);
    }

    #[test]
    fn boltzmann_constant_rate_is_invariant_under_subdivision() {
        let law = BoltzmannSolid::new(70.0, 100.0, 1.0, 1000.0).unwrap();
        let inc = [0.02, -0.03, 0.04, 0.06, -0.07, 0.08];
        let whole = law.advance(&BoltzmannState::default(), inc, 0.002).unwrap();
        let mut split = BoltzmannState::default();
        for _ in 0..100 {
            split = law
                .advance(&split, inc.map(|v| v / 100.0), 0.00002)
                .unwrap();
        }
        let a = law.response(&whole).unwrap();
        let b = law.response(&split).unwrap();
        for i in 0..6 {
            assert!((a.stress[i] - b.stress[i]).abs() < 1e-12);
        }
        let expected_shear = 0.06 * (1.0 + 99.0 * (1.0 - (-2.0_f64).exp()) / 2.0);
        assert!((a.stress[3] - expected_shear).abs() < 1e-14);
    }

    #[test]
    fn boltzmann_bulk_does_not_relax_and_elastic_limits_are_exact() {
        let law = BoltzmannSolid::new(70.0, 100.0, 0.0, 1000.0).unwrap();
        let s = law
            .advance(
                &BoltzmannState::default(),
                [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
                1.0,
            )
            .unwrap();
        let held = law.advance(&s, [0.0; 6], 100.0).unwrap();
        let r = law.response(&held).unwrap();
        assert_eq!(r.stress, [2.1, 2.1, 2.1, 0.0, 0.0, 0.0]);
        assert_eq!(r.dissipation_rate, 0.0);
        for (relaxed, beta) in [(100.0, 1000.0), (1.0, 0.0)] {
            let law = BoltzmannSolid::new(70.0, 100.0, relaxed, beta).unwrap();
            let s = law
                .advance(
                    &BoltzmannState::default(),
                    [0.0, 0.0, 0.0, 0.02, 0.0, 0.0],
                    5.0,
                )
                .unwrap();
            assert_eq!(law.response(&s).unwrap().stress[3], 2.0);
            assert_eq!(law.response(&s).unwrap().dissipation_rate, 0.0);
        }
    }

    #[test]
    fn boltzmann_mechanical_power_matches_energy_rate_and_dissipation() {
        let law = BoltzmannSolid::new(70.0, 100.0, 10.0, 4.0).unwrap();
        let state = BoltzmannState {
            strain: [0.02, -0.03, 0.04, 0.06, -0.07, 0.08],
            branch_strain: [0.01, -0.03, 0.02, -0.01, 0.02, 0.03],
        };
        let rate = [0.3, -0.1, 0.2, 0.5, -0.4, 0.2];
        let dev_rate = deviatoric_strain(rate);
        let r = law.response(&state).unwrap();
        let energy = |h: f64| {
            let state = BoltzmannState {
                strain: std::array::from_fn(|i| state.strain[i] + h * rate[i]),
                branch_strain: std::array::from_fn(|i| {
                    state.branch_strain[i] + h * (dev_rate[i] - 4.0 * state.branch_strain[i])
                }),
            };
            law.response(&state).unwrap().stored_energy
        };
        let derivative = (energy(1e-6) - energy(-1e-6)) / 2e-6;
        assert!((work(r.stress, rate) - derivative - r.dissipation_rate).abs() < 1e-9);
    }

    #[test]
    fn boltzmann_rejects_invalid_data_and_preserves_tiny_step_limit() {
        for parameters in [
            [0.0, 100.0, 1.0, 1.0],
            [70.0, 100.0, 101.0, 1.0],
            [70.0, 100.0, 1.0, -1.0],
            [70.0, f64::NAN, 1.0, 1.0],
        ] {
            assert!(
                BoltzmannSolid::new(parameters[0], parameters[1], parameters[2], parameters[3])
                    .is_err()
            );
        }
        let law = BoltzmannSolid::new(70.0, 100.0, 1.0, 1000.0).unwrap();
        let state = BoltzmannState::default();
        assert!(law.advance(&state, [f64::NAN; 6], 1.0).is_err());
        assert!(law.advance(&state, [0.0; 6], -1.0).is_err());
        assert!(
            law.response(&BoltzmannState {
                branch_strain: [1.0; 6],
                ..state
            })
            .is_err()
        );
        let tiny = law
            .advance(&state, [0.0, 0.0, 0.0, 0.02, 0.0, 0.0], 1e-30)
            .unwrap();
        assert_eq!(law.response(&tiny).unwrap().stress[3], 2.0);
        assert_eq!(state, BoltzmannState::default());
    }

    fn material() -> StandardLinearSolid {
        StandardLinearSolid {
            instantaneous: IsotropicMaterial::new(50e9, 0.3),
            kelvin: IsotropicMaterial::new(20e9, 0.3),
            shear_viscosity: 80000.0,
            bulk_viscosity: 2.0 * 80000.0 / 3.0,
        }
    }
    fn integrate(law: StandardLinearSolid, strain: [f64; 6], time: f64) -> KelvinState {
        let mut state = KelvinState::default();
        let dt = time / 1000.0;
        for _ in 0..1000 {
            let rate = |s: KelvinState| law.response(&s, strain).unwrap().kelvin_rate;
            let stage = |k: [f64; 6], scale: f64| KelvinState {
                strain: std::array::from_fn(|i| state.strain[i] + scale * dt * k[i]),
            };
            let a = rate(state);
            let b = rate(stage(a, 0.5));
            let c = rate(stage(b, 0.5));
            let d = rate(stage(c, 1.0));
            for i in 0..6 {
                state.strain[i] += dt / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]);
            }
        }
        state
    }
    #[test]
    fn shear_relaxation_matches_series_kelvin_closed_form() {
        let law = material();
        let g0 = law.instantaneous.mu();
        let g1 = law.kelvin.mu();
        let tau = law.shear_viscosity / (g0 + g1);
        let strain = [0.0, 0.0, 0.0, 0.01, 0.0, 0.0];
        let state = integrate(law, strain, 5.0 * tau);
        let response = law.response(&state, strain).unwrap();
        let relaxed = g0 * g1 / (g0 + g1);
        let expected = 0.01 * (relaxed + (g0 - relaxed) * (-5.0_f64).exp());
        assert!((response.stress[3] / expected - 1.0).abs() < 1e-10);
        assert!(response.dissipation_rate > 0.0);
    }
    #[test]
    fn bulk_relaxation_has_an_independent_time_constant() {
        let law = material();
        let k0 = law.instantaneous.bulk_modulus();
        let k1 = law.kelvin.bulk_modulus();
        let tau = law.bulk_viscosity / (k0 + k1);
        let strain = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0];
        let state = integrate(law, strain, 3.0 * tau);
        let response = law.response(&state, strain).unwrap();
        let relaxed = k0 * k1 / (k0 + k1);
        let expected = 0.03 * (relaxed + (k0 - relaxed) * (-3.0_f64).exp());
        assert!((response.stress[0] / expected - 1.0).abs() < 1e-10);
        assert_eq!(response.stress[0], response.stress[1]);
        assert!(tau < law.shear_viscosity / (law.instantaneous.mu() + law.kelvin.mu()));
    }
    #[test]
    fn plane_stress_elimination_retains_transverse_kelvin_flow() {
        let law = material();
        let state = KelvinState {
            strain: [0.001, -0.002, 0.003, 0.004, 0.005, 0.006],
        };
        let plane = law
            .plane_stress_response(&state, [0.01, -0.004, 0.003])
            .unwrap();
        let full = law.response(&state, plane.strain).unwrap();
        for (a, b) in full.stress.iter().zip(plane.response.stress) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(plane.response.stress[2], 0.0);
        assert_eq!(plane.response.stress[4], 0.0);
        assert_eq!(plane.response.stress[5], 0.0);
        assert!(plane.response.kelvin_rate[2].abs() > 1.0);
        assert!(plane.response.kelvin_rate[4].abs() > 1.0);
    }
    #[test]
    fn mechanical_power_equals_stored_energy_rate_plus_dissipation() {
        let law = StandardLinearSolid {
            instantaneous: IsotropicMaterial::new(50.0, 0.3),
            kelvin: IsotropicMaterial::new(20.0, 0.2),
            shear_viscosity: 8.0,
            bulk_viscosity: 5.0,
        };
        let state = KelvinState {
            strain: [0.01, -0.02, 0.03, 0.04, -0.05, 0.06],
        };
        let strain = [0.02, 0.01, -0.02, 0.03, 0.01, 0.05];
        let strain_rate = [0.3, -0.1, 0.2, 0.5, -0.4, 0.2];
        let response = law.response(&state, strain).unwrap();
        let h = 1e-6;
        let energy = |sign: f64| {
            let state = KelvinState {
                strain: std::array::from_fn(|i| {
                    state.strain[i] + sign * h * response.kelvin_rate[i]
                }),
            };
            let strain = std::array::from_fn(|i| strain[i] + sign * h * strain_rate[i]);
            law.response(&state, strain).unwrap().stored_energy
        };
        let derivative = (energy(1.0) - energy(-1.0)) / (2.0 * h);
        assert!(
            (work(response.stress, strain_rate) - derivative - response.dissipation_rate).abs()
                < 1e-9
        );
    }
    #[test]
    fn invalid_parameters_and_nonfinite_states_are_rejected() {
        let mut law = material();
        law.bulk_viscosity = 0.0;
        assert!(law.response(&KelvinState::default(), [0.0; 6]).is_err());
        let law = material();
        assert!(
            law.response(
                &KelvinState {
                    strain: [f64::NAN; 6]
                },
                [0.0; 6]
            )
            .is_err()
        );
        assert!(
            law.plane_stress_response(&KelvinState::default(), [f64::INFINITY; 3])
                .is_err()
        );
    }
}
