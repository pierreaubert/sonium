//! Shared LAW2 explicit plane-stress projection for original crash shells.
//!
//! This remains QA support until independent material checks justify a public FEM API.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::plasticity::law_metals::{Law2, Law2State};
use sonium_fem::physics::solid::plasticity::update::{StressUpdate, StressUpdateModel};

#[derive(Debug)]
pub struct ExplicitShellLaw2 {
    pub(super) law: Law2,
    pub(super) projection: bool,
    pub(super) shell_rate: Option<f64>,
}
impl std::ops::Deref for ExplicitShellLaw2 {
    type Target = Law2;
    fn deref(&self) -> &Law2 {
        &self.law
    }
}
impl StressUpdateModel for ExplicitShellLaw2 {
    type State = Law2State;
    type StrainIncrement = [f64; 6];
    fn update(&self, state: &Law2State, d: &[f64; 6]) -> StressUpdate {
        self.update_with_rate(state, d, 1.)
    }
    fn update_with_rate(&self, state: &Law2State, d: &[f64; 6], dt: f64) -> StressUpdate {
        if !self.projection {
            return self.law.update_with_rate(state, d, dt);
        }
        let e = self.youngs_modulus;
        let nu = self.poisson_ratio;
        let a = e / (1. - nu * nu);
        let b = nu * a;
        let g = self.shear_modulus();
        let mut stress = state.stress;
        stress[0] += a * d[0] + b * d[1];
        stress[1] += b * d[0] + a * d[1];
        stress[2] = 0.;
        stress[3] += g * d[3];
        let q = (stress[0].powi(2) + stress[1].powi(2) - stress[0] * stress[1]
            + 3. * stress[3].powi(2))
        .sqrt();
        // The deck's unfiltered total-rate option uses the largest
        // in-plane tensor increment; transverse shear stays elastic.
        let rate = d[0].abs().max(d[1].abs()).max(0.5 * d[3].abs()) / dt;
        let rate = self.shell_rate.unwrap_or(rate);
        let yield_stress = self.flow_stress(state.equiv_plastic_strain, rate, state.temperature);
        let yielding = q > yield_stress;
        let dep = if yielding { (q - yield_stress) / e } else { 0. };
        if yielding {
            let factor = yield_stress / q;
            for i in [0, 1, 3] {
                stress[i] *= factor;
            }
        }
        // This explicit projection has no implicit Newton tangent.
        // The elastic plane-stress tangent is sufficient for the driver,
        // which sees sigma_zz = 0 at every candidate increment.
        let mut tangent = [0.; 36];
        tangent[0] = a;
        tangent[1] = b;
        tangent[6] = b;
        tangent[7] = a;
        tangent[14] = e;
        tangent[21] = g;
        StressUpdate {
            stress,
            tangent,
            delta_equiv_plastic_strain: dep,
            yielding,
        }
    }
    fn is_rate_dependent(&self) -> bool {
        true
    }
    fn commit(&self, state: &mut Law2State, update: &StressUpdate) {
        self.law.commit(state, update);
    }
}
