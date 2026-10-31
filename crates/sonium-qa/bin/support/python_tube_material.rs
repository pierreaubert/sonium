//! Original tube LAW2 shell stress update with filtered whole-shell strain rate.
//!
//! Uses the three plane-stress corrections selected by IPLAS=1. The accepted
//! third iterate, frozen hardening slope, and thickness correction follow the
//! original M2CPLR/SIGEPS02C contract. ORTHSTRAIN damage remains a separate state.

// Rust guideline compliant 2026-02-21
use super::Model;
use sonium_fem::physics::solid::plasticity::law_metals::{Law2, Law2Flow, MaxRateEffect};

#[derive(Debug)]
pub struct Material {
    law: Law2,
}
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct State {
    /// Undamaged in-plane stress XX, YY, XY.
    pub stress: [f64; 3],
    pub plastic_strain: f64,
    pub filtered_rate: f64,
    pub strain: [f64; 3],
}
#[derive(Debug, serde::Serialize)]
pub struct Update {
    pub thickness_increment: f64,
    pub plastic_increment: f64,
    pub yield_stress: f64,
    /// Original ETSE: one for elastic response, H/(H+E) during yielding.
    pub tangent_factor: f64,
    pub work_density: f64,
}
/// Whole-shell strain rate, including the original thickness-integrated bending measure.
///
/// # Errors
/// Rejects nonfinite kinematics and nonpositive thickness.
pub fn shell_rate(membrane: [f64; 3], curvature: [f64; 3], thickness: f64) -> Result<f64, String> {
    if !thickness.is_finite()
        || thickness <= 0.
        || membrane.iter().chain(&curvature).any(|x| !x.is_finite())
    {
        return Err("invalid shell rate kinematics".into());
    }
    let norm = |s: [f64; 3]| s[0] * s[0] + s[1] * s[1] + s[0] * s[1] + 0.25 * s[2] * s[2];
    let rate = (4. / 3. * norm(membrane) + thickness.powi(2) / 9. * norm(curvature)).sqrt();
    if !rate.is_finite() {
        return Err("nonfinite shell rate".into());
    }
    Ok(rate)
}
impl Material {
    /// Constructs the hash-admitted tube's processed steel parameters.
    ///
    /// # Errors
    /// Rejects unexpected material or property cards.
    pub fn original(model: &Model) -> Result<Self, String> {
        let rows = &model.cards["/MAT/PLAS_JOHNS/1"];
        let values = rows
            .iter()
            .skip(1)
            .map(|r| {
                r.split_whitespace()
                    .map(super::number::<f64>)
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        if values
            != [
                vec![7.8e-9, 0.],
                vec![210000., 0.3, 0.],
                vec![400., 600., 0.5, 0., 0.],
                vec![0.001, 1e-6, 0., 1., 10000., 0.],
                vec![0., 0., 0., 0.],
            ]
        {
            return Err("unsupported original LAW2 material".into());
        }
        // Starter defaults: ICC=1, m=1, Tmelt=1e20, Tref=298,
        // stress/plastic-strain caps=1e20, isotropic hardening, VP=2.
        Ok(Self {
            law: Law2::new(
                210000.,
                0.3,
                Law2Flow::JohnsonCook {
                    a: 400.,
                    b: 600.,
                    n: 0.5,
                    c: 0.001,
                },
                1e-6,
                1.,
                1e20,
                298.,
                0.,
                1e20,
                MaxRateEffect::Scaled,
                1e20,
                0.,
                10000.,
            ),
        })
    }
    /// Advances one layer using the shared shell rate and local strain increment.
    ///
    /// # Errors
    /// Rejects invalid states or nonfinite iterates without committing a partial update.
    pub fn update(
        &self,
        state: &mut State,
        increment: [f64; 3],
        rate: f64,
        dt: f64,
    ) -> Result<Update, String> {
        self.update_with_activity(state, increment, rate, dt, true)
    }
    /// Updates a point with the original active/inactive plasticity switch.
    ///
    /// Inactive points still evaluate the filtered yield stress and ETSE=1;
    /// their forces and stored stresses are cleared by section failure handling.
    ///
    /// # Errors
    /// Rejects invalid state, kinematics, or nonfinite constitutive results.
    pub fn update_with_activity(
        &self,
        state: &mut State,
        increment: [f64; 3],
        rate: f64,
        dt: f64,
        active: bool,
    ) -> Result<Update, String> {
        if !dt.is_finite()
            || dt <= 0.
            || !rate.is_finite()
            || rate < 0.
            || !state.plastic_strain.is_finite()
            || state.plastic_strain < 0.
            || !state.filtered_rate.is_finite()
            || state.filtered_rate < 0.
            || increment
                .iter()
                .chain(&state.stress)
                .chain(&state.strain)
                .any(|v| !v.is_finite())
        {
            return Err("invalid LAW2 shell update".into());
        }
        let mut next = state.clone();
        let e = self.law.youngs_modulus;
        let nu = self.law.poisson_ratio;
        let g = self.law.shear_modulus();
        let alpha = (std::f64::consts::TAU * self.law.fcut * dt).min(1.);
        next.filtered_rate = alpha * rate + (1. - alpha) * state.filtered_rate;
        let flow = |ep| self.law.flow_stress(ep, next.filtered_rate, 298.);
        let yield_stress = flow(state.plastic_strain);
        let a11 = e / (1. - nu * nu);
        let a12 = nu * a11;
        let trial = [
            state.stress[0] + a11 * increment[0] + a12 * increment[1],
            state.stress[1] + a12 * increment[0] + a11 * increment[1],
            state.stress[2] + g * increment[2],
        ];
        let sum = trial[0] + trial[1];
        let difference = trial[0] - trial[1];
        let a = 0.25 * sum * sum;
        let b = 0.75 * difference * difference + 3. * trial[2] * trial[2];
        let equivalent = (a + b).sqrt();
        let mut plastic_increment = 0.;
        let mut tangent_factor = 1.;
        let mut thickness_plastic = 0.;
        next.stress = trial;
        if active && equivalent > yield_stress {
            // M2CPLR freezes the old hardening derivative with a 1e-7
            // regularizer, then commits the input of its third Newton step.
            let rated_b = 600. * self.law.flow_stress(0., next.filtered_rate, 298.) / 400.;
            let h = 0.5 * rated_b / (state.plastic_strain + 1e-7).sqrt();
            tangent_factor = h / (h + e);
            let nu1 = 1. / (1. - nu);
            let nu2 = 1. / (1. + nu);
            let mut proposal = (equivalent - yield_stress) / (3. * g + h);
            let (mut p, mut q, mut dr) = (1., 1., 0.);
            for _ in 0..3 {
                plastic_increment = proposal;
                let y = flow(state.plastic_strain + plastic_increment);
                dr = 0.5 * e * plastic_increment / y;
                p = 1. / (1. + dr * nu1);
                q = 1. / (1. + 3. * dr * nu2);
                let residual = a * p * p + b * q * q - y * y;
                let derivative =
                    -(a * nu1 * p.powi(3) + 3. * b * nu2 * q.powi(3)) * (e - dr * 2. * h) / y
                        - 2. * h * y;
                if !derivative.is_finite() || derivative == 0. {
                    return Err("invalid shell plastic derivative".into());
                }
                proposal = if plastic_increment > 0. {
                    (plastic_increment - residual / derivative).max(0.)
                } else {
                    0.
                };
            }
            next.stress = [
                0.5 * (sum * p + difference * q),
                0.5 * (sum * p - difference * q),
                trial[2] * q,
            ];
            thickness_plastic = dr * sum * p / e;
            next.plastic_strain += plastic_increment;
        }
        let thickness_increment =
            (-nu * (increment[0] + increment[1]) - (1. - 2. * nu) * thickness_plastic) / (1. - nu);
        let work_density = (0..3)
            .map(|i| 0.5 * (state.stress[i] + next.stress[i]) * increment[i])
            .sum();
        for (s, ds) in next.strain.iter_mut().zip(increment) {
            *s += ds;
        }
        if next
            .stress
            .iter()
            .chain(&next.strain)
            .any(|v| !v.is_finite())
            || ![
                next.plastic_strain,
                next.filtered_rate,
                thickness_increment,
                work_density,
                yield_stress,
            ]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err("nonfinite LAW2 result".into());
        }
        *state = next;
        Ok(Update {
            thickness_increment,
            plastic_increment,
            yield_stress,
            tangent_factor,
            work_density,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn material() -> Material {
        Material::original(&Model::original().unwrap()).unwrap()
    }
    #[test]
    fn stabilization_tangent_uses_frozen_old_hardening_and_resets_on_unload() {
        let m = material();
        let mut state = State {
            plastic_strain: 0.01,
            ..State::default()
        };
        let r = m.update(&mut state, [0.01, 0., 0.], 0., 1e-7).unwrap();
        let h = 300. / (0.01_f64 + 1e-7).sqrt();
        assert!((r.tangent_factor - h / (h + 210000.)).abs() < 1e-14);
        assert!((r.yield_stress - 460.).abs() < 1e-12);
        let unload = [
            -(state.stress[0] - 0.3 * state.stress[1]) / 210000.,
            -(state.stress[1] - 0.3 * state.stress[0]) / 210000.,
            -state.stress[2] / (210000. / 2.6),
        ];
        let r = m.update(&mut state, unload, 0., 1e-7).unwrap();
        assert_eq!(r.tangent_factor, 1.);
    }
    #[test]
    fn elastic_plane_stress_and_poisson_thickness() {
        let m = material();
        let mut s = State::default();
        let de = [1e-5, -3e-6, 2e-5];
        let r = m.update(&mut s, de, 0., 1e-7).unwrap();
        assert!((s.stress[0] - 2.1).abs() < 1e-14);
        assert!(s.stress[1].abs() < 1e-14);
        assert!((s.stress[2] - 210000. / 2.6 * 2e-5).abs() < 1e-14);
        assert!((r.thickness_increment + 3e-6).abs() < 1e-18);
        assert_eq!(r.plastic_increment, 0.);
        assert!((r.work_density - 0.5 * (s.stress[0] * de[0] + s.stress[2] * de[2])).abs() < 1e-18);
    }
    #[test]
    fn shared_shell_rate_includes_bending_and_tensor_shear() {
        assert!((shell_rate([0., 0., 6.], [0.; 3], 3.).unwrap() - 12_f64.sqrt()).abs() < 1e-14);
        assert_eq!(shell_rate([0.; 3], [1., 0., 0.], 3.).unwrap(), 1.);
        assert_eq!(shell_rate([0.; 3], [0.; 3], 3.).unwrap(), 0.);
        assert!(shell_rate([f64::NAN, 0., 0.], [0.; 3], 3.).is_err());
    }
    #[test]
    fn rate_filter_uses_caller_shell_rate_without_layer_dependence() {
        let m = material();
        let mut a = State::default();
        let mut b = State::default();
        let dt = 1e-7;
        m.update(&mut a, [1e-6, 0., 0.], 100., dt).unwrap();
        m.update(&mut b, [-1e-6, 0., 0.], 100., dt).unwrap();
        assert_eq!(a.filtered_rate, b.filtered_rate);
        assert!((a.filtered_rate - std::f64::consts::TAU * 10000. * dt * 100.).abs() < 1e-14);
    }
    #[test]
    fn virgin_plastic_step_keeps_original_three_iteration_contract() {
        let m = material();
        let mut s = State::default();
        let out = m.update(&mut s, [0.01, -0.003, 0.], 0., 1e-7).unwrap();
        assert!(s.plastic_strain > 0.);
        assert_eq!(out.yield_stress, 400.);
        assert!(s.stress[0] < 2100.);
        assert!(s.stress[0] > 400.);
        assert!(out.thickness_increment < 0.);
        assert!(out.work_density > 0.);
        // This deliberately large virgin increment does not converge in
        // three corrections; do not silently add iterations to this contract.
        let equivalent = (s.stress[0].powi(2) + s.stress[1].powi(2) - s.stress[0] * s.stress[1]
            + 3. * s.stress[2].powi(2))
        .sqrt();
        assert!(equivalent > m.law.flow_stress(s.plastic_strain, 0., 298.));
    }
    #[test]
    fn elastic_unloading_preserves_accumulated_plastic_strain() {
        let m = material();
        let mut s = State {
            stress: [100., 0., 0.],
            plastic_strain: 0.01,
            ..State::default()
        };
        let out = m.update(&mut s, [-1e-5, 3e-6, 0.], 0., 1e-7).unwrap();
        assert_eq!(s.plastic_strain, 0.01);
        assert_eq!(out.plastic_increment, 0.);
        assert!((s.stress[0] - 97.9).abs() < 1e-12);
        assert!(out.work_density < 0.);
    }
    #[test]
    fn invalid_input_preserves_state() {
        let m = material();
        let mut s = State::default();
        assert!(m.update(&mut s, [0.; 3], f64::NAN, 1e-7).is_err());
        assert_eq!(s.stress, [0.; 3]);
        assert_eq!(s.filtered_rate, 0.);
    }
}
