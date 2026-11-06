//! Original auto-selection five-point plane-stress plasticity and thickness evolution.
//!
//! Implements the observed IPLA1/ITHK1, C0, no-failure LAW2 branch. Prior
//! stresses and normalized resultants must already use the current shell frame.
//! Membrane viscosity, source section work and QEPH plastic factors are retained;
//! shell kinematics, stabilization and physical force assembly remain separate.

// Rust guideline compliant 2026-10-09
use super::{base_material, model};
pub(crate) type State = base_material::State;
#[derive(Debug, Clone, Copy)]
pub(crate) struct Material {
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) hardening: [f64; 3],
    pub(crate) density: f64,
    pub(crate) viscosity: f64,
}
impl Material {
    /// Admits the original physical material and processed membrane viscosity.
    pub(crate) fn original(model: &model::Model) -> Self {
        Self {
            young: model.young,
            poisson: model.poisson,
            hardening: model.hardening,
            density: model.density,
            // Original zero property input selects this processed source default.
            viscosity: 0.015000000000000003,
        }
    }
}
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Increment {
    pub(crate) area: f64,
    pub(crate) thickness: f64,
    pub(crate) membrane: [f64; 3],
    pub(crate) curvature: [f64; 3],
    /// Engineering YZ, ZX increments in source point-stress order.
    pub(crate) shear: [f64; 2],
    pub(crate) dt: f64,
}
#[derive(Debug)]
pub(crate) struct Update {
    pub(crate) state: State,
    pub(crate) yield_stress: f64,
    pub(crate) plastic_factor: [f64; 2],
}
/// Advances all original material points, physical thickness and section work.
///
/// # Errors
/// Rejects invalid/nonfinite physical states and increments, unsupported section
/// geometry, decreasing plastic history or nonfinite constitutive iterates.
pub(crate) fn advance(old: &State, material: Material, input: Increment) -> Result<Update, String> {
    let [a, b, n] = material.hardening;
    if [
        material.young,
        material.density,
        input.area,
        input.thickness,
        old.thickness,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v <= 0.)
        || !material.poisson.is_finite()
        || !(-1. ..0.5).contains(&material.poisson)
        || !material.viscosity.is_finite()
        || material.viscosity < 0.
        || material.hardening.iter().any(|v| !v.is_finite() || *v < 0.)
        || a == 0.
        || !input.dt.is_finite()
        || input.dt < 0.
        || input.thickness != old.thickness
        || input
            .membrane
            .iter()
            .chain(&input.curvature)
            .chain(&input.shear)
            .chain(&old.force)
            .chain(&old.moment)
            .chain(&old.energy)
            .any(|v| !v.is_finite())
        || old.points.iter().any(|p| {
            p.stress.iter().any(|v| !v.is_finite()) || !p.plastic.is_finite() || p.plastic < 0.
        })
    {
        return Err("invalid original auto-selection material increment".into());
    }
    let e = material.young;
    let nu = material.poisson;
    let a11 = e / (1. - nu * nu);
    let a12 = nu * a11;
    let g = e / (2. * (1. + nu));
    let gs = g * (5. / 6.);
    let mut state = old.clone();
    state.force = [0.; 5];
    state.moment = [0.; 3];
    let mut yield_stress = 0.;
    let mut plastic_factor = [0_f64, 1.];
    // Original COQINI NPT5 linear rule, including REAL endpoint moment weights.
    let weights = [0.125, 0.25, 0.25, 0.25, 0.125];
    let zs = [-0.5, -0.25, 0., 0.25, 0.5];
    let moments = [
        -0.0520833_f32 as f64,
        -0.0625,
        0.,
        0.0625,
        0.0520833_f32 as f64,
    ];
    let flow = |ep: f64| {
        if ep == 0. {
            a
        } else {
            a + b * (n * ep.ln()).exp()
        }
        .min(1e20)
    };
    for i in 0..5 {
        let z = zs[i] * input.thickness;
        let d: [f64; 3] = std::array::from_fn(|k| input.membrane[k] + z * input.curvature[k]);
        let point = &mut state.points[i];
        point.stress[0] = point.stress[0] + a11 * d[0] + a12 * d[1];
        point.stress[1] = point.stress[1] + a12 * d[0] + a11 * d[1];
        point.stress[2] += g * d[2];
        point.stress[3] += gs * input.shear[0];
        point.stress[4] += gs * input.shear[1];
        let y0 = flow(point.plastic);
        yield_stress += y0 / 5.;
        let sum = point.stress[0] + point.stress[1];
        let difference = point.stress[0] - point.stress[1];
        let aa = 0.25 * sum * sum;
        let bb = 0.75 * difference * difference + 3. * point.stress[2] * point.stress[2];
        let vm = (aa + bb).sqrt();
        let mut plastic_zz = 0.;
        let mut etse = 1.;
        if vm > y0 {
            // M2CPLR freezes the old hardening slope and retains the input to
            // its third Newton iteration, rather than the fourth proposal.
            let h = if y0 >= 1e20 {
                0.
            } else {
                n * b * ((n - 1.) * (point.plastic + 1e-7).ln()).exp()
            };
            etse = h / (h + e);
            let nu1 = 1. / (1. - nu);
            let nu2 = 1. / (1. + nu);
            let anu1 = aa * nu1;
            let bnu2 = 3. * bb * nu2;
            let mut proposal = (vm - y0) / (3. * g + h);
            let mut dep = 0.;
            let mut p = 1.;
            let mut q = 1.;
            let mut dr = 0.;
            for _ in 0..3 {
                dep = proposal;
                let y = flow(point.plastic + dep);
                dr = 0.5 * e * dep / y;
                p = 1. / (1. + dr * nu1);
                q = 1. / (1. + 3. * dr * nu2);
                let p2 = p * p;
                let q2 = q * q;
                let residual = aa * p2 + bb * q2 - y * y;
                let derivative =
                    -(anu1 * p2 * p + bnu2 * q2 * q) * (e - dr * 2. * h) / y - 2. * h * y;
                if !derivative.is_finite() || derivative == 0. {
                    return Err("invalid original plane-stress Newton derivative".into());
                }
                proposal = if dep > 0. {
                    (dep - residual / derivative).max(0.)
                } else {
                    0.
                };
            }
            let s1 = sum * p;
            let s2 = difference * q;
            point.stress[0] = 0.5 * (s1 + s2);
            point.stress[1] = 0.5 * (s1 - s2);
            point.stress[2] *= q;
            plastic_zz = dr * s1 / e;
            point.plastic += dep;
        }
        plastic_factor[0] += etse / 5.;
        plastic_factor[1] = plastic_factor[1].min(etse);
        let ezz = (-(d[0] + d[1]) * nu - (1. - 2. * nu) * plastic_zz) / (1. - nu);
        state.thickness += ezz * (weights[i] * input.thickness);
        for k in 0..5 {
            state.force[k] += weights[i] * point.stress[k];
        }
        for k in 0..3 {
            state.moment[k] += moments[i] * point.stress[k];
        }
    }
    state.thickness = state.thickness.max(1e-30);
    // MULAWC's ONEP414 constant is1.414, not sqrt(2). Its protected inverse
    // timestep also covers the original zero-time initialization epoch.
    let fact = 1.414 * material.viscosity;
    let sound = (e / material.density).sqrt();
    let inverse_dt = input.dt / (input.dt * input.dt).max(1e-20);
    let viscosity = fact * sound * input.area.sqrt() * inverse_dt * material.density;
    state.force[0] += viscosity * (input.membrane[0] + 0.5 * input.membrane[1]);
    state.force[1] += viscosity * (input.membrane[1] + 0.5 * input.membrane[0]);
    state.force[2] += viscosity * input.membrane[2] * (1. / 3.);
    let delta = [
        input.membrane[0],
        input.membrane[1],
        input.membrane[2],
        input.shear[0],
        input.shear[1],
    ];
    let mut wm = old.force[0] * delta[0]
        + old.force[1] * delta[1]
        + old.force[2] * delta[2]
        + old.force[3] * delta[3]
        + old.force[4] * delta[4];
    let mut wb = old.moment[0] * input.curvature[0]
        + old.moment[1] * input.curvature[1]
        + old.moment[2] * input.curvature[2];
    for (force, d) in state.force.iter().zip(delta) {
        wm += force * d;
    }
    for (moment, d) in state.moment.iter().zip(input.curvature) {
        wb += moment * d;
    }
    let half_volume = 0.5 * (input.area * input.thickness);
    state.energy[0] += wm * half_volume;
    state.energy[1] += wb * input.thickness * half_volume;
    if state
        .points
        .iter()
        .any(|p| !p.plastic.is_finite() || p.stress.iter().any(|v| !v.is_finite()))
        || state
            .force
            .iter()
            .chain(&state.moment)
            .chain(&state.energy)
            .chain(
                [
                    state.thickness,
                    yield_stress,
                    plastic_factor[0],
                    plastic_factor[1],
                ]
                .iter(),
            )
            .any(|v| !v.is_finite())
    {
        return Err("nonfinite original auto-selection material response".into());
    }
    Ok(Update {
        state,
        yield_stress,
        plastic_factor,
    })
}
