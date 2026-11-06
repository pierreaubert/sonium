//! Multilayer IHBE1 CHVIS3 hourglass forces, work, and AMS stiffness.
//!
//! Covers isotropic IGTYP1/2 shells, ordinary rotary inertia, and IDTMINS2.
//! Geometry, material tangent, sound speed, and viscosity remain caller inputs.
//! No source histories are read during evaluation; returned state commits atomically.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Parameters {
    pub(crate) density: f64,
    pub(crate) thickness: f64,
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) area: f64,
    pub(crate) px1: f64,
    pub(crate) px2: f64,
    pub(crate) py1: f64,
    pub(crate) py2: f64,
    pub(crate) vhx: f64,
    pub(crate) vhy: f64,
    pub(crate) dt: f64,
    pub(crate) hm: f64,
    pub(crate) hf: f64,
    pub(crate) hr: f64,
    pub(crate) sound: f64,
    pub(crate) a11: f64,
    pub(crate) alpe: f64,
    pub(crate) viscosity: f64,
    pub(crate) off: f64,
    pub(crate) helas: f64,
    pub(crate) hvisc: f64,
    pub(crate) hvlin: f64,
    pub(crate) stiffness: f64,
    pub(crate) shf: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct Response {
    pub(crate) history: [f64; 5],
    /// Five local modes, four nodes: translation XYZ and rotation XY.
    pub(crate) forces: [[f64; 4]; 5],
    pub(crate) stiffness: [f64; 2],
    pub(crate) work: f64,
}

/// Evaluates original hourglass history, local forces, and timestep stiffness.
///
/// `mode` is original ISMSTR (1, 2, or 11). Velocity uses six local DOFs
/// per node. Translational fourth-node forces use CFINT3 equilibrium arithmetic.
/// Reported work follows the source endpoint convention; it is not a separate
/// physical work certificate.
///
/// # Errors
/// Rejects unsupported modes, invalid scales, collapsed geometry, and nonfinite results.
/// Inputs and prior history remain unchanged on failure.
pub(crate) fn evaluate(
    p: Parameters,
    mode: i32,
    velocity: &[[f64; 6]; 4],
    old: [f64; 5],
) -> Result<Response, String> {
    if ![1, 2, 11].contains(&mode)
        || [
            p.density,
            p.thickness,
            p.young,
            p.area,
            p.sound,
            p.a11,
            p.alpe,
            p.viscosity,
            p.shf,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || [
            p.dt,
            p.hm,
            p.hf,
            p.hr,
            p.helas,
            p.hvisc,
            p.hvlin,
            p.stiffness,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
        || !p.poisson.is_finite()
        || p.poisson <= -1.
        || p.poisson >= 0.5
        || !p.off.is_finite()
        || !(0. ..=1.).contains(&p.off)
        || [p.px1, p.px2, p.py1, p.py2, p.vhx, p.vhy]
            .iter()
            .chain(velocity.iter().flatten())
            .chain(old.iter())
            .any(|v| !v.is_finite())
    {
        return Err("invalid BOXBEAM CHVIS3 input".into());
    }
    let gamma = if mode == 2 {
        let px1v = p.px1 * p.vhx;
        let px2v = p.px2 * p.vhx;
        let py1v = p.py1 * p.vhy;
        let py2v = p.py2 * p.vhy;
        [
            p.off * (1. - px1v - py1v),
            p.off * (-1. - px2v - py2v),
            p.off * (1. + px1v + py1v),
            p.off * (-1. + px2v + py2v),
        ]
    } else {
        [p.off, -p.off, p.off, -p.off]
    };
    let shf = p.shf / (3. * (1. + p.poisson));
    let hvis1 = p.hvisc * p.hm;
    let hvis2 = p.hvisc * p.hf;
    let r0 = 0.25 * p.density;
    let r1 = r0 * 100.;
    let r0 = r0 * p.hvlin;
    let sr2d2 = 2_f64.sqrt() * 0.5;
    let a1 = r1 * hvis1;
    let a2 = r0 * sr2d2 * p.hm.sqrt();
    let srshf = shf.sqrt();
    let a3 = r1 * hvis2 * srshf;
    let a4 = r0 * sr2d2 * p.hf.sqrt() * srshf;
    // CONSTANT_MOD constructs ZEP072169 from these decimal components.
    const ROTATION: f64 = 0.07 + 0.002 + 0.0001 + 0.00006 + 0.000009;
    let a5 = (p.helas * p.hr) * r1 * ROTATION;
    let a6 = (sr2d2 * p.hr.sqrt()) * r0 * ROTATION;
    let r0 = 0.25 * p.young * p.helas;
    let a7 = p.hm * r0;
    let a8 = p.hf * r0 * shf;
    let thickness2 = p.thickness * p.thickness;
    let t2a = thickness2 * p.area;
    let tsa = t2a.sqrt();
    let h1q = a1 * tsa;
    let h1l = a2 * p.sound * tsa;
    let h2q = a3 * thickness2;
    let h2l = a4 * p.sound * thickness2;
    let h3q = a5 * t2a;
    let h3l = a6 * p.sound * t2a;
    let td = p.thickness * p.dt;
    let hh1 = a7 * td;
    let b1 = p.px1 * p.px1 + p.py1 * p.py1;
    let b2 = p.px2 * p.px2 + p.py2 * p.py2;
    if !b1.is_finite() || !b2.is_finite() || b1 + b2 <= 0. {
        return Err("collapsed BOXBEAM CHVIS3 geometry".into());
    }
    let hh2 = a8 * thickness2 * td / (b1 + b2);
    let max_gamma = gamma.iter().map(|v| v * v).fold(0_f64, f64::max);
    // Source EM20 applies to dt squared, including initialization at zero dt.
    let scale = max_gamma * p.dt * (hh1 + h1l).max(hh2 + h2l).max(h3l) / (p.dt * p.dt).max(1e-20);
    let stiffness = if p.off == 0. {
        [0.; 2]
    } else {
        let vv = p.viscosity * p.viscosity * p.alpe;
        let translation = p.stiffness + scale + b1.max(b2) * p.thickness * p.a11 / (p.area * vv);
        [
            translation,
            translation * (thickness2 * (1. / 12.) + p.area * (1. / 9.)),
        ]
    };
    let mut history = old;
    let mut forces = [[0.; 4]; 5];
    let mut power = [0.; 5];
    for component in 0..5 {
        let speed = if component >= 3 || mode != 2 {
            let alternating = velocity[0][component] - velocity[1][component]
                + velocity[2][component]
                - velocity[3][component];
            if component < 3 {
                alternating * p.off
            } else {
                alternating
            }
        } else {
            velocity[0][component] * gamma[0]
                + velocity[1][component] * gamma[1]
                + velocity[2][component] * gamma[2]
                + velocity[3][component] * gamma[3]
        };
        let force = if component < 3 {
            let (increment, linear, quadratic) = if component < 2 {
                (hh1, h1l, h1q)
            } else {
                (hh2, h2l, h2q)
            };
            history[component] += speed * increment;
            history[component] + speed * (linear + quadratic * speed.abs())
        } else {
            history[component] = speed * (h3l + h3q * speed.abs());
            history[component]
        };
        power[component] = force * speed;
        if component < 3 {
            for (n, g) in gamma.iter().take(3).enumerate() {
                forces[component][n] = force * g;
            }
            forces[component][3] =
                -forces[component][0] - forces[component][1] - forces[component][2];
        } else {
            let value = force * p.off;
            forces[component] = [value, -value, value, -value];
        }
    }
    // CHVIS3 accumulates the five products in this source order.
    let work = p.dt * (power[0] + power[1] + power[2] + power[3] + power[4]) * p.off;
    if forces
        .iter()
        .flatten()
        .chain(history.iter())
        .chain(stiffness.iter())
        .chain([work].iter())
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite BOXBEAM CHVIS3 response".into());
    }
    Ok(Response {
        history,
        forces,
        stiffness,
        work,
    })
}
