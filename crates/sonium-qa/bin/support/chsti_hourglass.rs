//! Yield-limited CHSTI3 hourglass forces for original multilayer isotropic shells.
//!
//! Selects IHBE2,ISMSTR2,IGTYP2,NADMESH0 and OFF in [0,1]. The scalar
//! stiffness includes the branch used by element/nodal timestep control.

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
    pub(crate) stiffness: f64,
    pub(crate) shf: f64,
    pub(crate) yield_stress: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) history: [f64; 5],
    pub(crate) forces: [[f64; 4]; 5],
    pub(crate) stiffness: [f64; 2],
    pub(crate) work: f64,
}
/// Advances source yield-limited hourglass history, forces, stiffness and work.
///
/// Velocities are corrected local CDEFO3/CCURV3 values. The source clamps
/// membrane and bending history forces using its current mean yield stress.
///
/// # Errors
/// Rejects invalid parameters or nonfinite/overflowing velocities and history.
pub(crate) fn evaluate(
    p: Parameters,
    v: &[[f64; 6]; 4],
    old: [f64; 5],
) -> Result<Response, String> {
    if [
        p.density,
        p.thickness,
        p.young,
        p.area,
        p.sound,
        p.a11,
        p.alpe,
        p.viscosity,
        p.shf,
        p.yield_stress,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.)
        || [p.dt, p.hm, p.hf, p.hr, p.stiffness]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        || !p.poisson.is_finite()
        || p.poisson <= -1.
        || p.poisson >= 0.5
        || !p.off.is_finite()
        || !(0. ..=1.).contains(&p.off)
        || [p.px1, p.px2, p.py1, p.py2, p.vhx, p.vhy]
            .iter()
            .chain(v.iter().flatten())
            .chain(&old)
            .any(|x| !x.is_finite())
    {
        return Err("invalid yield-limited CHSTI3 input".into());
    }
    let px1v = p.px1 * p.vhx;
    let px2v = p.px2 * p.vhx;
    let py1v = p.py1 * p.vhy;
    let py2v = p.py2 * p.vhy;
    let gamma = [
        p.off * (1. - px1v - py1v),
        p.off * (-1. - px2v - py2v),
        p.off * (1. + px1v + py1v),
        p.off * (-1. + px2v + py2v),
    ];
    let shf = p.shf / (3. * (1. + p.poisson));
    let t2 = p.thickness * p.thickness;
    // Preserve CONSTANT_MOD's decimal construction, not a rounded replacement.
    let rotation = 0.07 + 0.002 + 0.0001 + 0.00006 + 0.000009;
    let hr = p.hr.sqrt();
    let fac = 0.25 * p.density * t2;
    let linear = hr * rotation * fac * p.area;
    let quadratic = hr * linear * 100.;
    let linear = linear * p.sound;
    let fac = p.young * p.thickness * p.dt * (1. / 8.);
    let h1 = p.hm * fac;
    let b1 = p.px1 * p.px1 + p.py1 * p.py1;
    let b2 = p.px2 * p.px2 + p.py2 * p.py2;
    if !b1.is_finite() || !b2.is_finite() || b1 + b2 <= 0. {
        return Err("collapsed CHSTI3 geometry".into());
    }
    let h2 = p.hf * fac * t2 * shf / (b1 + b2);
    let scale = gamma.iter().map(|g| g * g).fold(0_f64, f64::max) * p.dt * h1.max(h2).max(linear)
        / (p.dt * p.dt).max(1e-20);
    let stiffness = if p.off == 0. {
        [0.; 2]
    } else {
        let vv = p.viscosity * p.viscosity * p.alpe;
        let s = p.stiffness + scale + b1.max(b2) * p.thickness * p.a11 / (p.area * vv);
        [s, s * (t2 * (1. / 12.) + p.area * (1. / 9.))]
    };
    let cap_membrane = 0.5 * p.yield_stress * p.thickness * p.area.sqrt() * p.hm;
    let cap_bending = 0.25 * p.yield_stress * p.thickness * p.thickness * p.hf;
    let mut history = old;
    let mut forces = [[0.; 4]; 5];
    let mut power = [0.; 5];
    for axis in 0..5 {
        let mode = if axis < 3 {
            v[0][axis] * gamma[0]
                + v[1][axis] * gamma[1]
                + v[2][axis] * gamma[2]
                + v[3][axis] * gamma[3]
        } else {
            v[0][axis] - v[1][axis] + v[2][axis] - v[3][axis]
        };
        let force = if axis < 3 {
            let trial = history[axis] + mode * if axis == 2 { h2 } else { h1 };
            history[axis] = trial
                .abs()
                .min(if axis == 2 { cap_bending } else { cap_membrane })
                .copysign(trial);
            history[axis]
        } else {
            history[axis] = mode * (linear + quadratic * mode.abs());
            history[axis]
        };
        power[axis] = force * mode;
        if axis < 3 {
            for node in 0..3 {
                forces[axis][node] = force * gamma[node];
            }
            forces[axis][3] = -forces[axis][0] - forces[axis][1] - forces[axis][2];
        } else {
            let f = force * p.off;
            forces[axis] = [f, -f, f, -f];
        }
    }
    let work = p.dt * (power[0] + power[1] + power[2] + power[3] + power[4]) * p.off;
    if history
        .iter()
        .chain(forces.iter().flatten())
        .chain(&stiffness)
        .chain([&work])
        .any(|v| !v.is_finite())
    {
        return Err("overflowing CHSTI3 history/force/work".into());
    }
    Ok(Response {
        history,
        forces,
        stiffness,
        work,
    })
}
