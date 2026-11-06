//! Explicit TR3 drilling stabilization and independently reported membrane work.
//!
//! Follows C3BRZ3/C3DEFRZ/C3COEFRZ3/C3FINTRZ with OFF1 and IMPL_S0.
//! C3BM0RZ zeroes the symmetric membrane enrichment in this explicit branch.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Input {
    pub(crate) local: [f64; 3],
    pub(crate) area: f64,
    pub(crate) normal: [f64; 3],
    pub(crate) angular: [[f64; 3]; 3],
    pub(crate) velocity_modes: [f64; 3],
    pub(crate) gradient: [f64; 3],
    pub(crate) dt: f64,
    pub(crate) thickness: f64,
    pub(crate) shear: f64,
}
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq)]
pub(crate) struct State {
    pub(crate) stress: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) state: State,
    /// Local x/y force corrections; the third component stays zero.
    pub(crate) force: [[f64; 3]; 3],
    pub(crate) moment: [f64; 3],
    pub(crate) rate: [f64; 3],
    pub(crate) work: f64,
}

/// Advances the original explicit three-point drilling stabilization atomically.
///
/// Angular velocity is global; force corrections and moments are local. The
/// caller adds each drilling moment along the current triangle normal.
///
/// # Errors
/// Rejects invalid geometry/material/time scales, nonfinite state or overflow.
pub(crate) fn advance(old: State, p: Input) -> Result<Response, String> {
    if [p.area, p.thickness, p.shear]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || !p.dt.is_finite()
        || p.dt < 0.
        || p.local
            .iter()
            .chain(&p.normal)
            .chain(p.angular.iter().flatten())
            .chain(&p.velocity_modes)
            .chain(&p.gradient)
            .chain(&old.stress)
            .any(|v| !v.is_finite())
    {
        return Err("invalid explicit TR3 drilling input".into());
    }
    let [x2, x3, y3] = p.local;
    if x2 <= 0. || y3 <= 0. {
        return Err("collapsed TR3 drilling geometry".into());
    }
    // Preserve C3DERIRZ's quarter-coordinate products and cancellation order.
    let a = (0.25 * x2) * (0.25 * y3);
    let b = (0.25 * x3) * (0.25 * y3);
    let nxy0 = [-a, 0.];
    let nyx0 = [a, -a];
    let nxyk = [a, -a];
    let nyxk = [-2. * a, 2. * a];
    let nxye = [-b + 2. * a, b];
    let nyxe = [-b - a, b];
    let mut base = [-nxy0[0] + nyx0[0], -nxy0[1] + nyx0[1], 0.];
    base[2] = -base[0] - base[1];
    let mut ksi = [-nxyk[0] + nyxk[0], -nxyk[1] + nyxk[1]];
    let mut eta = [-nxye[0] + nyxe[0], -nxye[1] + nyxe[1]];
    let area2 = 2. * p.area;
    base[0] -= area2;
    ksi[0] += area2;
    eta[0] += area2;
    ksi[1] -= area2;
    let rotation = p
        .angular
        .map(|v| p.normal[0] * v[0] + p.normal[1] * v[1] + p.normal[2] * v[2]);
    let [px, py1, py2] = p.gradient;
    let [vx13, vx23, vy12] = p.velocity_modes;
    let spin = (-(py1 * vx13 + py2 * vx23) + px * vy12) * (0.5 / p.area);
    // C3FINTRZ's unsuffixed DATA literals are default REAL, promoted to f64.
    let small = 0.166_666_67_f32 as f64;
    let large = 0.666_666_7_f32 as f64;
    let mut state = old;
    let mut moment = [0.; 3];
    let mut rate = [0.; 3];
    let mut work = 0.;
    let scale = (1. / 6.) * (p.area * p.thickness);
    let t6 = (1. / 6.) * p.thickness;
    // Original explicit KRZ is EM02*G, independently of the physical thickness.
    let modulus = 0.01 * p.shear;
    let mut sum = 0.;
    for (i, [u, v]) in [[small, small], [large, small], [small, large]]
        .into_iter()
        .enumerate()
    {
        let d1 = ksi[0] * u + eta[0] * v;
        let d2 = ksi[1] * u + eta[1] * v;
        let shape = [base[0] + d1, base[1] + d2, base[2] - d1 - d2];
        rate[i] = spin
            + (shape[0] * rotation[0] + shape[1] * rotation[1] + shape[2] * rotation[2])
                * (0.5 / p.area);
        let strain = rate[i] * p.dt;
        work += state.stress[i] * strain * scale;
        state.stress[i] += modulus * strain;
        work += state.stress[i] * strain * scale;
        sum += state.stress[i];
        for j in 0..3 {
            moment[j] += shape[j] * (t6 * state.stress[i]);
        }
    }
    let c = p.thickness * sum * (1. / 6.);
    let fx1 = -c * py1;
    let fx2 = -c * py2;
    let fy1 = c * px;
    let force = [[fx1, fy1, 0.], [fx2, -fy1, 0.], [-fx1 - fx2, 0., 0.]];
    if state
        .stress
        .iter()
        .chain(&moment)
        .chain(force.iter().flatten())
        .chain(&rate)
        .chain([&work])
        .any(|v| !v.is_finite())
    {
        return Err("overflowing explicit TR3 drilling state/work".into());
    }
    Ok(Response {
        state,
        force,
        moment,
        rate,
        work,
    })
}
