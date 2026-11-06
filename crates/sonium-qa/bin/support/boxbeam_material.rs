//! Original three- and five-point LAW2 stresses, section resultants, and reported work.
//!
//! Implements confirmed IPLA0, ITHK0, C0, zero thermal/failure controls and DM0.
//! Input strains and prior stresses must already use the current shell frame.
//! Frame rotation, kinematics, contact and transient integration remain caller duties.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Material {
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) hardening: [f64; 3],
}
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct Point {
    /// Source order: XX, YY, XY, YZ, ZX.
    pub(crate) stress: [f64; 5],
    pub(crate) plastic: f64,
}
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(bound(deserialize = "[Point; N]: Deserialize<'de>"))]
pub(crate) struct Section<const N: usize> {
    pub(crate) points: [Point; N],
    /// SIGEPS02C diagnostic thickness; ITHK0 keeps the physical section constant.
    pub(crate) thickness: f64,
    /// Normalized source membrane/shear resultants, before THK0 multiplication.
    pub(crate) force: [f64; 5],
    /// Normalized source bending resultants, before THK0 squared multiplication.
    pub(crate) moment: [f64; 3],
    pub(crate) energy: [f64; 2],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Increment {
    pub(crate) area: f64,
    pub(crate) thickness: f64,
    pub(crate) membrane: [f64; 3],
    pub(crate) curvature: [f64; 3],
    /// Engineering shear increments, YZ followed by ZX.
    pub(crate) shear: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct Rule<const N: usize> {
    z: [f64; N],
    force: [f64; N],
    moment: [f64; N],
    yield_limit: f64,
}

pub(crate) type State = Section<5>;
pub(crate) type ThreePoint = Section<3>;

impl<const N: usize> Section<N> {
    /// Initializes virgin stresses and reporting histories.
    ///
    /// # Errors
    /// Rejects nonfinite or nonpositive thickness.
    pub(crate) fn new(thickness: f64) -> Result<Self, String> {
        if !thickness.is_finite() || thickness <= 0. {
            return Err("invalid BOXBEAM material thickness".into());
        }
        Ok(Self {
            points: [Point {
                stress: [0.; 5],
                plastic: 0.,
            }; N],
            thickness,
            force: [0.; 5],
            moment: [0.; 3],
            energy: [0.; 2],
        })
    }
}

/// Advances all five LAW2 points and integrates source section histories.
///
/// Physical thickness remains `increment.thickness`. The returned diagnostic
/// thickness and membrane/bending energy follow SIGEPS02C/MULAWC arithmetic.
/// They do not establish a full-case physical work certificate.
///
/// # Errors
/// Rejects invalid material, state, increments or nonfinite results.
/// The immutable prior state remains unchanged on failure.
pub(crate) fn advance(
    old: &State,
    material: Material,
    increment: Increment,
) -> Result<State, String> {
    advance_points(
        old,
        material,
        increment,
        // Pinned COQINI NPT5 weights; the original blank BOXBEAM stress
        // cap is processed to 1e20. Decimal endpoint weights round via REAL.
        Rule {
            z: [-0.5, -0.25, 0., 0.25, 0.5],
            force: [0.125, 0.25, 0.25, 0.25, 0.125],
            moment: [
                -0.0520833_f32 as f64,
                -0.0625,
                0.,
                0.0625,
                0.0520833_f32 as f64,
            ],
            yield_limit: 1e20,
        },
    )
}

/// Advances the original NPT3 surface-point LAW2 section.
///
/// Uses the pinned COQINI endpoint moment weights, including default-real
/// promotion. IPLA0 and ITHK0 share the existing five-point constitutive update.
///
/// # Errors
/// Rejects invalid material, section state, increments and nonfinite responses.
pub(crate) fn advance_three(
    old: &ThreePoint,
    material: Material,
    increment: Increment,
) -> Result<ThreePoint, String> {
    advance_points(
        old,
        material,
        increment,
        // Original IDEL declares the stress cap explicitly as 1e31.
        Rule {
            z: [-0.5, 0., 0.5],
            force: [0.25, 0.5, 0.25],
            moment: [-0.0833333_f32 as f64, 0., 0.0833333_f32 as f64],
            yield_limit: 1e31,
        },
    )
}

fn advance_points<const N: usize>(
    old: &Section<N>,
    material: Material,
    increment: Increment,
    rule: Rule<N>,
) -> Result<Section<N>, String> {
    let [a, b, n] = material.hardening;
    if [
        material.young,
        increment.area,
        increment.thickness,
        old.thickness,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v <= 0.)
        || !material.poisson.is_finite()
        || material.poisson <= -1.
        || material.poisson >= 0.5
        || !a.is_finite()
        || a <= 0.
        || [b, n].iter().any(|v| !v.is_finite() || *v < 0.)
        || increment
            .membrane
            .iter()
            .chain(&increment.curvature)
            .chain(&increment.shear)
            .chain(&old.force)
            .chain(&old.moment)
            .chain(&old.energy)
            .any(|v| !v.is_finite())
        || old.points.iter().any(|p| {
            !p.plastic.is_finite() || p.plastic < 0. || p.stress.iter().any(|v| !v.is_finite())
        })
    {
        return Err("invalid BOXBEAM LAW2 input".into());
    }
    let e = material.young;
    let nu = material.poisson;
    let a11 = e / (1. - nu * nu);
    let a12 = a11 * nu;
    let g = e / (2. * (1. + nu));
    let gs = g * (5. / 6.);
    let mut state = old.clone();
    state.force = [0.; 5];
    state.moment = [0.; 3];
    for i in 0..N {
        let zt = rule.z[i] * increment.thickness;
        let d: [f64; 3] =
            std::array::from_fn(|k| increment.membrane[k] + zt * increment.curvature[k]);
        let point = &mut state.points[i];
        point.stress[0] = point.stress[0] + a11 * d[0] + a12 * d[1];
        point.stress[1] = point.stress[1] + a12 * d[0] + a11 * d[1];
        point.stress[2] += g * d[2];
        point.stress[3] += gs * increment.shear[0];
        point.stress[4] += gs * increment.shear[1];
        let yield_stress = if point.plastic == 0. {
            a
        } else {
            a + b * (n * point.plastic.ln()).exp()
        }
        .min(rule.yield_limit);
        let [xx, yy, xy, _, _] = point.stress;
        let q = (xx * xx + yy * yy - xx * yy + 3. * xy * xy).sqrt();
        if !q.is_finite() {
            return Err("nonfinite BOXBEAM LAW2 trial stress".into());
        }
        // M2CPLR IPLA0 includes EM15 in the projection denominator.
        let ratio = (yield_stress / (q + 1e-15)).min(1.);
        let mut plastic_zz = 0.;
        if ratio < 1. {
            for k in 0..3 {
                point.stress[k] *= ratio;
            }
            let dep = ((q - yield_stress) / e).max(0.);
            plastic_zz = dep * (0.5 * (point.stress[0] + point.stress[1])) / yield_stress;
            point.plastic += dep;
        }
        let ezz = (-(d[0] + d[1]) * nu - (1. - 2. * nu) * plastic_zz) / (1. - nu);
        state.thickness += ezz * (rule.force[i] * increment.thickness);
        for k in 0..5 {
            state.force[k] += rule.force[i] * point.stress[k];
        }
        for k in 0..3 {
            state.moment[k] += rule.moment[i] * point.stress[k];
        }
    }
    if !state.thickness.is_finite() {
        return Err("nonfinite BOXBEAM reporting thickness".into());
    }
    state.thickness = state.thickness.max(1e-30);
    let d = [
        increment.membrane[0],
        increment.membrane[1],
        increment.membrane[2],
        increment.shear[0],
        increment.shear[1],
    ];
    let mut membrane_work = old.force[0] * d[0]
        + old.force[1] * d[1]
        + old.force[2] * d[2]
        + old.force[3] * d[3]
        + old.force[4] * d[4];
    let mut bending_work = old.moment[0] * increment.curvature[0]
        + old.moment[1] * increment.curvature[1]
        + old.moment[2] * increment.curvature[2];
    for (force, delta) in state.force.iter().zip(d) {
        membrane_work += force * delta;
    }
    for (moment, delta) in state.moment.iter().zip(increment.curvature) {
        bending_work += moment * delta;
    }
    let volume = increment.area * increment.thickness;
    let volume2 = 0.5 * volume;
    state.energy[0] += membrane_work * volume2;
    state.energy[1] += bending_work * increment.thickness * volume2;
    if state
        .force
        .iter()
        .chain(&state.moment)
        .chain(&state.energy)
        .chain(
            state
                .points
                .iter()
                .flat_map(|p| p.stress.iter().chain(std::iter::once(&p.plastic))),
        )
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite BOXBEAM material response".into());
    }
    Ok(state)
}
