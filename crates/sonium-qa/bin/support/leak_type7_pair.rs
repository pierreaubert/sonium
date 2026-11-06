//! Original uncurved frictionless TYPE7 quad/triangle geometry and normal forces.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;
type Vector = [f64; 3];
#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Input {
    pub(crate) master: [Vector; 4],
    pub(crate) master_velocity: [Vector; 4],
    pub(crate) secondary: Vector,
    pub(crate) secondary_velocity: Vector,
    pub(crate) secondary_mass: f64,
    pub(crate) pair_stiffness: f64,
    pub(crate) gap: f64,
    pub(crate) dt: f64,
    pub(crate) triangle: bool,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) secondary_force: Vector,
    /// Main-side normal and unfiltered tangential forces before scattering.
    pub(crate) normal_force: Vector,
    pub(crate) friction_force: Vector,
    pub(crate) master_forces: [Vector; 4],
    pub(crate) normal: Vector,
    pub(crate) weights: [f64; 4],
    pub(crate) overlap: f64,
    pub(crate) tangent: f64,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    /// Normal velocity before the original hourglass interpolation correction.
    pub(crate) interpolation_normal_velocity: f64,
    pub(crate) kinematic_dt: f64,
    pub(crate) deactivate_secondary: bool,
}
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn project(origin: Vector, a: Vector, b: Vector, p: Vector) -> ([f64; 3], Vector) {
    let u = sub(a, origin);
    let v = sub(b, origin);
    let op = sub(origin, p);
    let s = cross(u, v);
    let ca = cross(op, sub(a, p));
    let cb = cross(op, sub(b, p));
    // I7DST3 retains absolute denominator floors even for collapsed fan edges.
    let inverse = 1. / dot(s, s).max(1e-30);
    let mut lb = -dot(s, cb) * inverse;
    let mut lc = dot(s, ca) * inverse;
    let inverse_v = 1. / dot(v, v).max(1e-30);
    let inverse_u = 1. / dot(u, u).max(1e-30);
    let hlb = lb * lb.abs() * inverse_v;
    let hlc = lc * lc.abs() * inverse_u;
    let la = 1. - lb - lc;
    let edge = sub(b, a);
    // The source uses EM20 for the outer edge and EM30 for radial edges.
    let inverse_edge = 1. / dot(edge, edge).max(1e-20);
    let hla = la * la.abs() * inverse_edge;
    if la < 0. && hla <= hlb && hla <= hlc {
        lb = (dot(sub(b, p), edge) * inverse_edge).clamp(0., 1.);
        lc = 1. - lb;
    } else if lb < 0. && hlb <= hlc && hlb <= hla {
        lb = 0.;
        lc = (-dot(op, v) * inverse_v).clamp(0., 1.);
    } else if lc < 0. && hlc <= hla && hlc <= hlb {
        lc = 0.;
        lb = (-dot(op, u) * inverse_u).clamp(0., 1.);
    }
    let delta = std::array::from_fn(|i| p[i] - (origin[i] + lb * u[i] + lc * v[i]));
    ([1. - lb - lc, lb, lc], delta)
}

/// Evaluates original INACTI=-5,ITIED=0,IVIS2=0 frictionless TYPE7 pairs.
///
/// Triangles repeat their third node in the fourth slot. Their source branch
/// uses the first triangle for forces and skips the quad hourglass correction.
/// Admission tests all four fan distances, including collapsed triangle fans.
/// Opening normal damping remains unclamped, matching the selected source.
///
/// # Errors
/// Rejects invalid geometry, parameters, inconsistent triangle slots, or overflow.
pub(crate) fn evaluate(input: Input) -> Result<Option<Response>, String> {
    Ok(evaluate_terms(input)?.map(|(response, _)| response))
}

/// Evaluates frictionless forces and the original `[KT, C, CF]` AMS coefficients.
///
/// The caller supplies processed startup gaps and handles any initial-penetration
/// history. INACTI zero and minus five share this untied force branch.
///
/// # Errors
/// Rejects invalid pair inputs or overflowing force and inertia coefficients.
pub(crate) fn evaluate_terms(input: Input) -> Result<Option<(Response, [f64; 3])>, String> {
    Ok(evaluate_friction_terms(input, 0., 0.)?.map(|(response, terms, _)| (response, terms)))
}

/// Evaluates original unfiltered isotropic viscous Coulomb friction (IFQ0).
///
/// The caller supplies processed gaps and handles startup INACTI admission.
/// Returned work is EFRIC_L/ECONVT, independent of thermal output enablement.
/// Normal damping remains IVIS2=0,VISC=0.05; the friction viscosity factor
/// participates in both the tangential force and scalar stability bound.
///
/// # Errors
/// Rejects invalid pair inputs, negative friction parameters or overflowing outputs.
pub(crate) fn evaluate_friction_terms(
    input: Input,
    friction: f64,
    viscosity: f64,
) -> Result<Option<(Response, [f64; 3], f64)>, String> {
    if [friction, viscosity]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid original TYPE7 friction parameters".into());
    }
    if input
        .master
        .iter()
        .flatten()
        .chain(input.master_velocity.iter().flatten())
        .chain(input.secondary.iter())
        .chain(input.secondary_velocity.iter())
        .any(|v| !v.is_finite())
        || [input.pair_stiffness, input.gap]
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.)
        || !input.secondary_mass.is_finite()
        || input.secondary_mass < 0.
        || !input.dt.is_finite()
        || input.dt < 0.
        || (input.triangle
            && (input.master[2] != input.master[3]
                || input.master_velocity[2] != input.master_velocity[3]))
    {
        return Err("invalid original TYPE7 pair input".into());
    }
    let origin = if input.triangle {
        input.master[2]
    } else {
        std::array::from_fn(|i| {
            0.25 * (input.master[0][i]
                + input.master[1][i]
                + input.master[2][i]
                + input.master[3][i])
        })
    };
    let mut bary = [[0.; 3]; 4];
    let mut delta = [[0.; 3]; 4];
    let mut penetration = [0.; 4];
    let mut distances = [0.; 4];
    let gap_squared = input.gap * input.gap;
    if !gap_squared.is_finite() {
        return Err("overflowing TYPE7 squared gap".into());
    }
    let mut admitted = false;
    for i in 0..4 {
        (bary[i], delta[i]) = project(
            origin,
            input.master[i],
            input.master[(i + 1) % 4],
            input.secondary,
        );
        let squared = dot(delta[i], delta[i]);
        if bary[i]
            .iter()
            .chain(delta[i].iter())
            .any(|v| !v.is_finite())
            || !squared.is_finite()
        {
            return Err("overflowing TYPE7 closest-face projection".into());
        }
        distances[i] = squared.sqrt();
        penetration[i] = (input.gap - distances[i]).max(0.);
        // I7DST3 admits squared distances before I7FOR3 takes square roots.
        admitted |= (gap_squared - squared).max(0.) != 0.;
    }
    let overlap = if input.triangle {
        penetration[0]
    } else {
        penetration.into_iter().fold(0., f64::max)
    };
    if !overlap.is_finite() {
        return Err("overflowing TYPE7 closest-face geometry".into());
    }
    if !admitted {
        return Ok(None);
    }
    let (mut normal, mut weights) = if input.triangle {
        (delta[0], [bary[0][1], bary[0][2], bary[0][0], 0.])
    } else {
        let factor = std::array::from_fn::<_, 4, _>(|i| penetration[i] / distances[i].max(1e-20));
        let normal = std::array::from_fn(|i| {
            factor[0] * delta[0][i]
                + factor[1] * delta[1][i]
                + factor[2] * delta[2][i]
                + factor[3] * delta[3][i]
        });
        let h0 = 0.25
            * (penetration[0] * bary[0][0]
                + penetration[1] * bary[1][0]
                + penetration[2] * bary[2][0]
                + penetration[3] * bary[3][0]);
        let mut weights = std::array::from_fn(|i| {
            h0 + penetration[i] * bary[i][1] + penetration[(i + 3) % 4] * bary[(i + 3) % 4][2]
        });
        let inverse = 1. / (weights[0] + weights[1] + weights[2] + weights[3]).max(1e-20);
        for w in &mut weights {
            *w *= inverse;
        }
        (normal, weights)
    };
    let inverse = 1. / dot(normal, normal).sqrt().max(1e-30);
    normal = normal.map(|v| v * inverse);
    let relative: Vector = std::array::from_fn(|i| {
        input.secondary_velocity[i]
            - weights[0] * input.master_velocity[0][i]
            - weights[1] * input.master_velocity[1][i]
            - weights[2] * input.master_velocity[2][i]
            - weights[3] * input.master_velocity[3][i]
    });
    let vn = dot(normal, relative);
    if !input.triangle {
        let correction = (-0.25 * (weights[0] - weights[1] + weights[2] - weights[3]))
            .min(weights[1])
            .min(weights[3])
            .max(-weights[0])
            .max(-weights[2]);
        weights[0] += correction;
        weights[1] -= correction;
        weights[2] += correction;
        weights[3] -= correction;
    }
    let remaining = input.gap - overlap;
    let factor = input.gap / remaining.max(1e-10);
    let inverse_factor = 1. / factor;
    let deactivate_secondary = remaining / input.gap < 1e-10;
    let pair_stiffness = if deactivate_secondary {
        0.
    } else {
        input.pair_stiffness
    };
    let elastic_energy = 0.5
        * pair_stiffness
        * input.gap.powi(2)
        * (inverse_factor - 1. - inverse_factor.max(f64::MIN_POSITIVE).ln());
    let stiffness = 0.5 * pair_stiffness * factor;
    let mut viscous_square = 2. * stiffness * input.secondary_mass;
    if vn < 0. {
        viscous_square /= (remaining / input.gap).max(1e-10);
    }
    let coefficient = (stiffness / stiffness.max(1e-30))
        * (0.05 * viscous_square.sqrt()
            + 0.4_f64.powi(2) * 2. * input.secondary_mass * (-vn).max(0.) / remaining.max(1e-10));
    let inverse_dt = if input.dt > 0. { 1. / input.dt } else { 0. };
    let elastic_tangent = stiffness * input.gap / remaining.max(1e-10);
    let friction_bound =
        (stiffness / stiffness.max(1e-30)) * viscosity.sqrt() * viscous_square.sqrt();
    let tangent = (elastic_tangent + coefficient * inverse_dt).max(friction_bound * inverse_dt);
    let signed_force = -stiffness * overlap + coefficient * vn;
    // I7FOR3 uses the pre-hourglass-correction interpolation velocity.
    let tangential: Vector = std::array::from_fn(|i| relative[i] - normal[i] * vn);
    let speed2 = dot(tangential, tangential);
    let viscous_square = viscosity * viscous_square;
    let limit2 = (friction * signed_force).powi(2);
    let f2 = viscous_square * speed2;
    let alpha = (f2.min(limit2) / f2.max(1e-30) * viscous_square).sqrt();
    let main_force: Vector =
        std::array::from_fn(|i| normal[i] * signed_force + alpha * tangential[i]);
    let friction_work = alpha * speed2 * input.dt;
    let result = Response {
        secondary_force: main_force.map(|v| -v),
        normal_force: normal.map(|n| n * signed_force),
        friction_force: tangential.map(|v| alpha * v),
        master_forces: std::array::from_fn(|i| main_force.map(|v| v * weights[i])),
        normal,
        weights,
        overlap,
        tangent,
        elastic_energy,
        normal_dissipation: coefficient * vn * vn,
        interpolation_normal_velocity: vn,
        kinematic_dt: 0.5 * remaining / (-vn).max(1e-30),
        deactivate_secondary,
    };
    if result
        .secondary_force
        .iter()
        .chain(result.normal_force.iter())
        .chain(result.friction_force.iter())
        .chain(result.master_forces.iter().flatten())
        .chain(result.weights.iter())
        .chain(
            [
                result.overlap,
                result.tangent,
                result.elastic_energy,
                result.normal_dissipation,
                result.kinematic_dt,
                friction_work,
            ]
            .iter(),
        )
        .any(|v| !v.is_finite())
    {
        return Err("overflowing original TYPE7 pair response".into());
    }
    Ok(Some((
        result,
        [elastic_tangent, coefficient, friction_bound],
        friction_work,
    )))
}
