//! Independent finite-gap potential, friction and contact-power checks for IDEL.
//!
//! Triangle projection minimizes distance over the face and its three edges.
//! Quad geometry uses the independent library fan implementation. Signed spatial
//! defects remain separate from nonnegative damping and frictional dissipation.

// Rust guideline compliant 2026-10-09
use crate::native::{
    State,
    contact::{
        self,
        pair::{Input, Response},
    },
};
use sonium_fem::physics::solid::contact::{
    gap_penalty::{GapContactDamping, GapPenalty},
    quad_gap::{QuadGapResponse, quad_gap_response},
};

type Vector = [f64; 3];
fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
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
fn unit(a: Vector) -> Result<Vector, String> {
    let norm = dot(a, a).sqrt();
    if !norm.is_finite() || norm <= 1e-30 {
        return Err("collapsed independent IDEL contact frame".into());
    }
    Ok(a.map(|x| x / norm))
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Rates {
    pub(crate) potential: f64,
    pub(crate) potential_rate: f64,
    pub(crate) normal_damping: f64,
    pub(crate) friction: f64,
    pub(crate) geometric: f64,
    pub(crate) interpolation: f64,
    /// Power delivered to all physical nodes, before rigid condensation.
    pub(crate) nodal_power: f64,
    pub(crate) source_potential_difference: f64,
    pub(crate) arithmetic_power: f64,
    pub(crate) power_identity_error: f64,
    pub(crate) force_roundoff_ratio: f64,
}

// Independent constrained distance minimization: interior plane projection,
// followed by all three clamped edge projections. No source HL rule is called.
fn triangle_weights(vertices: [Vector; 3], p: Vector) -> Result<[f64; 3], String> {
    let [a, b, c] = vertices;
    let u = sub(b, a);
    let v = sub(c, a);
    let w = sub(p, a);
    let uu = dot(u, u);
    let uv = dot(u, v);
    let vv = dot(v, v);
    let determinant = uu * vv - uv * uv;
    if !determinant.is_finite() || determinant <= 0. {
        return Err("collapsed independent IDEL triangle".into());
    }
    let s = (vv * dot(w, u) - uv * dot(w, v)) / determinant;
    let t = (uu * dot(w, v) - uv * dot(w, u)) / determinant;
    if s >= 0. && t >= 0. && s + t <= 1. {
        return Ok([1. - s - t, s, t]);
    }
    let mut best = f64::INFINITY;
    let mut weights = [0.; 3];
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let edge = sub(vertices[j], vertices[i]);
        let t = (dot(sub(p, vertices[i]), edge) / dot(edge, edge)).clamp(0., 1.);
        let delta: Vector = std::array::from_fn(|d| p[d] - vertices[i][d] - t * edge[d]);
        let distance = dot(delta, delta);
        if distance < best {
            best = distance;
            weights = [0.; 3];
            weights[i] = 1. - t;
            weights[j] = t;
        }
    }
    Ok(weights)
}

fn triangle(input: Input, damping: GapContactDamping) -> Result<QuadGapResponse, String> {
    let weights = triangle_weights(
        [input.master[0], input.master[1], input.master[2]],
        input.secondary,
    )?;
    let point: Vector =
        std::array::from_fn(|d| (0..3).map(|i| weights[i] * input.master[i][d]).sum());
    let delta = sub(input.secondary, point);
    let distance = dot(delta, delta).sqrt();
    let normal = unit(delta)?;
    let overlap = (input.gap - distance).max(0.);
    let relative: Vector = std::array::from_fn(|d| {
        input.secondary_velocity[d]
            - (0..3)
                .map(|i| weights[i] * input.master_velocity[i][d])
                .sum::<f64>()
    });
    let vn = dot(normal, relative);
    let axis = if normal[0].abs() < 0.8 {
        [1., 0., 0.]
    } else {
        [0., 1., 0.]
    };
    let t1 = unit(cross(normal, axis))?;
    let t2 = cross(normal, t1);
    let response = GapPenalty::new(0.5 * input.pair_stiffness, input.gap)?.damped_response(
        // I7FOR3 evaluates damping on every admitted triangle pair, even at
        // zero overlap. Use the positive-side limit of the independent law;
        // its potential and elastic force still vanish at the boundary.
        overlap.max(f64::MIN_POSITIVE),
        vn,
        [dot(relative, t1), dot(relative, t2)],
        input.secondary_mass,
        damping,
    )?;
    let force: Vector = std::array::from_fn(|d| {
        response.normal_force * normal[d]
            + response.tangential_force[0] * t1[d]
            + response.tangential_force[1] * t2[d]
    });
    let weights = [weights[0], weights[1], weights[2], 0.];
    let master_forces = weights.map(|w| force.map(|f| -w * f));
    let power = dot(force, input.secondary_velocity)
        + (0..4)
            .map(|i| dot(master_forces[i], input.master_velocity[i]))
            .sum::<f64>();
    Ok(QuadGapResponse {
        secondary_force: force,
        secondary_normal_force: normal.map(|n| n * response.normal_force),
        master_forces,
        master_weights: weights,
        overlap,
        kinematic_time_step: 0.5 * (input.gap - overlap) / (-vn).max(1e-30),
        elastic_energy_rate: -response.elastic.force * vn,
        geometric_power_defect: 0.,
        interpolation_power_defect: power - dot(force, relative),
        response,
    })
}

/// Checks actual pair forces and independently differentiates the contact potential.
///
/// # Errors
/// Rejects deactivated pairs, invalid geometry or parameters, nonfinite power,
/// or force disagreement beyond independently propagated coordinate roundoff.
pub(crate) fn evaluate(
    input: Input,
    original: &Response,
    friction: f64,
    viscosity: f64,
) -> Result<Rates, String> {
    if original.deactivate_secondary
        || !input.dt.is_finite()
        || input.dt < 0.
        || !viscosity.is_finite()
        || viscosity < 0.
    {
        return Err("unsupported independent IDEL contact state".into());
    }
    let damping = GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: viscosity.sqrt(),
        friction,
    };
    let actual = if input.triangle {
        triangle(input, damping)?
    } else {
        quad_gap_response(
            input.master,
            input.master_velocity,
            input.secondary,
            input.secondary_velocity,
            input.secondary_mass,
            input.pair_stiffness,
            input.gap,
            damping,
        )?
        .ok_or("independent IDEL pair is separated")?
    };
    // Coordinate subtraction at the original millimeter-scale positions loses
    // overlap precision. Propagate its rounding through the local tangent;
    // this diagnostic bound never changes any history/convergence tolerance.
    let scale = input
        .master
        .iter()
        .flatten()
        .chain(input.secondary.iter())
        .map(|x| x.abs())
        .fold(1_f64, f64::max);
    let tangent = actual.response.elastic.tangent
        + if input.dt > 0. {
            actual.response.normal_damping_coefficient / input.dt
        } else {
            0.
        };
    let allowance = 128. * f64::EPSILON * scale * tangent;
    if !allowance.is_finite() {
        return Err("overflowing independent IDEL coordinate-rounding bound".into());
    }
    let mut ratio = 0_f64;
    for (a, b) in actual
        .secondary_force
        .iter()
        .chain(actual.master_forces.iter().flatten())
        .zip(
            original
                .secondary_force
                .iter()
                .chain(original.master_forces.iter().flatten()),
        )
    {
        ratio = ratio.max((a - b).abs() / (1e-10 * a.abs().max(b.abs()).max(1.) + allowance));
    }
    if !ratio.is_finite() || ratio > 1. {
        return Err(format!("independent IDEL contact force mismatch:{ratio}"));
    }
    let independent_power = dot(actual.secondary_force, input.secondary_velocity)
        + (0..4)
            .map(|i| dot(actual.master_forces[i], input.master_velocity[i]))
            .sum::<f64>();
    let nodal_power = dot(original.secondary_force, input.secondary_velocity)
        + (0..4)
            .map(|i| dot(original.master_forces[i], input.master_velocity[i]))
            .sum::<f64>();
    let arithmetic_power = nodal_power - independent_power;
    let result = Rates {
        potential: actual.response.elastic.energy,
        potential_rate: actual.elastic_energy_rate,
        normal_damping: actual.response.normal_dissipation,
        friction: actual.response.friction_dissipation,
        geometric: actual.geometric_power_defect,
        interpolation: actual.interpolation_power_defect,
        nodal_power,
        source_potential_difference: original.elastic_energy - actual.response.elastic.energy,
        arithmetic_power,
        power_identity_error: actual.elastic_energy_rate
            + nodal_power
            + actual.response.normal_dissipation
            + actual.response.friction_dissipation
            - actual.geometric_power_defect
            - actual.interpolation_power_defect
            - arithmetic_power,
        force_roundoff_ratio: ratio,
    };
    if [
        result.potential,
        result.potential_rate,
        result.normal_damping,
        result.friction,
        result.geometric,
        result.interpolation,
        result.nodal_power,
        result.source_potential_difference,
        result.arithmetic_power,
        result.power_identity_error,
        result.force_roundoff_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err("nonfinite independent IDEL contact power".into());
    }
    Ok(result)
}

/// Sums power checks for every active original interface pair at one epoch.
///
/// # Errors
/// Rejects missing topology, altered pair activation or failed independent checks.
pub(crate) fn at_epoch(state: &State, response: &contact::Response) -> Result<Rates, String> {
    let mut sum = Rates::default();
    for &(interface, face, secondary) in &response.pairs {
        let surface = state
            .contact
            .interfaces
            .iter()
            .find(|s| s.id == interface)
            .ok_or("unknown IDEL work interface")?;
        let face = surface
            .faces
            .iter()
            .find(|f| f.id == face)
            .ok_or("unknown IDEL work face")?;
        if face.nodes.iter().chain([&secondary]).any(|id| {
            !state.position.contains_key(id)
                || !state.velocity.contains_key(id)
                || !state.shells.model.nodes.contains_key(id)
        }) {
            return Err("missing physical IDEL contact-work node".into());
        }
        let input = Input {
            master: face.nodes.map(|id| state.position[&id]),
            master_velocity: face
                .nodes
                .map(|id| std::array::from_fn(|i| state.velocity[&id][i])),
            secondary: state.position[&secondary],
            secondary_velocity: std::array::from_fn(|i| state.velocity[&secondary][i]),
            secondary_mass: state.shells.model.nodes[&secondary].mass,
            pair_stiffness: face.stiffness,
            gap: 1.5,
            dt: state.previous_dt,
            triangle: face.triangle,
        };
        let original = contact::pair::evaluate_friction_terms(input, 0.1, 1.)?
            .ok_or("missing active IDEL work pair")?
            .0;
        let r = evaluate(input, &original, 0.1, 1.)?;
        sum.potential += r.potential;
        sum.potential_rate += r.potential_rate;
        sum.normal_damping += r.normal_damping;
        sum.friction += r.friction;
        sum.geometric += r.geometric;
        sum.interpolation += r.interpolation;
        sum.nodal_power += r.nodal_power;
        sum.source_potential_difference += r.source_potential_difference;
        sum.arithmetic_power += r.arithmetic_power;
        sum.power_identity_error += r.power_identity_error;
        sum.force_roundoff_ratio = sum.force_roundoff_ratio.max(r.force_roundoff_ratio);
    }
    Ok(sum)
}
