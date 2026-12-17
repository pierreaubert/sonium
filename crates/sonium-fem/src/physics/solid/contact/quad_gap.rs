//! Four-triangle finite-gap contact against a quadrilateral shell face.
//!
//! This implements the unfiltered, untied TYPE7 branch used by the friction
//! miniqa. The caller owns candidate search, initial exclusions, and gap and
//! stiffness selection. The four triangles share the arithmetic face center.
//! Velocity interpolation precedes the source's hourglass weight correction;
//! the resulting interpolation power defect is reported rather than hidden.

// Rust guideline compliant 2026-02-21

use super::gap_penalty::{GapContactDamping, GapContactResponse, GapPenalty};

/// Contact forces and accounting for one node against four shell nodes.
#[derive(Clone, Copy, Debug)]
pub struct QuadGapResponse {
    /// Force on the secondary node in global coordinates.
    pub secondary_force: [f64; 3],
    /// Normal part of the secondary force, including normal damping.
    pub secondary_normal_force: [f64; 3],
    /// Equal and opposite forces distributed to the four master nodes.
    pub master_forces: [[f64; 3]; 4],
    /// Force-distribution weights after the TYPE7 hourglass correction.
    pub master_weights: [f64; 4],
    /// Normal overlap into the contact gap.
    pub overlap: f64,
    /// Half the remaining separation divided by the closing normal speed.
    ///
    /// This is the TYPE7 `DTI2` criterion before any timestep scale. A caller
    /// with `/DT/INTER/DEL` or a positive interface `Dtmin` removes the
    /// secondary when this value reaches its prescribed limit. Opening
    /// motion uses the source denominator floor `1e-30`.
    pub kinematic_time_step: f64,
    /// Constitutive energy and dissipation evaluated in the contact frame.
    pub response: GapContactResponse,
    /// Actual nodal power minus the constitutive relative-velocity power.
    pub interpolation_power_defect: f64,
    /// Directional rate of the reported elastic energy for the supplied motion.
    ///
    /// At equal-distance triangle switches this is the forward directional
    /// derivative. Gap and pair stiffness are held constant.
    pub elastic_energy_rate: f64,
    /// Elastic power discrepancy from blending normals of several triangles.
    ///
    /// The elastic energy uses maximum penetration, whereas the force uses a
    /// blended normal. This signed discrepancy is separate from interpolation
    /// and viscous/frictional dissipation; it is not assumed nonnegative.
    pub geometric_power_defect: f64,
}

/// Evaluate a finite-gap node-to-quad contact pair.
///
/// `pair_stiffness` is the assembled TYPE7 stiffness before its factor of one
/// half. The damping mass is the secondary node's lumped mass. Both sides of
/// the face are eligible. Returns `None` when all four triangles are separated.
/// This branch excludes tied, curved, filtered, and thermally coupled contact.
///
/// # Errors
/// Rejects invalid inputs, degenerate fan triangles, and complete gap closure.
#[allow(clippy::too_many_arguments)]
pub fn quad_gap_response(
    master: [[f64; 3]; 4],
    master_velocity: [[f64; 3]; 4],
    secondary: [f64; 3],
    secondary_velocity: [f64; 3],
    secondary_mass: f64,
    pair_stiffness: f64,
    gap: f64,
    damping: GapContactDamping,
) -> Result<Option<QuadGapResponse>, String> {
    let law = GapPenalty::new(0.5 * pair_stiffness, gap)?;
    // Validate damping and mass even when the pair is currently separated.
    law.damped_response(-gap, 0., [0.; 2], secondary_mass, damping)?;
    if !master
        .iter()
        .flatten()
        .chain(master_velocity.iter().flatten())
        .chain(secondary.iter())
        .chain(secondary_velocity.iter())
        .all(|v| v.is_finite())
    {
        return Err("nonfinite quad contact geometry or velocity".into());
    }
    let center = std::array::from_fn(|d| master.iter().map(|x| x[d] * 0.25).sum());
    let center_velocity: [f64; 3] =
        std::array::from_fn(|d| master_velocity.iter().map(|v| v[d] * 0.25).sum());
    let mut weights = [0.; 4];
    let mut normal = [0.; 3];
    let mut overlap: f64 = 0.;
    let mut overlap_rate: f64 = 0.;
    // I7DST3 fan evaluation: barycentric coordinates from edge-normal
    // cross products with the HL closest-feature clamp. An exact
    // closest-point solve selects different features near sharp fan
    // angles and amplifies timestep sensitivity; the source rule is
    // reproduced operation by operation.
    let rel_center: [[f64; 3]; 4] = std::array::from_fn(|i| sub(master[i], center));
    let rel_sec: [[f64; 3]; 4] = std::array::from_fn(|i| sub(master[i], secondary));
    let center_sec = sub(center, secondary);
    let cross_sec: [[f64; 3]; 4] = std::array::from_fn(|i| cross(center_sec, rel_sec[i]));
    let mut al = [0.; 4];
    for i in 0..4 {
        let aaa = 1.0 / dot(rel_center[i], rel_center[i]).max(1e-30);
        al[i] = (-dot(center_sec, rel_center[i]) * aaa).clamp(0., 1.);
    }
    for i in 0..4 {
        let j = (i + 1) % 4;
        let (bary, delta) = fan_triangle(
            center,
            master[i],
            master[j],
            secondary,
            rel_center[i],
            rel_center[j],
            rel_sec[j],
            cross_sec[i],
            cross_sec[j],
            al[i],
            al[j],
        )?;
        let distance = dot(delta, delta).sqrt();
        if distance == 0. {
            return Err("quad contact reaches complete gap closure".into());
        }
        let penetration = (gap - distance).max(0.);
        if penetration > 0. && penetration >= overlap {
            // The closest-point envelope derivative does not need the rate
            // of the minimizing barycentric coordinates, even on an edge.
            let point_velocity = std::array::from_fn(|d| {
                bary[0] * center_velocity[d]
                    + bary[1] * master_velocity[i][d]
                    + bary[2] * master_velocity[j][d]
            });
            let rate = -dot(delta, sub(secondary_velocity, point_velocity)) / distance;
            overlap_rate = if penetration > overlap {
                rate
            } else {
                overlap_rate.max(rate)
            };
            overlap = penetration;
        }
        for d in 0..3 {
            normal[d] += penetration * delta[d] / distance;
        }
        for weight in &mut weights {
            *weight += 0.25 * penetration * bary[0];
        }
        weights[i] += penetration * bary[1];
        weights[j] += penetration * bary[2];
    }
    if overlap == 0. {
        return Ok(None);
    }
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    normal = unit(normal)?;
    let relative: [f64; 3] = std::array::from_fn(|d| {
        secondary_velocity[d]
            - (0..4)
                .map(|i| weights[i] * master_velocity[i][d])
                .sum::<f64>()
    });
    let vn = dot(relative, normal);
    // Construct a stable orthonormal frame, independent of face orientation.
    let axis = if normal[0].abs() < 0.8 {
        [1., 0., 0.]
    } else {
        [0., 1., 0.]
    };
    let t1 = unit(cross(normal, axis))?;
    let t2 = cross(normal, t1);
    let response = law.damped_response(
        overlap,
        vn,
        [dot(relative, t1), dot(relative, t2)],
        secondary_mass,
        damping,
    )?;
    let force = std::array::from_fn(|d| {
        response.normal_force * normal[d]
            + response.tangential_force[0] * t1[d]
            + response.tangential_force[1] * t2[d]
    });
    // i7for3.F applies this correction after computing the relative velocity.
    let correction = (-0.25 * (weights[0] - weights[1] + weights[2] - weights[3]))
        .min(weights[1])
        .min(weights[3])
        .max(-weights[0])
        .max(-weights[2]);
    weights[0] += correction;
    weights[1] -= correction;
    weights[2] += correction;
    weights[3] -= correction;
    let master_forces: [[f64; 3]; 4] = std::array::from_fn(|i| force.map(|f| -weights[i] * f));
    let nodal_power = dot(force, secondary_velocity)
        + (0..4)
            .map(|i| dot(master_forces[i], master_velocity[i]))
            .sum::<f64>();
    Ok(Some(QuadGapResponse {
        secondary_force: force,
        secondary_normal_force: normal.map(|component| component * response.normal_force),
        master_forces,
        master_weights: weights,
        overlap,
        kinematic_time_step: 0.5 * (gap - overlap) / (-vn).max(1e-30),
        response,
        interpolation_power_defect: nodal_power - dot(force, relative),
        elastic_energy_rate: response.elastic.force * overlap_rate,
        geometric_power_defect: response.elastic.force * (vn + overlap_rate),
    }))
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| a[d] - b[d])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: [f64; 3]) -> Result<[f64; 3], String> {
    let length = dot(a, a).sqrt();
    if !length.is_finite() || length <= 0. {
        return Err("degenerate quad contact direction".into());
    }
    Ok(a.map(|v| v / length))
}

/// One I7DST3 fan triangle: barycentric coordinates of the secondary
/// projection from edge-normal cross products, with the source HL
/// closest-feature clamp. Returns `(bary, secondary - closest)` with
/// `bary = [center, a, b]`.
#[allow(clippy::too_many_arguments)]
fn fan_triangle(
    center: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    secondary: [f64; 3],
    rel_a: [f64; 3],
    rel_b: [f64; 3],
    rel_sec_b: [f64; 3],
    cross_a: [f64; 3],
    cross_b: [f64; 3],
    al_a: f64,
    al_b: f64,
) -> Result<([f64; 3], [f64; 3]), String> {
    let s = cross(rel_a, rel_b);
    let determinant = dot(s, s);
    if !determinant.is_finite()
        || determinant <= f64::EPSILON * dot(rel_a, rel_a) * dot(rel_b, rel_b)
    {
        return Err("degenerate quad contact fan triangle".into());
    }
    let s2 = 1.0 / determinant.max(1e-30);
    let (mut lb, mut lc) = (-dot(s, cross_b) * s2, dot(s, cross_a) * s2);
    let hlb = lb * lb.abs() / dot(rel_b, rel_b).max(1e-30);
    let hlc = lc * lc.abs() / dot(rel_a, rel_a).max(1e-30);
    let la = 1.0 - lb - lc;
    let edge = sub(b, a);
    let hla = la * la.abs() / dot(edge, edge).max(1e-30);
    if la < 0.0 && hla <= hlb && hla <= hlc {
        lb = (dot(rel_sec_b, edge) / dot(edge, edge).max(1e-30)).clamp(0., 1.);
        lc = 1.0 - lb;
    } else if lb < 0.0 && hlb <= hlc && hlb <= hla {
        lb = 0.0;
        lc = al_b;
    } else if lc < 0.0 && hlc <= hla && hlc <= hlb {
        lc = 0.0;
        lb = al_a;
    }
    let closest: [f64; 3] = std::array::from_fn(|d| center[d] + lb * rel_a[d] + lc * rel_b[d]);
    let delta = sub(secondary, closest);
    if !delta.iter().all(|v| v.is_finite()) {
        return Err("nonfinite quad contact fan evaluation".into());
    }
    Ok(([1.0 - lb - lc, lb, lc], delta))
}

// Minimize squared distance on the triangle: interior projection plus its
// three closed edges. This also covers vertices without special-case regions.
#[allow(dead_code)]
fn closest_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), String> {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let aa = dot(ab, ab);
    let cc = dot(ac, ac);
    let bb = dot(ab, ac);
    let normal = cross(ab, ac);
    let determinant = dot(normal, normal);
    if !determinant.is_finite() || determinant <= f64::EPSILON * aa * cc {
        return Err("degenerate quad contact fan triangle".into());
    }
    let v = (cc * dot(ap, ab) - bb * dot(ap, ac)) / determinant;
    let w = (aa * dot(ap, ac) - bb * dot(ap, ab)) / determinant;
    if v >= 0. && w >= 0. && v + w <= 1. {
        // The face separation is purely normal. Reconstructing the closest
        // point from barycentric coordinates adds cancellation noise to its
        // tangential components, especially near a large triangle's vertex.
        let height_scale = dot(ap, normal) / determinant;
        return Ok(([1. - v - w, v, w], normal.map(|n| n * height_scale)));
    }
    let vertices = [a, b, c];
    let mut best = [0.; 3];
    let mut best_delta = [0.; 3];
    let mut best_distance = f64::INFINITY;
    for i in 0..3 {
        let mut i = i;
        let mut j = (i + 1) % 3;
        // Use the nearer endpoint so a tiny offset near a vertex is not
        // reconstructed by subtracting two nearly equal full edge lengths.
        if dot(sub(p, vertices[j]), sub(p, vertices[j]))
            < dot(sub(p, vertices[i]), sub(p, vertices[i]))
        {
            std::mem::swap(&mut i, &mut j);
        }
        let edge = sub(vertices[j], vertices[i]);
        let fraction = (dot(sub(p, vertices[i]), edge) / dot(edge, edge)).clamp(0., 1.);
        let relative = sub(p, vertices[i]);
        let delta = std::array::from_fn(|d| (-fraction).mul_add(edge[d], relative[d]));
        // Every edge shares the same normal separation. Compare only the
        // in-plane distance, otherwise its tiny differences can disappear
        // when added to a much larger squared normal gap.
        let in_plane = cross(delta, normal);
        let distance = dot(in_plane, in_plane) / determinant;
        if distance < best_distance {
            best_distance = distance;
            best = [0.; 3];
            best[i] = 1. - fraction;
            best[j] = fraction;
            best_delta = delta;
        }
    }
    Ok((best, best_delta))
}

#[cfg(test)]
mod tests {
    use super::*;
    const MASTER: [[f64; 3]; 4] = [
        [-10., 10., 0.],
        [10., 10., 0.],
        [10., -10., 0.],
        [-10., -10., 0.],
    ];
    const DAMPING: GapContactDamping = GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: 1.,
        friction: 0.2,
    };

    #[test]
    fn triangle_separation_preserves_small_offsets_near_a_vertex() {
        let a = [0.; 3];
        let b = [10., 10., 0.];
        let c = [10., -10., 0.];
        let (_, face_delta) = closest_triangle([3e-5, 1e-15, 0.00445], a, b, c).unwrap();
        assert_eq!(&face_delta[..2], &[0., 0.]);
        assert!((face_delta[2] - 0.00445).abs() < 1e-18);
        // Outside the fan triangle, the nearest point lies on its upper edge.
        let (_, edge_delta) = closest_triangle([0., 2e-15, 0.00445], a, b, c).unwrap();
        assert!((edge_delta[0] + 1e-15).abs() < 1e-30);
        assert!((edge_delta[1] - 1e-15).abs() < 1e-30);
        // Reversing the triangle must not lose the near-vertex displacement.
        let (_, reversed) = closest_triangle([0., 2e-15, 0.00445], a, c, b).unwrap();
        assert!((reversed[0] - edge_delta[0]).abs() < 1e-30);
        assert!((reversed[1] - edge_delta[1]).abs() < 1e-30);
    }

    #[test]
    fn quad_gap_blended_normal_can_amplify_lateral_perturbations() {
        // This is a property of the source-shaped force law, not a stable
        // planar penalty: near the fan center its blended normal can push
        // a node farther away from the symmetry plane after a perturbation.
        let force = |y| {
            quad_gap_response(
                MASTER,
                [[0.; 3]; 4],
                [0.00003, y, 0.00445],
                [0.; 3],
                0.0225,
                945000013.5,
                0.0045,
                DAMPING,
            )
            .unwrap()
            .unwrap()
            .secondary_force[1]
        };
        let h = 1e-8;
        let plus = force(h);
        let minus = force(-h);
        let tangent = (plus - minus) / (2. * h);
        assert!(plus > 0. && minus < 0.);
        assert!((plus + minus).abs() < 1e-7 * plus.abs());
        assert!(tangent > 1e6);
        assert!((force(0.5 * h) - force(-0.5 * h)) / (h * tangent) > 0.999);
        eprintln!(
            "TYPE7 lateral force derivative={tangent:e} N/m, undamped growth rate={:e} /s",
            (tangent / 0.0225).sqrt()
        );
    }

    #[test]
    fn quad_gap_force_balance_and_fixed_master_power() {
        for p in [[0., 0., 0.004], [0.05, 0.05, 0.004], [10.001, 0., 0.003]] {
            let velocity = [2., -1., -0.3];
            let r = quad_gap_response(
                MASTER,
                [[0.; 3]; 4],
                p,
                velocity,
                0.0225,
                9.45e8,
                0.0045,
                DAMPING,
            )
            .unwrap()
            .unwrap();
            for d in 0..3 {
                let balance =
                    r.secondary_force[d] + r.master_forces.iter().map(|f| f[d]).sum::<f64>();
                assert!(balance.abs() < 1e-9 * r.response.normal_force.abs());
            }
            assert!(r.interpolation_power_defect.abs() < 1e-8);
            assert!(r.response.friction_dissipation > 0.);
        }
        let r = quad_gap_response(
            MASTER,
            [[0.; 3]; 4],
            [0., 0., 0.004],
            [2., -1., -0.3],
            0.0225,
            9.45e8,
            0.0045,
            DAMPING,
        )
        .unwrap()
        .unwrap();
        let power = dot(r.secondary_force, [2., -1., -0.3]);
        let storage_rate = r.response.elastic.force * 0.3;
        assert!(
            (power
                + storage_rate
                + r.response.normal_dissipation
                + r.response.friction_dissipation)
                .abs()
                < 1e-7
        );
    }

    #[test]
    fn quad_gap_reports_hourglass_interpolation_power() {
        // Only the east fan triangle is within the gap. Its barycentric
        // coordinates are [0.997, 0.0025, 0.0005]. Consequently the raw
        // interpolated master velocity is -0.0002 Z. The hourglass correction
        // annihilates this alternating mode in the force distribution.
        let velocity = [[0., 0., 0.1], [0., 0., -0.1], [0., 0., 0.1], [0., 0., -0.1]];
        let r = quad_gap_response(
            MASTER,
            velocity,
            [0.03, 0.02, 0.004],
            [0.; 3],
            0.0225,
            9.45e8,
            0.0045,
            DAMPING,
        )
        .unwrap()
        .unwrap();
        let nodal_power: f64 = r
            .master_forces
            .iter()
            .zip(velocity)
            .map(|(force, v)| dot(*force, v))
            .sum();
        assert!(nodal_power.abs() < 1e-9);
        let expected_defect = -r.response.normal_force * 0.0002;
        assert!(expected_defect.abs() > 1.);
        assert!((r.interpolation_power_defect / expected_defect - 1.).abs() < 1e-10);
    }

    #[test]
    fn quad_gap_blended_normal_energy_rate_matches_geometry_derivative() {
        // Close to a fan boundary, more than one triangle contributes to the
        // force normal, but only the nearest controls the stored potential.
        let p = [0.002, 0.001, 0.004];
        let velocity = [2., -1., -0.3];
        let mv = [[0., 0., 0.02], [0.01, 0., -0.01], [0., -0.01, 0.], [0.; 3]];
        let evaluate = |h: f64| {
            let master =
                std::array::from_fn(|i| std::array::from_fn(|d| MASTER[i][d] + h * mv[i][d]));
            let secondary = std::array::from_fn(|d| p[d] + h * velocity[d]);
            quad_gap_response(
                master, mv, secondary, velocity, 0.0225, 9.45e8, 0.0045, DAMPING,
            )
            .unwrap()
            .unwrap()
        };
        let response = evaluate(0.);
        let h = 1e-8;
        let derivative =
            (evaluate(h).response.elastic.energy - evaluate(-h).response.elastic.energy) / (2. * h);
        assert!((derivative / response.elastic_energy_rate - 1.).abs() < 1e-7);
        assert!(response.geometric_power_defect.abs() > 1.);
        let nodal_power = dot(response.secondary_force, velocity)
            + response
                .master_forces
                .iter()
                .zip(mv)
                .map(|(f, v)| dot(*f, v))
                .sum::<f64>();
        let remainder = nodal_power
            + derivative
            + response.response.normal_dissipation
            + response.response.friction_dissipation
            - response.interpolation_power_defect
            - response.geometric_power_defect;
        assert!(remainder.abs() < 1e-6 * response.elastic_energy_rate.abs());
    }

    #[test]
    fn quad_gap_frame_invariance_and_invalid_geometry() {
        let p = [0.03, 0.02, 0.004];
        let v = [2., -1., -0.3];
        let original =
            quad_gap_response(MASTER, [[0.; 3]; 4], p, v, 0.0225, 9.45e8, 0.0045, DAMPING)
                .unwrap()
                .unwrap();
        let rotate = |x: [f64; 3]| [x[2], x[0], x[1]];
        let shifted = |x: [f64; 3]| {
            let y = rotate(x);
            [y[0] + 1., y[1] - 2., y[2] + 3.]
        };
        let moved = quad_gap_response(
            MASTER.map(shifted),
            [[0.; 3]; 4],
            shifted(p),
            rotate(v),
            0.0225,
            9.45e8,
            0.0045,
            DAMPING,
        )
        .unwrap()
        .unwrap();
        for (a, b) in moved
            .secondary_force
            .into_iter()
            .zip(rotate(original.secondary_force))
        {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(
            quad_gap_response(
                MASTER,
                [[0.; 3]; 4],
                [0., 0., 0.005],
                v,
                0.0225,
                9.45e8,
                0.0045,
                DAMPING
            )
            .unwrap()
            .is_none()
        );
        assert!(
            quad_gap_response(
                MASTER,
                [[0.; 3]; 4],
                [0., 0., 0.],
                v,
                0.0225,
                9.45e8,
                0.0045,
                DAMPING
            )
            .is_err()
        );
        assert!(
            quad_gap_response(
                [[0.; 3]; 4],
                [[0.; 3]; 4],
                p,
                v,
                0.0225,
                9.45e8,
                0.0045,
                DAMPING
            )
            .is_err()
        );
    }
}
