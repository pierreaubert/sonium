//! TYPE25 new triangle impact admission, penetration and boundary/cone filtering.

// Rust guideline compliant 2026-02-21
use super::{
    type25_projection::{TriangleProjection, project_triangle},
    type25_quad_impact::ImpactBoundary,
};

/// Geometry, gaps and intersection state for a new triangular candidate.
#[derive(Debug, Clone, Copy)]
pub struct TriangleImpactInput {
    pub vertices: [[f64; 3]; 3],
    pub point: [f64; 3],
    pub nodal_gaps: [f64; 3],
    pub secondary_gap: f64,
    pub maximum_gap: f64,
    pub minimum_radius: f64,
    pub gap_increment: f64,
    pub shell: bool,
    pub positive_stiffness: bool,
    pub negative_contact_status: bool,
    pub intersections: [bool; 2],
}

/// New-impact diagnostics before side arbitration and force geometry.
#[derive(Debug, Clone, Copy)]
pub struct TriangleImpact {
    pub projection: TriangleProjection,
    pub plane_depth: f64,
    pub admitted: [bool; 2],
    pub in_gap: [bool; 2],
    pub penetration: [f64; 2],
    pub far: [u8; 2],
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn checked(x: f64) -> Result<f64, &'static str> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("TYPE25 new triangle impact overflow")
    }
}

/// Evaluates source new-impact admission and rejection on a triangle.
///
/// Boundaries use source edge columns 0,1,3 for the three triangle edges and
/// corner slots 0,1,2, all in front-face order even for the reverse side.
/// The repeated-intersection flag is source ICONT_R. This precedes side/owner
/// selection, retained-contact processing, history and force assembly.
///
/// # Errors
/// Rejects invalid geometry/gaps, reverse solid intersections, nonfinite
/// boundary data and arithmetic overflow.
pub fn new_triangle_impact(
    input: TriangleImpactInput,
    boundaries: [ImpactBoundary; 2],
    repeated_intersection: bool,
) -> Result<TriangleImpact, &'static str> {
    if input
        .nodal_gaps
        .iter()
        .chain([
            &input.secondary_gap,
            &input.maximum_gap,
            &input.minimum_radius,
        ])
        .any(|x| !x.is_finite() || *x < 0.)
        || !input.gap_increment.is_finite()
        || (!input.shell && input.intersections[1])
    {
        return Err("invalid TYPE25 triangle impact input");
    }
    for boundary in &boundaries {
        if boundary.normals.iter().flatten().any(|x| !x.is_finite())
            || boundary
                .corners
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err("invalid TYPE25 triangle impact boundary");
        }
    }
    let projection = project_triangle(input.vertices, input.point)?;
    let raw = cross(
        sub(input.vertices[0], input.vertices[2]),
        sub(input.vertices[1], input.vertices[2]),
    );
    let inverse = 1. / checked(dot(raw, raw))?.sqrt().max(1e-30);
    let normal = raw.map(|x| x * inverse);
    let depth = checked(dot(sub(input.vertices[2], input.point), normal))?;
    let [b, c] = projection.closest_coordinates;
    let a = 1. - b - c;
    let interpolated = checked(
        input.secondary_gap
            + a * input.nodal_gaps[2]
            + b * input.nodal_gaps[0]
            + c * input.nodal_gaps[1],
    )?;
    let maximum = checked(input.maximum_gap + input.gap_increment)?.max(input.minimum_radius);
    let gap = checked(interpolated + input.gap_increment)?
        .max(input.minimum_radius)
        .min(maximum);
    let squared_gap = checked(gap * gap)?;
    let keep = !(input.shell
        && input.negative_contact_status
        && !input.intersections[0]
        && !input.intersections[1]);
    let near = projection.squared_distance <= squared_gap && keep;
    let in_gap = [
        near && depth <= 0. && !input.intersections[0],
        near && depth >= 0. && !input.intersections[1],
    ];
    let admitted = [
        input.positive_stiffness && (input.intersections[0] || in_gap[0]),
        input.positive_stiffness && input.shell && (input.intersections[1] || in_gap[1]),
    ];
    let mut result = TriangleImpact {
        projection,
        plane_depth: depth,
        admitted,
        in_gap,
        penetration: [0.; 2],
        far: [0; 2],
    };
    for (side, boundary) in boundaries.iter().enumerate() {
        if !admitted[side] {
            continue;
        }
        let side_gap = if side == 0 {
            checked(interpolated.max(input.minimum_radius) + input.gap_increment)?.min(maximum)
        } else {
            gap
        };
        let inward = if side == 0 { depth } else { -depth };
        let mut penetration = checked(if inward > 0. {
            side_gap + inward
        } else {
            side_gap - projection.squared_distance.sqrt()
        })?
        .max(0.);
        if side == 0 && repeated_intersection {
            let radial = sub(input.vertices[0], input.vertices[2]);
            let mut tolerance = 1e-6 * checked(dot(radial, radial))?.max(1e-30);
            if side_gap > 0. {
                tolerance = tolerance.min(checked(side_gap * side_gap)?);
            }
            if checked(penetration * penetration)? > tolerance {
                penetration = 0.;
            }
        }
        let mut far = u8::from(projection.outside_plane_projection);
        if penetration != 0. {
            let plane = std::array::from_fn(|k| input.point[k] + depth * normal[k]);
            let shell_contact = input.shell || input.secondary_gap > 0.;
            let mut outside_free = false;
            for (edge, column) in [0, 1, 3].into_iter().enumerate() {
                let distance = checked(dot(
                    sub(plane, input.vertices[edge]),
                    boundary.normals[column],
                ))?;
                outside_free |= !boundary.neighbors[column] && distance >= input.secondary_gap;
            }
            if outside_free && shell_contact {
                far = 3;
            } else if boundary.corners[..3].iter().filter(|n| n.is_some()).count() == 1 {
                let vertex = boundary.corners[..3]
                    .iter()
                    .position(|n| n.is_some())
                    .unwrap();
                let n = boundary.corners[vertex].unwrap();
                let offset = sub(plane, input.vertices[vertex]);
                let outside = if n.iter().flatten().any(|&x| x != 0.) {
                    let p1 = checked(dot(offset, n[0].map(f64::from)))?;
                    let p2 = checked(dot(offset, n[1].map(f64::from)))?;
                    p1 >= input.secondary_gap && p2 >= input.secondary_gap
                } else {
                    let y = (vertex + 1) % 3;
                    let z = (vertex + 2) % 3;
                    let radial = std::array::from_fn(|k| {
                        2. * input.vertices[vertex][k]
                            - (input.vertices[y][k] + input.vertices[z][k])
                    });
                    let inverse = 1. / checked(dot(radial, radial))?.sqrt().max(1e-20);
                    checked(dot(offset, radial) * inverse)? >= input.secondary_gap
                };
                if outside && shell_contact {
                    far = 3;
                }
            }
            if in_gap[side] && (far == 1 || inward <= 0.) {
                for (edge, column) in [0, 1, 3].into_iter().enumerate() {
                    if !boundary.neighbors[column] {
                        continue;
                    }
                    let direction = cross(
                        boundary.normals[column],
                        sub(input.vertices[(edge + 1) % 3], input.vertices[edge]),
                    );
                    let offset = sub(input.vertices[edge], input.point);
                    let product = checked(dot(offset, offset) * dot(direction, direction))?;
                    let sign = if side == 0 { -1. } else { 1. };
                    let cone =
                        checked(sign * dot(offset, direction) * (1. / product.max(1e-30)).sqrt())?;
                    if cone < -0.01 {
                        far = 2;
                    }
                }
            }
            if (far == 2 && !input.intersections[side]) || far == 3 {
                penetration = 0.;
            }
        }
        result.penetration[side] = penetration;
        result.far[side] = far;
    }
    Ok(result)
}
