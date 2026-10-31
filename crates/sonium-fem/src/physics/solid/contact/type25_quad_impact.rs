//! TYPE25 new quadrilateral impact penetration and boundary/cone filtering.

// Rust guideline compliant 2026-02-21
use super::type25_quad_projection::{QuadAdmission, QuadAdmissionInput, admit_quadrilateral};

/// One side's boundary data, indexed in the front face's node/edge order.
#[derive(Debug, Clone, Copy)]
pub struct ImpactBoundary {
    pub neighbors: [bool; 4],
    /// Widened source edge normals; reverse-side normals are already reordered.
    pub normals: [[f64; 3]; 4],
    pub corners: [Option<[[f32; 3]; 2]>; 4],
}

/// A projected candidate after new-impact penetration and rejection rules.
#[derive(Debug, Clone, Copy)]
pub struct QuadImpact {
    pub admission: QuadAdmission,
    pub penetration: [f64; 2],
    /// Source FAR flags; two means cone rejection, three means boundary rejection.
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
        Err("TYPE25 new quad impact overflow")
    }
}

/// Evaluates new-impact penetration and source boundary/cone rejection.
///
/// Boundary data for both sides must use front-face indexing. Intersection
/// detection precedes this call. A true repeated-intersection flag represents
/// source ICONT_R and enables its front-side high-penetration exclusion.
/// The result precedes side arbitration, history updates, and force geometry.
///
/// # Errors
/// Rejects invalid admission inputs, nonfinite boundary data or arithmetic overflow.
pub fn new_quadrilateral_impact(
    input: QuadAdmissionInput,
    boundaries: [ImpactBoundary; 2],
    repeated_intersection: bool,
) -> Result<QuadImpact, &'static str> {
    for side in &boundaries {
        if side.normals.iter().flatten().any(|x| !x.is_finite())
            || side
                .corners
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err("invalid TYPE25 new quad boundary");
        }
    }
    let admission = admit_quadrilateral(input)?;
    let center: [f64; 3] = std::array::from_fn(|k| {
        0.25 * (input.vertices[0][k]
            + input.vertices[1][k]
            + input.vertices[2][k]
            + input.vertices[3][k])
    });
    let center_gap = 0.25
        * (input.nodal_gaps[0] + input.nodal_gaps[1] + input.nodal_gaps[2] + input.nodal_gaps[3]);
    let mut result = QuadImpact {
        admission,
        penetration: [0.; 2],
        far: [0; 2],
    };
    for (side, boundary) in boundaries.iter().enumerate() {
        let Some(i) = admission.subtriangles[side] else {
            continue;
        };
        let j = (i + 1) % 4;
        let projection = admission.projection.triangles[i];
        let depth = admission.projection.plane_depths[i];
        let [b, c] = projection.closest_coordinates;
        let a = 1. - b - c;
        // Front and reverse source paths deliberately place DGAPLOAD differently.
        let gap = if side == 0 {
            checked(
                (input.secondary_gap
                    + a * center_gap
                    + b * input.nodal_gaps[i]
                    + c * input.nodal_gaps[j])
                    .max(input.minimum_radius)
                    + input.gap_increment,
            )?
            .min((input.maximum_gap + input.gap_increment).max(input.minimum_radius))
        } else {
            admission.gaps[i]
        };
        let inward_depth = if side == 0 { depth } else { -depth };
        let mut penetration = checked(if inward_depth > 0. {
            gap + inward_depth
        } else {
            gap - projection.squared_distance.sqrt()
        })?
        .max(0.);
        if side == 0 && repeated_intersection {
            let radial = sub(input.vertices[i], center);
            let first = sub(input.vertices[0], center);
            // Preserve source X0N(I,IT)*X0N(I,1), including its asymmetric X term.
            let scale =
                checked(radial[0] * first[0] + radial[1] * radial[1] + radial[2] * radial[2])?
                    .max(1e-30);
            let mut tolerance = 1e-6 * scale;
            if gap > 0. {
                tolerance = tolerance.min(checked(gap * gap)?);
            }
            if checked(penetration * penetration)? > tolerance {
                penetration = 0.;
            }
        }
        let mut far = u8::from(projection.outside_plane_projection);
        if penetration != 0. {
            let raw = cross(
                sub(input.vertices[i], center),
                sub(input.vertices[j], center),
            );
            let inverse = 1. / checked(dot(raw, raw))?.sqrt().max(1e-30);
            let normal = raw.map(|x| x * inverse);
            let plane: [f64; 3] = std::array::from_fn(|k| input.point[k] + depth * normal[k]);
            let shell_contact = input.shell || input.secondary_gap > 0.;
            if !boundary.neighbors[i] {
                if checked(dot(sub(plane, input.vertices[i]), boundary.normals[i]))?
                    >= input.secondary_gap
                    && shell_contact
                {
                    far = 3;
                }
            } else {
                let corner = match (boundary.corners[i], boundary.corners[j]) {
                    (Some(n), None) => Some((i, n)),
                    (None, Some(n)) => Some((j, n)),
                    _ => None,
                };
                if let Some((v, n)) = corner {
                    let offset = sub(plane, input.vertices[v]);
                    let outside = if n.iter().flatten().any(|&x| x != 0.) {
                        let p1 = checked(dot(offset, n[0].map(f64::from)))?;
                        let p2 = checked(dot(offset, n[1].map(f64::from)))?;
                        p1 >= input.secondary_gap && p2 >= input.secondary_gap
                    } else {
                        let radial = sub(input.vertices[v], center);
                        let inverse = 1. / checked(dot(radial, radial))?.sqrt().max(1e-20);
                        checked(dot(offset, radial) * inverse)? >= input.secondary_gap
                    };
                    if outside && shell_contact {
                        far = 3;
                    }
                }
            }
            if admission.in_gap[side][i] && (far == 1 || inward_depth <= 0.) {
                let direction = cross(
                    boundary.normals[i],
                    sub(input.vertices[j], input.vertices[i]),
                );
                let offset = sub(input.vertices[i], input.point);
                let product = checked(dot(offset, offset) * dot(direction, direction))?;
                let sign = if side == 0 { -1. } else { 1. };
                let cone =
                    checked(sign * dot(offset, direction) * (1. / product.max(1e-30)).sqrt())?;
                if cone < -0.01 {
                    far = 2;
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
