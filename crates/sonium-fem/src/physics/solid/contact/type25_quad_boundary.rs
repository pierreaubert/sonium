//! TYPE25 quadrilateral boundary selection and complete post-projection geometry.

// Rust guideline compliant 2026-02-21
use super::{
    type25_quad_geometry::{QuadGeometry, QuadGeometryInput, quadrilateral_geometry},
    type25_shell_boundary::{BoundaryCorrection, ShellBoundaryInput, correct_shell_boundary},
};

/// Boundary inputs on a selected quadrilateral subtriangle.
#[derive(Debug, Clone, Copy)]
pub struct QuadBoundaryInput {
    pub geometry: QuadGeometryInput,
    /// Source LBOUND!=0 supplies Some, including a pair of zero corner normals.
    pub corners: [Option<[[f32; 3]; 2]>; 4],
    pub shape: u8,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Evaluates quadrilateral geometry including source shell free-edge/corner correction.
///
/// The selected subtriangle and closest-point coordinates must already be
/// resolved by contact search. Free edges take precedence. At a shared edge,
/// exactly one boundary endpoint enables corner selection; two boundary
/// endpoints leave the general result unchanged. Corner sums occur in f32
/// before f64 normalization. Zero corner pairs use the source centroid-to-
/// vertex fallback. This precedes history adjustment and force assembly.
///
/// # Errors
/// Rejects invalid geometry/shape modes, nonfinite corner normals, and overflow.
pub fn quadrilateral_contact(p: QuadBoundaryInput) -> Result<QuadGeometry, &'static str> {
    if !(1..=3).contains(&p.shape)
        || p.corners
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 quadrilateral boundary input");
    }
    let g = p.geometry;
    let mut result = quadrilateral_geometry(g)?;
    if !(g.shell || g.secondary_gap > 0.) {
        return Ok(result);
    }
    let i = g.subtriangle;
    let j = (i + 1) % 4;
    let selected = if !g.has_neighbor {
        let offset = std::array::from_fn(|k| result.plane_projection[k] - g.vertices[i][k]);
        Some((g.edge_bisector, dot(offset, g.edge_bisector)))
    } else {
        let corner = match (p.corners[i], p.corners[j]) {
            (Some(n), None) => Some((i, n)),
            (None, Some(n)) => Some((j, n)),
            _ => None,
        };
        if let Some((vertex, normals)) = corner {
            let offset =
                std::array::from_fn(|k| result.plane_projection[k] - g.vertices[vertex][k]);
            let normal = if normals.iter().flatten().any(|v| *v != 0.) {
                let n0 = normals[0].map(f64::from);
                let n1 = normals[1].map(f64::from);
                let p0 = dot(offset, n0);
                let p1 = dot(offset, n1);
                if !p0.is_finite() || !p1.is_finite() {
                    return Err("TYPE25 corner projection overflow");
                }
                if p0 < g.secondary_gap && p1 < g.secondary_gap {
                    let sum: [f64; 3] =
                        std::array::from_fn(|k| f64::from(normals[0][k] + normals[1][k]));
                    let length = dot(sum, sum).sqrt();
                    if !length.is_finite() {
                        return Err("TYPE25 corner sum overflow");
                    }
                    let inverse = 1. / length.max(1e-30);
                    Some(sum.map(|v| v * inverse))
                } else if p0 < g.secondary_gap {
                    Some(n0)
                } else if p1 < g.secondary_gap {
                    Some(n1)
                } else {
                    None
                }
            } else {
                let center: [f64; 3] = std::array::from_fn(|k| {
                    0.25 * (g.vertices[0][k]
                        + g.vertices[1][k]
                        + g.vertices[2][k]
                        + g.vertices[3][k])
                });
                let v = std::array::from_fn(|k| g.vertices[vertex][k] - center[k]);
                let length = dot(v, v).sqrt();
                let inverse = 1. / length.max(1e-20);
                let projection = dot(offset, v) * inverse;
                if !length.is_finite() || !projection.is_finite() {
                    return Err("TYPE25 corner fallback overflow");
                }
                if projection < g.secondary_gap {
                    Some(v.map(|x| x * inverse))
                } else {
                    None
                }
            };
            normal.map(|n| (n, dot(offset, n)))
        } else {
            None
        }
    };
    if let Some((normal, distance)) = selected {
        let corrected = correct_shell_boundary(ShellBoundaryInput {
            shape: p.shape,
            secondary: g.secondary,
            closest: result.closest,
            plane_projection: result.plane_projection,
            face_normal: result.face_normal,
            boundary_normal: normal,
            plane_depth: result.plane_depth,
            boundary_distance: distance,
            gap: result.contact.gap,
            secondary_gap: g.secondary_gap,
            initial: BoundaryCorrection {
                normal: result.contact.normal,
                penetration: result.contact.penetration,
            },
        })?;
        result.contact.normal = corrected.normal;
        result.contact.penetration = corrected.penetration;
    }
    Ok(result)
}
