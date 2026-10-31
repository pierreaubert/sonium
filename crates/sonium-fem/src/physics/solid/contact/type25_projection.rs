//! TYPE25 closest-point coordinates for a selected solid triangle.
//!
//! Uses I25DST3_1's signed squared barycentric distances for sharp corners.
//! Candidate admission, gap tests and impact selection remain separate.

// Rust guideline compliant 2026-02-21
/// Plane and closest-point coordinates in source LB/LC order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleProjection {
    pub plane_coordinates: [f64; 2],
    pub closest_coordinates: [f64; 2],
    pub squared_distance: f64,
    /// Source FAR=1 preliminary test, before shell/boundary corrections.
    pub outside_plane_projection: bool,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Projects a secondary point using the original triangle edge/corner rule.
///
/// The third vertex is the source triangle center. Barycentric coordinates
/// map to vertices 1, 2, 3 as LB, LC, 1-LB-LC. The method preserves the
/// source's distinct 1e-30 radial and 1e-20 edge denominator floors.
///
/// # Errors
/// Rejects nonfinite coordinates, degenerate triangles, or arithmetic overflow.
pub fn project_triangle(
    vertices: [[f64; 3]; 3],
    point: [f64; 3],
) -> Result<TriangleProjection, &'static str> {
    if vertices
        .iter()
        .flatten()
        .chain(&point)
        .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 projection coordinates");
    }
    let u = sub(vertices[0], vertices[2]);
    let v = sub(vertices[1], vertices[2]);
    let origin = sub(vertices[2], point);
    let p1 = sub(vertices[0], point);
    let p2 = sub(vertices[1], point);
    let raw_normal = cross(u, v);
    let norm = dot(raw_normal, raw_normal).sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err("degenerate TYPE25 projection triangle");
    }
    let inverse = 1. / norm.max(1e-30);
    let normal = raw_normal.map(|v| v * inverse);
    let b = -dot(normal, cross(origin, p2)) * inverse;
    let c = dot(normal, cross(origin, p1)) * inverse;
    let radial1 = 1. / dot(u, u).max(1e-30);
    let radial2 = 1. / dot(v, v).max(1e-30);
    let hc = c * c.abs() * radial1;
    let hb = b * b.abs() * radial2;
    let al1 = (-dot(origin, u) * radial1).clamp(0., 1.);
    let al2 = (-dot(origin, v) * radial2).clamp(0., 1.);
    let edge = sub(vertices[1], vertices[0]);
    let edge_inverse = 1. / dot(edge, edge).max(1e-20);
    let a = 1. - b - c;
    let ha = a * a.abs() * edge_inverse;
    let (mut bp, mut cp) = (b, c);
    if a < 0. && ha <= hb && ha <= hc {
        bp = (dot(p2, edge) * edge_inverse).clamp(0., 1.);
        cp = 1. - bp;
    } else if b < 0. && hb <= hc && hb <= ha {
        bp = 0.;
        cp = al2;
    } else if c < 0. && hc <= ha && hc <= hb {
        cp = 0.;
        bp = al1;
    }
    let ap = 1. - bp - cp;
    let projection =
        std::array::from_fn(|i| ap * vertices[2][i] + bp * vertices[0][i] + cp * vertices[1][i]);
    let delta = sub(point, projection);
    let squared_distance = dot(delta, delta);
    if [b, c, bp, cp, ha, hb, hc, squared_distance]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("TYPE25 projection overflow");
    }
    Ok(TriangleProjection {
        plane_coordinates: [b, c],
        closest_coordinates: [bp, cp],
        squared_distance,
        outside_plane_projection: b < -0.001 || c < -0.001 || b + c > 1.001,
    })
}

/// Preliminary solid-triangle projection and edge-cone admission diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidCandidateProjection {
    pub projection: TriangleProjection,
    /// Positive depth into the oriented face, before normal interpolation.
    pub plane_depth: f64,
    /// Source FAR slots 1,2,3; 2 rejects the candidate's penetration.
    pub far: [u8; 3],
    /// Source signed cone coordinates; absent when that edge was not checked.
    pub cone_sides: [Option<f64>; 3],
}

impl SolidCandidateProjection {
    /// Reports whether the cone rules permit further contact evaluation.
    ///
    /// Gap/penetration, neighbor exclusions and impact ownership still apply.
    pub fn cone_allows_contact(&self) -> bool {
        !self.far.contains(&2)
    }
}

/// Projects a solid candidate and applies original adjacent-edge cone tests.
///
/// Bisectors are widened source edge columns 1,2,4, without the extra column-5
/// renormalization used by the force geometry. Exact zero bisectors are valid.
/// The cone test runs only for an outside plane projection or nonpositive
/// inward depth, and only on edges with a selected neighbor. The cutoff is
/// strictly -0.01 (source ZEP01). Shell free-boundary rules are not included.
///
/// # Errors
/// Rejects invalid projection input, nonfinite bisectors, and arithmetic overflow.
pub fn project_solid_candidate(
    vertices: [[f64; 3]; 3],
    point: [f64; 3],
    edge_bisectors: [[f64; 3]; 3],
    has_neighbor: [bool; 3],
) -> Result<SolidCandidateProjection, &'static str> {
    if edge_bisectors.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid TYPE25 cone bisector");
    }
    let projection = project_triangle(vertices, point)?;
    let cross_normal = cross(sub(vertices[0], vertices[2]), sub(vertices[1], vertices[2]));
    let inverse = 1. / dot(cross_normal, cross_normal).sqrt().max(1e-30);
    let normal = cross_normal.map(|v| v * inverse);
    let plane_depth = dot(sub(vertices[2], point), normal);
    let mut far = [u8::from(projection.outside_plane_projection), 0, 0];
    let mut cone_sides = [None; 3];
    if projection.outside_plane_projection || plane_depth <= 0. {
        for edge in 0..3 {
            if !has_neighbor[edge] {
                continue;
            }
            let direction = sub(vertices[(edge + 1) % 3], vertices[edge]);
            let inward = cross(edge_bisectors[edge], direction);
            let offset = sub(vertices[edge], point);
            let product = dot(offset, offset) * dot(inward, inward);
            let side = -dot(offset, inward) * (1. / product.max(1e-30)).sqrt();
            if !product.is_finite() || !side.is_finite() {
                return Err("TYPE25 cone calculation overflow");
            }
            cone_sides[edge] = Some(side);
            if side < -0.01 {
                far[edge] = 2;
            }
        }
    }
    if !plane_depth.is_finite() {
        return Err("TYPE25 plane depth overflow");
    }
    Ok(SolidCandidateProjection {
        projection,
        plane_depth,
        far,
        cone_sides,
    })
}
