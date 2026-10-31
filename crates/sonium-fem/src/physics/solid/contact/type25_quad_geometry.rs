//! General TYPE25 quadrilateral force geometry, before boundary corrections.

// Rust guideline compliant 2026-02-21
use super::type25_geometry::TriangleGeometry;

/// A selected centroid subtriangle with resolved closest-point coordinates.
#[derive(Debug, Clone, Copy)]
pub struct QuadGeometryInput {
    pub vertices: [[f64; 3]; 4],
    pub secondary: [f64; 3],
    /// Zero-based source subtriangle: edge (i, i+1) and the face centroid.
    pub subtriangle: usize,
    /// Source LB/LC for the two edge nodes; centroid weight is 1-LB-LC.
    pub projected_coordinates: [f64; 2],
    pub nodal_gaps: [f64; 4],
    pub secondary_gap: f64,
    pub maximum_gap: f64,
    pub shell: bool,
    pub has_neighbor: bool,
    pub edge_bisector: [f64; 3],
}

/// General geometry and the plane quantities needed by shell boundary correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadGeometry {
    pub contact: TriangleGeometry,
    pub face_normal: [f64; 3],
    pub closest: [f64; 3],
    pub plane_projection: [f64; 3],
    pub plane_depth: f64,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(v: [f64; 3]) -> [f64; 3] {
    let inverse = 1. / dot(v, v).sqrt().max(1e-30);
    v.map(|x| x * inverse)
}

/// Computes source quadrilateral gap, normal, penetration and four nodal weights.
///
/// Recomputes the centroid and subtriangle normal in f64. Inward normal
/// blending uses the 0.025 centroid-weight band and a 45-degree bound, except
/// at an unpaired shell edge. Outward distance uses the source 0.001 threshold.
/// This is the general case only; shell boundary/corner correction must follow.
///
/// # Errors
/// Rejects invalid subtriangle indices, projected coordinates, negative gaps,
/// nonfinite inputs and arithmetic overflow. Degenerate source normals remain zero.
pub fn quadrilateral_geometry(p: QuadGeometryInput) -> Result<QuadGeometry, &'static str> {
    let [b, c] = p.projected_coordinates;
    let a = 1. - b - c;
    if p.subtriangle >= 4
        || [a, b, c].iter().any(|v| !v.is_finite() || *v < 0.)
        || p.vertices
            .iter()
            .flatten()
            .chain(&p.secondary)
            .chain(&p.edge_bisector)
            .any(|v| !v.is_finite())
        || p.nodal_gaps
            .iter()
            .chain([p.secondary_gap, p.maximum_gap].iter())
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid TYPE25 quadrilateral geometry input");
    }
    let i = p.subtriangle;
    let j = (i + 1) % 4;
    let center: [f64; 3] = std::array::from_fn(|k| {
        0.25 * (p.vertices[0][k] + p.vertices[1][k] + p.vertices[2][k] + p.vertices[3][k])
    });
    let u: [f64; 3] = std::array::from_fn(|k| p.vertices[i][k] - center[k]);
    let v: [f64; 3] = std::array::from_fn(|k| p.vertices[j][k] - center[k]);
    let raw = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    if !dot(raw, raw).is_finite() {
        return Err("TYPE25 quadrilateral normal overflow");
    }
    let face_normal = unit(raw);
    let center_gap = 0.25 * (p.nodal_gaps[0] + p.nodal_gaps[1] + p.nodal_gaps[2] + p.nodal_gaps[3]);
    let raw_gap = p.secondary_gap + a * center_gap + b * p.nodal_gaps[i] + c * p.nodal_gaps[j];
    let gap = raw_gap.min(p.maximum_gap);
    let plane_depth = dot(
        std::array::from_fn(|k| center[k] - p.secondary[k]),
        face_normal,
    );
    let closest: [f64; 3] =
        std::array::from_fn(|k| a * center[k] + b * p.vertices[i][k] + c * p.vertices[j][k]);
    let plane_projection = std::array::from_fn(|k| p.secondary[k] + plane_depth * face_normal[k]);
    let (normal, penetration, distance) = if plane_depth <= 0. {
        let direction = std::array::from_fn(|k| p.secondary[k] - closest[k]);
        let distance = dot(direction, direction).sqrt();
        let normal = if distance > 1e-3 {
            let inverse = 1. / distance;
            direction.map(|x| x * inverse)
        } else {
            face_normal
        };
        (normal, (gap - distance).max(0.), distance)
    } else {
        let mut normal = face_normal;
        if a < 0.025 && (p.has_neighbor || !(p.shell || p.secondary_gap > 0.)) {
            let mut edge = p.edge_bisector;
            let alignment = dot(face_normal, edge);
            let squared = dot(edge, edge);
            if !alignment.is_finite() || !squared.is_finite() {
                return Err("TYPE25 quadrilateral bisector overflow");
            }
            if alignment < 0. || 2. * alignment * alignment < squared {
                let shift = (squared - alignment * alignment).max(0.).sqrt() - alignment;
                edge = std::array::from_fn(|k| edge[k] + shift * face_normal[k]);
            }
            if !dot(edge, edge).is_finite() {
                return Err("TYPE25 quadrilateral bounded normal overflow");
            }
            edge = unit(edge);
            let s = a / 0.025;
            normal = unit(std::array::from_fn(|k| {
                (1. - s) * edge[k] + s * face_normal[k]
            }));
        }
        (normal, (gap + plane_depth).max(0.), plane_depth)
    };
    let mut weights = [0.25 * a; 4];
    weights[i] += b;
    weights[j] += c;
    let contact = TriangleGeometry {
        normal,
        weights,
        gap,
        penetration,
        distance,
    };
    if !raw_gap.is_finite()
        || !plane_depth.is_finite()
        || !distance.is_finite()
        || !penetration.is_finite()
        || normal
            .iter()
            .chain(&closest)
            .chain(&plane_projection)
            .any(|v| !v.is_finite())
    {
        return Err("TYPE25 quadrilateral geometry overflow");
    }
    Ok(QuadGeometry {
        contact,
        face_normal,
        closest,
        plane_projection,
        plane_depth,
    })
}
