//! TYPE25 solid-triangle geometry after candidate projection.
//!
//! Implements the non-shell triangle branch of I25DST3_3 before INACTI offset
//! removal. Search supplies closest-point coordinates and edge bisectors.
//! Shell boundary corrections and candidate selection are not implemented here.

// Rust guideline compliant 2026-02-21
/// Geometry of a selected solid triangular face, with no secondary shell gap.
#[derive(Debug, Clone, Copy)]
pub struct SolidTriangleInput {
    pub vertices: [[f64; 3]; 3],
    pub secondary: [f64; 3],
    /// Source LB, LC; the third shape weight is 1-LB-LC.
    pub projected_coordinates: [f64; 2],
    pub nodal_gaps: [f64; 3],
    pub maximum_gap: f64,
    /// Source NNX/NNY/NNZ columns 1, 2, 5, in that order.
    pub edge_bisectors: [[f64; 3]; 3],
}

/// Contact geometry before initial-penetration adjustment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleGeometry {
    pub normal: [f64; 3],
    pub weights: [f64; 4],
    pub gap: f64,
    pub penetration: f64,
    /// Source DIST: outward distance or positive inward plane depth.
    pub distance: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn normalize(a: [f64; 3]) -> [f64; 3] {
    let scale = 1. / dot(a, a).sqrt().max(1e-30);
    a.map(|v| v * scale)
}

/// Evaluates the original solid-triangle normal, gap and geometric penetration.
///
/// Near an inward edge, the bisector is limited to 45 degrees from the face
/// normal and blended across the source's 0.025 barycentric band. Outward
/// distances above 0.001 use the point-to-projection direction; smaller
/// distances retain the face normal. These thresholds retain deck units.
/// Exactly canceling edge bisectors may yield a zero normal at an edge; the
/// source preserves that zero even with positive geometric penetration.
///
/// # Errors
/// Rejects nonfinite inputs, invalid projected coordinates, negative gaps,
/// degenerate faces, nonunit nonzero normals, and overflow.
pub fn solid_triangle(input: SolidTriangleInput) -> Result<TriangleGeometry, &'static str> {
    triangle_geometry(input, 0., false, [true; 3])
}

pub(crate) fn triangle_geometry(
    input: SolidTriangleInput,
    secondary_gap: f64,
    shell: bool,
    neighbors: [bool; 3],
) -> Result<TriangleGeometry, &'static str> {
    let [b, c] = input.projected_coordinates;
    let a = 1. - b - c;
    if input
        .vertices
        .iter()
        .flatten()
        .chain(&input.secondary)
        .chain(input.edge_bisectors.iter().flatten())
        .any(|v| !v.is_finite())
        || !secondary_gap.is_finite()
        || secondary_gap < 0.
        || [a, b, c].iter().any(|v| !v.is_finite() || *v < 0.)
        || input
            .nodal_gaps
            .iter()
            .chain([input.maximum_gap].iter())
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid TYPE25 solid triangle input");
    }
    let u = sub(input.vertices[0], input.vertices[2]);
    let v = sub(input.vertices[1], input.vertices[2]);
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let norm2 = dot(cross, cross);
    if !norm2.is_finite() || norm2 <= 0. {
        return Err("degenerate TYPE25 solid triangle");
    }
    let face = normalize(cross);
    let gap = (secondary_gap
        + a * input.nodal_gaps[2]
        + b * input.nodal_gaps[0]
        + c * input.nodal_gaps[1])
        .min(input.maximum_gap);
    let depth = dot(sub(input.vertices[2], input.secondary), face);
    let (normal, distance, penetration) = if depth <= 0. {
        let projection = std::array::from_fn(|i| {
            a * input.vertices[2][i] + b * input.vertices[0][i] + c * input.vertices[1][i]
        });
        let delta = sub(input.secondary, projection);
        let distance = dot(delta, delta).sqrt();
        let normal = if distance > 0.001 {
            delta.map(|v| v / distance)
        } else {
            face
        };
        (normal, distance, (gap - distance).max(0.))
    } else {
        let mut normal = face;
        let shell_contact = shell || secondary_gap > 0.;
        let eligible = [a, b, c].map(|x| x < 0.025);
        let eligible =
            std::array::from_fn::<_, 3, _>(|i| eligible[i] && (neighbors[i] || !shell_contact));
        if eligible.iter().any(|&v| v) {
            let (ax, bx, cx, s) = if eligible[0] {
                (0., b / (b + c), c / (b + c), a / 0.025)
            } else if eligible[1] {
                (a / (a + c), 0., c / (a + c), b / 0.025)
            } else {
                (a / (a + b), b / (a + b), 0., c / 0.025)
            };
            normal = std::array::from_fn(|i| {
                (bx + cx - ax) * input.edge_bisectors[0][i]
                    + (ax + cx - bx) * input.edge_bisectors[1][i]
                    + (ax + bx - cx) * input.edge_bisectors[2][i]
            });
            let projection = dot(face, normal);
            let squared = dot(normal, normal);
            if projection < 0. || 2. * projection * projection < squared {
                let correction = (squared - projection * projection).max(0.).sqrt() - projection;
                for i in 0..3 {
                    normal[i] += correction * face[i];
                }
            }
            normal = normalize(normal);
            normal = normalize(std::array::from_fn(|i| (1. - s) * normal[i] + s * face[i]));
        }
        (normal, depth, (gap + depth).max(0.))
    };
    if normal.iter().any(|v| !v.is_finite())
        || (normal != [0.; 3] && (dot(normal, normal) - 1.).abs() > 1e-10)
        || !distance.is_finite()
        || !penetration.is_finite()
        || !gap.is_finite()
    {
        return Err("invalid TYPE25 solid triangle result");
    }
    Ok(TriangleGeometry {
        normal,
        weights: [b, c, a, 0.],
        gap,
        penetration,
        distance,
    })
}
