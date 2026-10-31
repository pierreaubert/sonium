//! TYPE25 triangle force geometry with secondary shell gaps and boundary correction.

// Rust guideline compliant 2026-02-21
use super::{
    type25_geometry::{SolidTriangleInput, TriangleGeometry, triangle_geometry},
    type25_shell_boundary::{BoundaryCorrection, ShellBoundaryInput, correct_shell_boundary},
};

/// Triangle geometry and source shell boundary inputs.
#[derive(Debug, Clone, Copy)]
pub struct TriangleBoundaryInput {
    pub geometry: SolidTriangleInput,
    pub secondary_gap: f64,
    pub shell: bool,
    /// Three physical edges, corresponding to source columns 0,1,3.
    pub neighbors: [bool; 3],
    pub corners: [Option<[[f32; 3]; 2]>; 3],
    pub shape: u8,
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn checked(x: f64) -> Result<f64, &'static str> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("TYPE25 triangle boundary overflow")
    }
}

/// Evaluates full triangle force geometry before penetration history adjustment.
///
/// Free edges take precedence: select the smallest signed distance strictly
/// below the secondary gap, preserving the first on ties. Only when all edges
/// have neighbors can a single boundary corner supply the correction normal.
/// Corner sums occur in f32 before widening. Shape rules match I25DST3_3.
///
/// # Errors
/// Rejects invalid geometry, gaps, corner normals, shape modes and overflow.
pub fn triangular_contact(input: TriangleBoundaryInput) -> Result<TriangleGeometry, &'static str> {
    if !(1..=3).contains(&input.shape)
        || input
            .corners
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err("invalid TYPE25 triangle boundary input");
    }
    let g = input.geometry;
    let mut result = triangle_geometry(g, input.secondary_gap, input.shell, input.neighbors)?;
    if !input.shell && input.secondary_gap == 0. {
        return Ok(result);
    }
    let u = sub(g.vertices[0], g.vertices[2]);
    let v = sub(g.vertices[1], g.vertices[2]);
    let raw = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let inverse = 1. / checked(dot(raw, raw))?.sqrt().max(1e-30);
    let face = raw.map(|x| x * inverse);
    let depth = checked(dot(sub(g.vertices[2], g.secondary), face))?;
    let plane = std::array::from_fn(|k| g.secondary[k] + depth * face[k]);
    let [b, c] = g.projected_coordinates;
    let a = 1. - b - c;
    let closest =
        std::array::from_fn(|k| a * g.vertices[2][k] + b * g.vertices[0][k] + c * g.vertices[1][k]);
    let mut selected = None;
    if input.neighbors.iter().any(|&v| !v) {
        let mut minimum = input.secondary_gap;
        for edge in 0..3 {
            let distance = checked(dot(sub(plane, g.vertices[edge]), g.edge_bisectors[edge]))?;
            if !input.neighbors[edge] && distance < minimum {
                minimum = distance;
                selected = Some((g.edge_bisectors[edge], distance));
            }
        }
    } else if input.corners.iter().filter(|n| n.is_some()).count() == 1 {
        let vertex = input.corners.iter().position(|n| n.is_some()).unwrap();
        let corners = input.corners[vertex].unwrap();
        let offset = sub(plane, g.vertices[vertex]);
        let normal = if corners.iter().flatten().any(|&x| x != 0.) {
            let p1 = checked(dot(offset, corners[0].map(f64::from)))?;
            let p2 = checked(dot(offset, corners[1].map(f64::from)))?;
            if p1 < input.secondary_gap && p2 < input.secondary_gap {
                let sum: [f64; 3] =
                    std::array::from_fn(|k| f64::from(corners[0][k] + corners[1][k]));
                let inverse = 1. / checked(dot(sum, sum))?.sqrt().max(1e-30);
                Some(sum.map(|x| x * inverse))
            } else if p1 < input.secondary_gap {
                Some(corners[0].map(f64::from))
            } else if p2 < input.secondary_gap {
                Some(corners[1].map(f64::from))
            } else {
                None
            }
        } else {
            let j = (vertex + 1) % 3;
            let k = (vertex + 2) % 3;
            let raw = std::array::from_fn(|d| {
                2. * g.vertices[vertex][d] - (g.vertices[j][d] + g.vertices[k][d])
            });
            let inverse = 1. / checked(dot(raw, raw))?.sqrt().max(1e-20);
            if checked(dot(offset, raw) * inverse)? < input.secondary_gap {
                Some(raw.map(|x| x * inverse))
            } else {
                None
            }
        };
        if let Some(normal) = normal {
            selected = Some((normal, checked(dot(offset, normal))?));
        }
    }
    if let Some((normal, distance)) = selected {
        let correction = correct_shell_boundary(ShellBoundaryInput {
            shape: input.shape,
            secondary: g.secondary,
            closest,
            plane_projection: plane,
            face_normal: face,
            boundary_normal: normal,
            plane_depth: depth,
            boundary_distance: distance,
            gap: result.gap,
            secondary_gap: input.secondary_gap,
            initial: BoundaryCorrection {
                normal: result.normal,
                penetration: result.penetration,
            },
        })?;
        result.normal = correction.normal;
        result.penetration = correction.penetration;
    }
    Ok(result)
}
