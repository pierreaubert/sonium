//! TYPE25 quadrilateral projections and retained-contact subtriangle selection.

// Rust guideline compliant 2026-02-21
use super::type25_projection::{TriangleProjection, project_triangle};

/// All four projections and the source retained-contact selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadProjection {
    pub triangles: [TriangleProjection; 4],
    pub plane_depths: [f64; 4],
    /// Zero-based source subtriangle, absent if no sector score beats EP20.
    pub retained_subtriangle: Option<usize>,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Projects onto centroid subtriangles and applies I25DST3_21's retained selection.
///
/// Among squared distances within 1.03 times the minimum, prefer a subtriangle
/// whose plane LB/LC are nonnegative. Otherwise minimize max(0,DD-BB²).
/// Exact score ties retain the first source subtriangle. This does not perform
/// gap/side admission, global impact-owner selection, or new-impact detection.
///
/// # Errors
/// Rejects nonfinite coordinates, degenerate subtriangles and overflow.
pub fn project_quadrilateral(
    vertices: [[f64; 3]; 4],
    point: [f64; 3],
) -> Result<QuadProjection, &'static str> {
    if vertices
        .iter()
        .flatten()
        .chain(&point)
        .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 quad projection input");
    }
    let center: [f64; 3] = std::array::from_fn(|k| {
        0.25 * (vertices[0][k] + vertices[1][k] + vertices[2][k] + vertices[3][k])
    });
    let mut triangles = [project_triangle([vertices[0], vertices[1], center], point)?; 4];
    let mut depths = [0.; 4];
    for i in 0..4 {
        let j = (i + 1) % 4;
        if i != 0 {
            triangles[i] = project_triangle([vertices[i], vertices[j], center], point)?;
        }
        let a: [f64; 3] = std::array::from_fn(|k| vertices[i][k] - center[k]);
        let b: [f64; 3] = std::array::from_fn(|k| vertices[j][k] - center[k]);
        let raw = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let inverse = 1. / dot(raw, raw).sqrt().max(1e-30);
        depths[i] = dot(
            std::array::from_fn(|k| center[k] - point[k]),
            raw.map(|v| v * inverse),
        );
        if !depths[i].is_finite() {
            return Err("TYPE25 quad plane depth overflow");
        }
    }
    let minimum = triangles
        .iter()
        .map(|p| p.squared_distance)
        .fold(f64::INFINITY, f64::min);
    let limit = 1.03 * minimum;
    if !limit.is_finite() {
        return Err("TYPE25 quad projection selection overflow");
    }
    // I25DST3_21 initializes LD to EP20, not infinity.
    let mut score = 1e20;
    let mut selected = None;
    for i in 0..4 {
        let p = triangles[i];
        if p.squared_distance <= limit {
            let candidate = if p.plane_coordinates.iter().all(|&v| v >= 0.) {
                0.
            } else {
                (p.squared_distance - depths[i] * depths[i]).max(0.)
            };
            if !candidate.is_finite() {
                return Err("TYPE25 quad sector score overflow");
            }
            if candidate < score {
                score = candidate;
                selected = Some(i);
            }
        }
    }
    Ok(QuadProjection {
        triangles,
        plane_depths: depths,
        retained_subtriangle: selected,
    })
}

/// Geometry and admission state for an I25DST3_22 quadrilateral candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadAdmissionInput {
    pub vertices: [[f64; 3]; 4],
    pub point: [f64; 3],
    pub nodal_gaps: [f64; 4],
    pub secondary_gap: f64,
    pub maximum_gap: f64,
    /// Source DRAD minimum search radius.
    pub minimum_radius: f64,
    /// Source DGAPLOAD, which may be negative.
    pub gap_increment: f64,
    pub shell: bool,
    pub positive_stiffness: bool,
    pub negative_contact_status: bool,
    /// Results of the source intersection search, front then reverse.
    pub intersections: [bool; 2],
}

/// Projection and admission flags before penetration and boundary corrections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadAdmission {
    pub projection: QuadProjection,
    pub gaps: [f64; 4],
    /// Gap-only admission flags for every subtriangle, front then reverse.
    pub in_gap: [[bool; 4]; 2],
    /// Zero-based selected subtriangle on each side, in front-face order.
    pub subtriangles: [Option<usize>; 2],
}

/// Projects a quad and applies new-impact gap and side admission.
///
/// Intersection flags must come from a separate swept intersection search.
/// This does not compute penetration, boundary rejection, or the winning side.
/// Reverse gap flags are calculated even for solids, as in the source, but a
/// reverse subtriangle can only be admitted for shells.
///
/// # Errors
/// Rejects invalid geometry, nonfinite parameters, negative base gaps/radius,
/// a reverse intersection for a solid, or arithmetic overflow.
pub fn admit_quadrilateral(input: QuadAdmissionInput) -> Result<QuadAdmission, &'static str> {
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
        return Err("invalid TYPE25 quadrilateral admission input");
    }
    let projection = project_quadrilateral(input.vertices, input.point)?;
    let center_gap = 0.25
        * (input.nodal_gaps[0] + input.nodal_gaps[1] + input.nodal_gaps[2] + input.nodal_gaps[3]);
    let maximum = input.maximum_gap + input.gap_increment;
    if !center_gap.is_finite() || !maximum.is_finite() {
        return Err("TYPE25 quadrilateral admission gap overflow");
    }
    let keep = !(input.shell
        && input.negative_contact_status
        && !input.intersections[0]
        && !input.intersections[1]);
    let mut gaps = [0.; 4];
    let mut in_gap = [[false; 4]; 2];
    for i in 0..4 {
        let [b, c] = projection.triangles[i].closest_coordinates;
        let a = 1. - b - c;
        let interpolated = input.secondary_gap
            + a * center_gap
            + b * input.nodal_gaps[i]
            + c * input.nodal_gaps[(i + 1) % 4]
            + input.gap_increment;
        if !interpolated.is_finite() {
            return Err("TYPE25 quadrilateral admission gap overflow");
        }
        gaps[i] = interpolated
            .max(input.minimum_radius)
            .min(maximum.max(input.minimum_radius));
        let square = gaps[i] * gaps[i];
        if !square.is_finite() {
            return Err("TYPE25 quadrilateral admission squared gap overflow");
        }
        if projection.triangles[i].squared_distance <= square && keep {
            in_gap[0][i] = projection.plane_depths[i] <= 0. && !input.intersections[0];
            in_gap[1][i] = projection.plane_depths[i] >= 0. && !input.intersections[1];
        }
    }
    let mut subtriangles = [None; 2];
    if input.positive_stiffness
        && let Some(i) = projection.retained_subtriangle
    {
        if input.intersections[0] || in_gap[0][i] {
            subtriangles[0] = Some(i);
        }
        if input.shell && (input.intersections[1] || in_gap[1][i]) {
            subtriangles[1] = Some(i);
        }
    }
    Ok(QuadAdmission {
        projection,
        gaps,
        in_gap,
        subtriangles,
    })
}
