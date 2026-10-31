//! TYPE25 retained-candidate geometry before global sliding-owner selection.

// Rust guideline compliant 2026-02-21
use super::{
    type25_projection::{TriangleProjection, project_triangle},
    type25_quad_impact::ImpactBoundary,
    type25_quad_projection::project_quadrilateral,
};

/// Geometry and history-dependent search flags in the current face orientation.
#[derive(Debug, Clone, Copy)]
pub struct RetainedInput {
    pub vertices: [[f64; 3]; 4],
    pub point: [f64; 3],
    /// Triangles repeat vertex three in slot four.
    pub triangle: bool,
    pub nodal_gaps: [f64; 4],
    pub secondary_gap: f64,
    pub maximum_gap: f64,
    pub minimum_radius: f64,
    pub gap_increment: f64,
    pub shell_contact: bool,
    pub positive_stiffness: bool,
    /// Source KSLIDE: membership in the previous contact's vertices.
    pub sliding_vertices: [bool; 4],
    /// Common global translation constraints, already filtered by element/skew type.
    pub blocked_axes: [bool; 3],
    pub boundary: ImpactBoundary,
}

/// Candidate diagnostics; zero penetration excludes it from owner reduction.
#[derive(Debug, Clone, Copy)]
pub struct RetainedCandidate {
    pub subtriangle: usize,
    pub projection: TriangleProjection,
    pub plane_depth: f64,
    pub gap: f64,
    pub in_gap: bool,
    pub penetration: f64,
    pub far: u8,
    /// Source triangle edge slots or the selected quadrilateral sector slot.
    pub rejection_flags: [u8; 4],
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
        Err("TYPE25 retained geometry overflow")
    }
}

/// Computes retained penetration and boundary/cone rejection for one face.
///
/// Reverse shell faces must arrive in their own orientation. This performs no
/// swept intersection test, owner reduction, history update, or force evaluation.
/// The caller derives blocked axes from common translation constraints and passes
/// previous-contact vertex membership independently of geometric proximity.
///
/// # Errors
/// Rejects invalid geometry, gaps, boundary data, or arithmetic overflow.
pub fn retained_candidate(input: RetainedInput) -> Result<Option<RetainedCandidate>, &'static str> {
    evaluate_retained(input, false, None)
}

/// Previous-owner geometry and its source request for a sliding search.
#[derive(Debug, Clone, Copy)]
pub struct PreviousOwnerGeometry {
    pub candidate: Option<RetainedCandidate>,
    pub requires_sliding: bool,
    pub rejection_flags: [u8; 4],
    /// Source PENT after deselected subtriangles are cleared.
    pub penetrations: [f64; 4],
}

/// Rechecks the previous owner before the retained sliding-candidate search.
///
/// This implements I25DST3_1's unconditional cone checks and subtriangle-change
/// flag. Common-axis constraints and sliding-vertex flags belong to the later
/// I25DST3_21 candidate pass and are intentionally ignored here. A rejected
/// candidate still carries the current squared distance needed by that pass.
///
/// # Errors
/// Rejects invalid previous subtriangles or invalid geometry/gaps/boundaries.
pub fn previous_owner_geometry(
    mut input: RetainedInput,
    previous_subtriangle: usize,
) -> Result<PreviousOwnerGeometry, &'static str> {
    if previous_subtriangle >= if input.triangle { 1 } else { 4 } {
        return Err("invalid previous TYPE25 subtriangle");
    }
    input.blocked_axes = [false; 3];
    input.sliding_vertices = [true; 4];
    let candidate = evaluate_retained(input, true, None)?;
    let mut rejection_flags = [0; 4];
    let mut penetrations = [0.; 4];
    if let Some(c) = candidate {
        rejection_flags = c.rejection_flags;
        penetrations[c.subtriangle] = c.penetration;
        if !input.triangle {
            for (i, flag) in rejection_flags.iter_mut().enumerate() {
                if let Some(sector) = evaluate_retained(input, true, Some(i))? {
                    *flag = sector.far;
                }
            }
        }
    }
    let requires_sliding = candidate
        .is_none_or(|c| c.penetration == 0. || c.far >= 2 || c.subtriangle != previous_subtriangle);
    Ok(PreviousOwnerGeometry {
        candidate,
        requires_sliding,
        rejection_flags,
        penetrations,
    })
}

fn evaluate_retained(
    input: RetainedInput,
    previous_owner: bool,
    forced_sector: Option<usize>,
) -> Result<Option<RetainedCandidate>, &'static str> {
    if input
        .vertices
        .iter()
        .flatten()
        .chain(&input.point)
        .any(|v| !v.is_finite())
        || input
            .nodal_gaps
            .iter()
            .chain([
                &input.secondary_gap,
                &input.maximum_gap,
                &input.minimum_radius,
            ])
            .any(|v| !v.is_finite() || *v < 0.)
        || !input.gap_increment.is_finite()
        || (input.triangle && input.vertices[2] != input.vertices[3])
        || input
            .boundary
            .normals
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        || input
            .boundary
            .corners
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 retained candidate input");
    }
    if !input.positive_stiffness {
        return Ok(None);
    }
    let v = input.vertices;
    let center = if input.triangle {
        v[2]
    } else {
        std::array::from_fn(|k| 0.25 * (v[0][k] + v[1][k] + v[2][k] + v[3][k]))
    };
    let (it, projection) = if input.triangle {
        let p = project_triangle([v[0], v[1], v[2]], input.point)?;
        if p.squared_distance > 1e20 {
            return Ok(None);
        }
        (0, p)
    } else {
        let p = project_quadrilateral(v, input.point)?;
        let Some(i) = forced_sector.or(p.retained_subtriangle) else {
            return Ok(None);
        };
        (i, p.triangles[i])
    };
    let j = (it + 1) % 4;
    let raw = cross(sub(v[it], center), sub(v[j], center));
    let inverse = 1. / checked(dot(raw, raw))?.sqrt().max(1e-30);
    let normal = raw.map(|x| x * inverse);
    let depth = checked(dot(sub(center, input.point), normal))?;
    let g = input.nodal_gaps;
    let center_gap = if input.triangle {
        g[2]
    } else {
        checked(0.25 * (g[0] + g[1] + g[2] + g[3]))?
    };
    let [b, c] = projection.closest_coordinates;
    let gap = checked(
        input.secondary_gap
            + (1. - b - c) * center_gap
            + b * g[it]
            + c * g[j]
            + input.gap_increment,
    )?
    .max(input.minimum_radius)
    .min(checked(input.maximum_gap + input.gap_increment)?.max(input.minimum_radius));
    let in_gap = depth <= 0. && projection.squared_distance <= checked(gap * gap)?;
    let mut penetration = checked(if depth > 0. {
        gap + depth
    } else {
        gap - projection.squared_distance.sqrt()
    })?
    .max(0.);
    if normal
        .iter()
        .zip(input.blocked_axes)
        .any(|(n, blocked)| blocked && n.abs() > 1. - 1e-4)
    {
        penetration = 0.;
    }
    let mut far = 0;
    let mut rejection_flags = [0; 4];
    if penetration != 0. || previous_owner {
        far = u8::from(projection.outside_plane_projection);
        let plane = std::array::from_fn(|k| input.point[k] + depth * normal[k]);
        let boundary = input.boundary;
        let shell_contact = input.shell_contact || input.secondary_gap > 0.;
        let triangle_edges = [(0, 1, 0), (1, 2, 1), (2, 0, 3)];
        let quad_edges = [(it, j, it)];
        let edges = if input.triangle {
            &triangle_edges[..]
        } else {
            &quad_edges[..]
        };
        let mut outside_free = false;
        for &(a, _, column) in edges {
            let d = checked(dot(sub(plane, v[a]), boundary.normals[column]))?;
            outside_free |= !boundary.neighbors[column] && d >= input.secondary_gap;
        }
        // Quad free edges suppress corner checks even when the boundary is not crossed.
        let allow_corner = input.triangle || boundary.neighbors[it];
        if outside_free && shell_contact {
            far = 2;
        } else if allow_corner {
            let triangle_corners = [0, 1, 2];
            let quad_corners = [it, j];
            let corners = if input.triangle {
                &triangle_corners[..]
            } else {
                &quad_corners[..]
            };
            let mut present = corners
                .iter()
                .copied()
                .filter(|&i| boundary.corners[i].is_some());
            if let Some(i) = present.next()
                && present.next().is_none()
            {
                let n = boundary.corners[i].unwrap();
                let offset = sub(plane, v[i]);
                let outside = if n.iter().flatten().any(|&x| x != 0.) {
                    checked(dot(offset, n[0].map(f64::from)))? >= input.secondary_gap
                        && checked(dot(offset, n[1].map(f64::from)))? >= input.secondary_gap
                } else {
                    let radial = if input.triangle {
                        std::array::from_fn(|k| {
                            2. * v[i][k] - (v[(i + 1) % 3][k] + v[(i + 2) % 3][k])
                        })
                    } else {
                        sub(v[i], center)
                    };
                    checked(dot(offset, radial) / checked(dot(radial, radial))?.sqrt().max(1e-20))?
                        >= input.secondary_gap
                };
                if outside && shell_contact {
                    far = 2;
                }
            }
        }
        rejection_flags[it] = far;
        if far == 1 || depth <= 0. {
            for &(a, b, column) in edges {
                if (input.triangle && !boundary.neighbors[column])
                    || !(in_gap || input.sliding_vertices[a] || input.sliding_vertices[b])
                {
                    continue;
                }
                let direction = cross(boundary.normals[column], sub(v[b], v[a]));
                let offset = sub(v[a], input.point);
                let product = checked(dot(offset, offset) * dot(direction, direction))?;
                let cone = checked(-dot(offset, direction) * (1. / product.max(1e-30)).sqrt())?;
                if cone < -0.01 {
                    far = 2;
                    rejection_flags[if input.triangle { a } else { it }] = 2;
                }
            }
        }
        if far == 2 {
            penetration = 0.;
        }
    }
    Ok(Some(RetainedCandidate {
        subtriangle: it,
        projection,
        plane_depth: depth,
        gap,
        in_gap,
        penetration,
        far,
        rejection_flags,
    }))
}

/// Sparse source ISLIDE slots and the frozen replacement-distance limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlidingPreparation {
    pub vertices: [Option<usize>; 4],
    pub distance_squared: f64,
}

/// Selects leaving-edge vertices using I25PREP_SLID_1's local-secondary rules.
///
/// Slots start empty each cycle. Triangle slot four remains empty. The source
/// can replace its distance limit with the old sector penetration in the
/// still-in-contact branch; that convention is preserved without squaring it.
///
/// # Errors
/// Rejects invalid subtriangles, triangle identities or missing owner geometry.
pub fn prepare_sliding_vertices(
    geometry: PreviousOwnerGeometry,
    triangle: bool,
    previous_subtriangle: usize,
    vertex_ids: [usize; 4],
) -> Result<SlidingPreparation, &'static str> {
    if previous_subtriangle >= if triangle { 1 } else { 4 }
        || (triangle && vertex_ids[2] != vertex_ids[3])
    {
        return Err("invalid TYPE25 sliding preparation");
    }
    let candidate = geometry
        .candidate
        .ok_or("missing previous owner geometry")?;
    let mut result = SlidingPreparation {
        vertices: [None; 4],
        distance_squared: candidate.projection.squared_distance,
    };
    if !geometry.requires_sliding {
        return Ok(result);
    }
    let flags = geometry.rejection_flags;
    if triangle {
        if flags[..3].contains(&2) {
            for i in 0..3 {
                if flags[i] == 2 {
                    result.vertices[i] = Some(vertex_ids[i]);
                    result.vertices[(i + 1) % 3] = Some(vertex_ids[(i + 1) % 3]);
                }
            }
        } else if geometry.penetrations[0] == 0. {
            for (i, &vertex) in vertex_ids.iter().enumerate().take(3) {
                result.vertices[i] = Some(vertex);
            }
        } else {
            result.distance_squared = geometry.penetrations[0];
        }
    } else if flags[previous_subtriangle] == 2 {
        for i in 0..4 {
            if flags[i] == 2 {
                result.vertices[i] = Some(vertex_ids[i]);
                result.vertices[(i + 1) % 4] = Some(vertex_ids[(i + 1) % 4]);
            }
        }
    } else if geometry.penetrations[previous_subtriangle] == 0. {
        result.vertices = vertex_ids.map(Some);
    } else {
        result.distance_squared = geometry.penetrations[previous_subtriangle];
    }
    Ok(result)
}
