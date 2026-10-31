//! Initial TYPE25 adjacency for ordered, noncoating triangles and quadrilaterals.
//!
//! Mirrors I25NEIGH_SEG_EN/SEG_E/REMOVEALLBUT1: reverse-oriented shared edges,
//! symmetric reservation, concavity/angle ranking, and first-candidate ties.
//! Surface order is significant. Erosion-time neighbor replacement uses a
//! separate engine algorithm and must not be replaced by this initializer.

// Rust guideline compliant 2026-02-21
use std::collections::BTreeMap;

/// Neighbor face index and its oppositely directed edge index.
pub type TriangleNeighbor = Option<(usize, usize)>;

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
fn unit(a: [f64; 3]) -> [f64; 3] {
    let scale = 1. / dot(a, a).sqrt().max(1e-20);
    a.map(|v| v * scale)
}

/// Builds original starter adjacency for noncoating solid triangles.
///
/// Returns compact triangle edge indices 0/1/2. The general initializer uses
/// source slots 0/1/3 instead. Input order determines reservation and ties.
///
/// # Errors
/// Rejects invalid connectivity, missing coordinates, degenerate geometry,
/// overflow, and failure to select a finite neighbor.
pub fn initial_solid_triangle_neighbors(
    faces: &[[usize; 3]],
    positions: &BTreeMap<usize, [f64; 3]>,
) -> Result<Vec<[TriangleNeighbor; 3]>, &'static str> {
    let expanded: Vec<_> = faces.iter().map(|f| [f[0], f[1], f[2], f[2]]).collect();
    Ok(initial_segment_neighbors(&expanded, positions)?
        .into_iter()
        .map(|row| {
            [row[0], row[1], row[3]].map(|link| link.map(|(i, e)| (i, if e == 3 { 2 } else { e })))
        })
        .collect())
}

/// Builds starter adjacency for active noncoating triangles and quadrilaterals.
///
/// Supply external solid faces and both shell sides in source segment order.
/// Triangles repeat the third node in slot four. Returned edge slots are
/// 0/1/3 for triangles and 0/1/2/3 for quadrilaterals. Same-node shell reverse
/// sides are excluded; free edges remain absent. This uses double-precision
/// NORMA4N, source angular ranking, first-candidate ties and reciprocal
/// reservations. Coating shells and erosion-time repair are separate paths.
///
/// # Errors
/// Rejects invalid connectivity, missing/nonfinite coordinates, degenerate
/// normals, overflow, and failure to find a finite angular selection.
pub fn initial_segment_neighbors(
    faces: &[[usize; 4]],
    positions: &BTreeMap<usize, [f64; 3]>,
) -> Result<Vec<[super::type25_neighbor_repair::EdgeNeighbor; 4]>, &'static str> {
    Ok(initial_segment_topology(faces, positions)?.neighbors)
}

/// Initial neighbors and faces requiring additional erosion-compatible vertex links.
#[derive(Debug)]
pub struct InitialSegmentTopology {
    pub neighbors: Vec<[super::type25_neighbor_repair::EdgeNeighbor; 4]>,
    /// Source N_VINT > 1, measured before angular reduction and symmetric reservation.
    pub multiple_neighbors: Vec<bool>,
}

/// Builds neighbors while retaining source multi-candidate face flags.
///
/// Use the flags on exposed solid faces when constructing erosion-compatible
/// contact vertices. Internal solid faces require those links independently.
/// Input order and validation follow [`initial_segment_neighbors`].
///
/// # Errors
/// Rejects invalid geometry, connectivity, and nonfinite angular selection.
pub fn initial_segment_topology(
    faces: &[[usize; 4]],
    positions: &BTreeMap<usize, [f64; 3]>,
) -> Result<InitialSegmentTopology, &'static str> {
    let mut normals = Vec::with_capacity(faces.len());
    let mut edges: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (i, face) in faces.iter().enumerate() {
        if face[..3].contains(&0)
            || face[3] == 0
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
            || (face[3] != face[2] && (face[3] == face[0] || face[3] == face[1]))
        {
            return Err("repeated TYPE25 triangle node");
        }
        let mut points = [[0.; 3]; 4];
        for k in 0..4 {
            points[k] = *positions
                .get(&face[k])
                .ok_or("missing TYPE25 triangle node")?;
            if points[k].iter().any(|v| !v.is_finite()) {
                return Err("invalid TYPE25 triangle coordinate");
            }
        }
        let raw = cross(sub(points[2], points[0]), sub(points[3], points[1]));
        let norm = dot(raw, raw).sqrt();
        if !norm.is_finite() || norm == 0. {
            return Err("degenerate TYPE25 adjacency face");
        }
        // NORMA4N divides by AREA; preserve this rather than reciprocal multiply.
        normals.push(raw.map(|v| v / norm.max(1e-20)));
        for edge in 0..4 {
            if edge == 2 && face[2] == face[3] {
                continue;
            }
            let a = face[edge];
            let b = face[(edge + 1) % 4];
            edges
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push((i, edge));
        }
    }
    let mut result = vec![[None; 4]; faces.len()];
    let mut multiple_neighbors = vec![false; faces.len()];
    for (i, face) in faces.iter().enumerate() {
        for edge in 0..4 {
            if edge == 2 && face[2] == face[3] {
                continue;
            }
            if result[i][edge].is_some() {
                continue;
            }
            let a = face[edge];
            let b = face[(edge + 1) % 4];
            let candidates = edges[&(a.min(b), a.max(b))]
                .iter()
                .copied()
                .filter(|&(j, e)| {
                    j != i
                        && faces[j][e] == b
                        && faces[j][(e + 1) % 4] == a
                        && result[j][e].is_none()
                        && !faces[j].iter().all(|n| face.contains(n))
                        && (!(face[2] == face[3] || faces[j][2] == faces[j][3])
                            || !face
                                .iter()
                                .any(|n| *n != a && *n != b && faces[j].contains(n)))
                })
                .collect::<Vec<_>>();
            multiple_neighbors[i] |= candidates.len() > 1;
            if candidates.is_empty() {
                continue;
            }
            let selected = if candidates.len() == 1 {
                candidates[0]
            } else {
                let direction = sub(positions[&b], positions[&a]);
                let yi = unit(cross(normals[i], direction));
                let measures = candidates
                    .iter()
                    .map(|&(j, _)| {
                        let yj = unit(cross(normals[j], direction).map(|v| -v));
                        (dot(normals[i], yj), dot(yi, yj))
                    })
                    .collect::<Vec<_>>();
                if measures
                    .iter()
                    .any(|(c, a)| !c.is_finite() || !a.is_finite())
                {
                    return Err("TYPE25 adjacency angle overflow");
                }
                let concave = measures.iter().filter(|(c, _)| *c >= 0.).count();
                let mut chosen = None;
                let mut maximum = -1.01;
                for (k, &(c, a)) in measures.iter().enumerate() {
                    if c >= 0. && a >= -1. && maximum < a {
                        maximum = a;
                        chosen = Some(k);
                    }
                }
                if chosen.is_none() && concave > 0 {
                    let mut minimum = 1e10;
                    for (k, &(c, a)) in measures.iter().enumerate() {
                        if c >= 0. && minimum > a {
                            minimum = a;
                            chosen = Some(k);
                        }
                    }
                }
                if concave != candidates.len() && (concave == 0 || chosen.is_none()) {
                    let mut maximum = -1.01;
                    for (k, &(c, a)) in measures.iter().enumerate() {
                        if c < 0. && a < -1. && maximum < a {
                            maximum = a;
                            chosen = Some(k);
                        }
                    }
                    if chosen.is_none() {
                        let mut minimum = 1e10;
                        for (k, &(c, a)) in measures.iter().enumerate() {
                            if c < 0. && a >= -1. && minimum > a {
                                minimum = a;
                                chosen = Some(k);
                            }
                        }
                    }
                }
                candidates[chosen.ok_or("no valid TYPE25 edge neighbor")?]
            };
            let (j, e) = selected;
            result[i][edge] = Some((j, e));
            result[j][e] = Some((i, edge));
        }
    }
    Ok(InitialSegmentTopology {
        neighbors: result,
        multiple_neighbors,
    })
}
