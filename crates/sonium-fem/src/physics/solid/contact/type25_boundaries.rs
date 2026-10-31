//! TYPE25 free-boundary edge normals and ordered contact-vertex slots.

// Rust guideline compliant 2026-02-21
use super::type25_normals::free_edge_normal;
use std::collections::BTreeMap;

/// One segment's resolved boundary and contact-vertex inputs.
#[derive(Debug, Clone, Copy)]
pub struct BoundaryFace {
    pub nodes: [usize; 4],
    pub vertices: [usize; 4],
    pub active: bool,
    pub free_edges: [bool; 4],
    /// Unaveraged face/subtriangle normals in source columns.
    pub normals: [[f32; 3]; 4],
}

/// Recomputed free-boundary geometry before selected-neighbor averaging.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeBoundaryNormals {
    /// Nonfree columns retain their input face normal.
    pub edges: Vec<[[f32; 3]; 4]>,
    /// Counts nonzero incident face normals, before edge normalization.
    pub counts: Vec<usize>,
    /// Source encounter order; vertices with more than two boundaries are zero.
    pub corners: Vec<[[f32; 3]; 2]>,
}

/// Assembles source free-edge normals and two boundary slots per contact vertex.
///
/// Faces and edges must retain source order. Zero input face normals contribute
/// no vertex count. More than two counted boundaries zero both corner slots,
/// while preserving the count for the geometry kernel's fallback. This fully
/// recomputes a local surface; distributed exchange and incremental ACTNOR
/// updates are not performed. Shared-edge averaging must follow this stage.
///
/// # Errors
/// Rejects invalid vertex IDs, conflicting physical nodes for a contact vertex,
/// malformed triangle aliases, invalid geometry, and nonfinite arithmetic.
pub fn assemble_free_boundaries(
    faces: &[BoundaryFace],
    vertex_count: usize,
    positions: &BTreeMap<usize, [f64; 3]>,
) -> Result<FreeBoundaryNormals, &'static str> {
    update_free_boundaries(
        faces,
        vertex_count,
        positions,
        &vec![[[0.; 3]; 2]; vertex_count],
    )
}

/// Updates boundary slots while preserving source slots not overwritten this cycle.
///
/// Counts are always recomputed. A vertex with zero or one new contribution
/// retains any other previous slot, unless its count exceeds two, which clears
/// both slots. Use zero prior slots for initial assembly.
///
/// # Errors
/// Rejects invalid prior storage, connectivity, geometry, or arithmetic.
pub fn update_free_boundaries(
    faces: &[BoundaryFace],
    vertex_count: usize,
    positions: &BTreeMap<usize, [f64; 3]>,
    previous_corners: &[[[f32; 3]; 2]],
) -> Result<FreeBoundaryNormals, &'static str> {
    if previous_corners.len() != vertex_count
        || previous_corners
            .iter()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 previous corner slots");
    }
    let mut result = FreeBoundaryNormals {
        edges: faces.iter().map(|f| f.normals).collect(),
        counts: vec![0; vertex_count],
        corners: previous_corners.to_vec(),
    };
    let mut vertex_nodes = vec![None; vertex_count];
    let mut slots = Vec::new();
    for (i, face) in faces.iter().enumerate() {
        if face.nodes.contains(&0)
            || face.normals.iter().flatten().any(|v| !v.is_finite())
            || (face.nodes[2] == face.nodes[3] && face.vertices[2] != face.vertices[3])
        {
            return Err("invalid TYPE25 boundary face");
        }
        for k in 0..4 {
            let node = vertex_nodes
                .get_mut(face.vertices[k])
                .ok_or("invalid TYPE25 boundary vertex")?;
            if node.is_some_and(|n| n != face.nodes[k]) {
                return Err("TYPE25 contact vertex aliases different nodes");
            }
            *node = Some(face.nodes[k]);
        }
        if !face.active {
            continue;
        }
        for e in 0..4 {
            if !face.free_edges[e] || (e == 2 && face.nodes[2] == face.nodes[3]) {
                continue;
            }
            let next = (e + 1) % 4;
            let normal = free_edge_normal(
                [
                    *positions
                        .get(&face.nodes[e])
                        .ok_or("missing TYPE25 boundary endpoint")?,
                    *positions
                        .get(&face.nodes[next])
                        .ok_or("missing TYPE25 boundary endpoint")?,
                ],
                face.normals[e],
            )?;
            result.edges[i][e] = normal;
            if face.normals[e] != [0.; 3] {
                for vertex in [face.vertices[e], face.vertices[next]] {
                    let slot = result.counts[vertex];
                    result.counts[vertex] += 1;
                    slots.push((vertex, slot, normal));
                }
            }
        }
    }
    for (vertex, &count) in result.counts.iter().enumerate() {
        if count > 2 {
            result.corners[vertex] = [[0.; 3]; 2];
        }
    }
    for (vertex, slot, normal) in slots {
        if result.counts[vertex] <= 2 {
            result.corners[vertex][slot] = normal;
        }
    }
    Ok(result)
}
