//! TYPE25 segment ordering, duplicate filtering, and ordinary shell expansion.

// Rust guideline compliant 2026-02-21
use super::type25_membership::SurfaceMembership;

/// An oriented surface record after source solid/coating classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceSegment {
    /// Positive source node indices, not necessarily external deck node IDs.
    pub nodes: [usize; 4],
    /// Resolved source type: 0/1 solid, 3 shell quad, or 7 shell triangle.
    pub source_type: u8,
    pub membership: SurfaceMembership,
}

/// One segment in the final one-based I25SURFI/SH2SURF25 order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreparedSegment {
    pub nodes: [usize; 4],
    pub membership: SurfaceMembership,
    /// Zero for solid; signed one-based opposite segment index for ordinary shells.
    pub segment_type: i32,
    /// Zero-based original record that supplied this orientation before shell reversal.
    pub input_index: usize,
}

/// Orders resolved segments and appends ordinary reverse shell sides.
///
/// Implements I25SURFI's stable six-column ordering and first-five-column
/// duplicate filter, followed by SH2SURF25. Solid keys use sorted
/// triangle slots with a trailing zero; shell keys preserve orientation.
/// Membership merges across duplicate records. Output position plus one is
/// the source segment index only when input node numbering and upstream
/// surface classification match the source. Coating shells and line segments
/// must be handled separately. Input ordering determines exact duplicate ties.
///
/// # Errors
/// Rejects empty input, unsupported source types, invalid node indices, and
/// a segment count that cannot fit the source's signed 32-bit indices.
pub fn prepare_segments(input: &[SurfaceSegment]) -> Result<Vec<PreparedSegment>, &'static str> {
    if input.is_empty()
        || input.len() > i32::MAX as usize / 2
        || input.iter().any(|s| {
            !matches!(s.source_type, 0 | 1 | 3 | 7)
                || s.nodes.iter().any(|&n| n == 0 || n > i32::MAX as usize)
        })
    {
        return Err("invalid TYPE25 resolved surface segments");
    }
    let mut ordered: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let mut nodes = segment.nodes;
            if segment.source_type <= 1 {
                if nodes[2] == nodes[3] {
                    nodes[3] = 0;
                    nodes[..3].sort_unstable();
                } else {
                    nodes.sort_unstable();
                }
            }
            let key = [
                nodes[0],
                nodes[1],
                nodes[2],
                nodes[3],
                usize::from(segment.source_type),
                segment.membership as usize,
            ];
            (key, index)
        })
        .collect();
    ordered.sort_by_key(|&(key, _)| key);
    let mut result: Vec<PreparedSegment> = Vec::with_capacity(input.len());
    let mut previous: Option<[usize; 6]> = None;
    for (key, index) in ordered {
        if previous.is_some_and(|old| old[..5] == key[..5]) {
            if previous.unwrap()[5] != key[5] {
                // The source assigns 1+2 rather than a general bitwise union.
                result.last_mut().unwrap().membership = SurfaceMembership::Both;
            }
        } else {
            result.push(PreparedSegment {
                nodes: input[index].nodes,
                membership: input[index].membership,
                segment_type: 0,
                input_index: index,
            });
        }
        previous = Some(key);
    }
    let original_count = result.len();
    for i in 0..original_count {
        if matches!(input[result[i].input_index].source_type, 3 | 7) {
            let original = result[i];
            let n = original.nodes;
            result[i].segment_type = (result.len() + 1) as i32;
            result.push(PreparedSegment {
                nodes: [n[1], n[0], n[3], n[2]],
                segment_type: -((i + 1) as i32),
                ..original
            });
        }
    }
    Ok(result)
}

/// Builds source-oriented T4 faces through the reader's repeated-node storage.
///
/// Nodes and positions use original deck order. HM_READ_SOLID corrects its
/// own signed CHECKVOLUME_4N convention before SOLID_SURFACE_BUFFER visits
/// the six brick faces and removes repeated nodes. This returns the four
/// surviving triangles in that visitation order, with repeated fourth slots.
/// It does not select exterior faces or sort the resulting surface records.
///
/// # Errors
/// Rejects invalid/repeated node IDs, nonfinite coordinates, and zero or
/// nonfinite source signed volume.
pub fn tetrahedron_surface_faces(
    nodes: [usize; 4],
    positions: [[f64; 3]; 4],
) -> Result<[[usize; 4]; 4], &'static str> {
    if nodes.iter().any(|&n| n == 0 || n > i32::MAX as usize)
        || (0..4).any(|i| nodes[i + 1..].contains(&nodes[i]))
        || positions.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("invalid TYPE25 source tetrahedron");
    }
    let a: [f64; 3] = std::array::from_fn(|i| positions[0][i] - positions[3][i]);
    let b: [f64; 3] = std::array::from_fn(|i| positions[1][i] - positions[3][i]);
    let c: [f64; 3] = std::array::from_fn(|i| positions[2][i] - positions[3][i]);
    let volume = (a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        / 6.;
    if !volume.is_finite() || volume == 0. {
        return Err("degenerate TYPE25 source tetrahedron");
    }
    let [n1, n2, n3, n4] = nodes;
    let mut brick = [n1, n1, n2, n2, n4, n3, n3, n4];
    if volume < 0. {
        brick[2] = n4;
        brick[3] = n4;
        brick[4] = n2;
        brick[7] = n2;
    }
    let mut faces = [[0; 4]; 4];
    let mut count = 0;
    for slots in [
        [3, 2, 1, 0],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 4, 7, 3],
    ] {
        let mut face = Vec::with_capacity(4);
        for slot in slots {
            let node = brick[slot];
            if !face.contains(&node) {
                face.push(node);
            }
        }
        if face.len() == 3 {
            faces[count] = [face[0], face[1], face[2], face[2]];
            count += 1;
        }
    }
    Ok(faces)
}

/// Returns a brick's six surface faces in starter visitation order.
///
/// Matches SOLID_SURFACE_BUFFER's `FACES` table applied to starter brick
/// connectivity (the caller supplies connectivity after any HM_READ_SOLID
/// orientation correction). Repeated nodes are removed in visitation order,
/// faces with fewer than three surviving nodes are skipped, and a surviving
/// triangle repeats its last slot, mirroring the source SURF_SEGMENT calls.
/// It does not select exterior faces or sort the resulting surface records.
///
/// # Errors
/// Rejects node indices that are zero or exceed the source's signed 32-bit
/// node range.
pub fn brick_surface_faces(nodes: [usize; 8]) -> Result<Vec<[usize; 4]>, &'static str> {
    if nodes.iter().any(|&n| n == 0 || n > i32::MAX as usize) {
        return Err("invalid TYPE25 source brick");
    }
    let mut faces = Vec::with_capacity(6);
    for slots in [
        [3, 2, 1, 0],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 4, 7, 3],
    ] {
        let mut face = Vec::with_capacity(4);
        for slot in slots {
            let node = nodes[slot];
            if !face.contains(&node) {
                face.push(node);
            }
        }
        match face.len() {
            3 => faces.push([face[0], face[1], face[2], face[2]]),
            4 => faces.push([face[0], face[1], face[2], face[3]]),
            _ => {}
        }
    }
    Ok(faces)
}

/// Orients a newly activated solid segment using its stored associated element.
///
/// Matches GET_SEGMENT_ORIENTATION with GET_SEGMENT_NORMAL: the element
/// center averages unique, sorted node IDs, while the segment center uses
/// the source's per-node weighted sum. A deleted associated element reverses
/// the orientation test. Triangles swap only their first two slots; quads
/// reverse all slots. Exact zero, including a degenerate normal, triggers a
/// reversal. Call once on activation, not every contact-search cycle.
///
/// # Errors
/// Rejects invalid node IDs, unsupported owner/segment node counts, absent or
/// nonfinite coordinates, and nonfinite geometric intermediates.
pub fn orient_activated_solid_segment(
    nodes: [usize; 4],
    owner_nodes: &[usize],
    owner_active: bool,
    positions: &std::collections::BTreeMap<usize, [f64; 3]>,
) -> Result<[usize; 4], &'static str> {
    let valid = |n: usize| n > 0 && n <= i32::MAX as usize;
    let mut unique = owner_nodes.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let count = if nodes[2] == nodes[3] { 3 } else { 4 };
    if !(4..=8).contains(&owner_nodes.len())
        || !(4..=8).contains(&unique.len())
        || unique.iter().any(|&n| !valid(n))
        || nodes.iter().any(|n| !unique.contains(n))
        || (0..count).any(|i| nodes[i + 1..count].contains(&nodes[i]))
    {
        return Err("invalid TYPE25 activated segment connectivity");
    }
    for node in &unique {
        if positions
            .get(node)
            .is_none_or(|p| p.iter().any(|x| !x.is_finite()))
        {
            return Err("missing or nonfinite TYPE25 activation position");
        }
    }
    let p = nodes.map(|n| positions[&n]);
    let mut center = [0.; 3];
    let ratio = 1. / count as f64;
    for point in &p[..count] {
        for i in 0..3 {
            center[i] += ratio * point[i];
        }
    }
    let a: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
    let b: [f64; 3] = std::array::from_fn(|i| p[3][i] - p[1][i]);
    let raw = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let normal = raw.map(|n| n / norm.max(1e-20));
    let mut owner_center = [0.; 3];
    for node in &unique {
        for (i, value) in owner_center.iter_mut().enumerate() {
            *value += positions[node][i];
        }
    }
    let ratio = 1. / unique.len() as f64;
    owner_center.iter_mut().for_each(|x| *x *= ratio);
    let mut dot = normal[0] * (owner_center[0] - center[0])
        + normal[1] * (owner_center[1] - center[1])
        + normal[2] * (owner_center[2] - center[2]);
    if !owner_active {
        dot = -dot;
    }
    if !norm.is_finite() || !dot.is_finite() {
        return Err("nonfinite TYPE25 activation geometry");
    }
    let mut oriented = nodes;
    if dot >= 0. {
        if count == 3 {
            oriented.swap(0, 1);
        } else {
            oriented.reverse();
        }
    }
    Ok(oriented)
}
