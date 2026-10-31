//! Source-precision TYPE25 face normals and shared-edge bisectors.
//!
//! I25NORMP deliberately uses REAL*4 temporaries, including coordinates before
//! face-vector subtraction. I25COR3_3 widens edge columns 1/2 directly, but
//! renormalizes triangle column 4 into geometry column 5 in double precision.

// Rust guideline compliant 2026-02-21
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let inverse = 1. / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-30);
    v.map(|x| x * inverse)
}

/// Computes a triangle face normal using original REAL*4 arithmetic.
///
/// # Errors
/// Rejects nonfinite or unrepresentable coordinates, degeneracy after source
/// precision rounding, and overflow. No double-precision fallback is used.
pub fn triangle_normal(vertices: [[f64; 3]; 3]) -> Result<[f32; 3], &'static str> {
    if vertices
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || !(*v as f32).is_finite())
    {
        return Err("invalid TYPE25 normal coordinates");
    }
    let points = vertices.map(|p| p.map(|v| v as f32));
    let a: [f32; 3] = std::array::from_fn(|i| points[0][i] - points[2][i]);
    let b: [f32; 3] = std::array::from_fn(|i| points[1][i] - points[2][i]);
    let v = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let result = normalize(v);
    if result.iter().any(|v| !v.is_finite()) || result.iter().all(|v| *v == 0.) {
        return Err("degenerate TYPE25 single-precision normal");
    }
    Ok(result)
}

/// Combines two selected neighbor face normals using source REAL*4 arithmetic.
///
/// The caller must use the original edge-neighbor selection, not average all
/// incident faces. Opposite normals cancel to zero, as in the source.
///
/// # Errors
/// Rejects nonfinite inputs and arithmetic overflow.
pub fn shared_edge_bisector(a: [f32; 3], b: [f32; 3]) -> Result<[f32; 3], &'static str> {
    if a.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err("invalid TYPE25 edge normal");
    }
    let sum = std::array::from_fn(|i| a[i] + b[i]);
    let squared = sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2];
    if !squared.is_finite() {
        return Err("TYPE25 edge normal overflow");
    }
    Ok(normalize(sum))
}

/// Widens triangle edge normals to the geometry kernel's column convention.
///
/// Input order is edges 1-2, 2-3, 3-1 (source columns 1,2,4).
/// Only the last column is renormalized, matching I25COR3_3 column 5.
///
/// # Errors
/// Rejects nonfinite edge components.
pub fn triangle_geometry_bisectors(edges: [[f32; 3]; 3]) -> Result<[[f64; 3]; 3], &'static str> {
    if edges.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid TYPE25 geometry bisector");
    }
    let mut result = edges.map(|e| e.map(f64::from));
    let v = result[2];
    let inverse = 1. / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
    result[2] = v.map(|x| x * inverse);
    Ok(result)
}

/// Current triangle geometry, indexed separately from the stable segment table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidTriangleNormals {
    pub face: [f32; 3],
    /// Source edge slots 0, 1 and 3, in that order.
    pub edges: [[f32; 3]; 3],
}

/// Refreshes active solid triangles using retained or repaired local adjacency.
///
/// Output indices match the complete segment table; inactive and shell entries
/// are `None`. An unpaired solid edge uses the I25NORMP free-boundary cross product.
/// Selected neighbors contribute only their own face normal, never an already
/// averaged bisector. This function does not initialize or repair adjacency.
///
/// # Errors
/// Rejects malformed or nonreciprocal links, linked inactive segments, missing
/// coordinates, degenerate source-precision triangles, and solid quadrilaterals
/// or solid-to-shell links whose geometric rules are not implemented here.
pub fn refresh_solid_triangle_normals(
    segments: &[super::type25_neighbor_repair::RepairSegment],
    positions: &std::collections::BTreeMap<usize, [f64; 3]>,
    neighbors: &[[super::type25_neighbor_repair::EdgeNeighbor; 4]],
) -> Result<Vec<Option<SolidTriangleNormals>>, &'static str> {
    if segments.len() != neighbors.len() {
        return Err("TYPE25 normal adjacency length mismatch");
    }
    let mut result = vec![None; segments.len()];
    for (i, segment) in segments.iter().enumerate() {
        if !segment.active || !segment.solid {
            continue;
        }
        let n = segment.nodes;
        if n[2] != n[3] || n[..3].contains(&0) || n[0] == n[1] || n[0] == n[2] || n[1] == n[2] {
            return Err("TYPE25 normal refresh requires solid triangles");
        }
        if neighbors[i][2].is_some() {
            return Err("TYPE25 repeated-node edge has a neighbor");
        }
        let mut points = [[0.; 3]; 3];
        for j in 0..3 {
            points[j] = *positions.get(&n[j]).ok_or("missing TYPE25 normal node")?;
        }
        let face = triangle_normal(points)?;
        result[i] = Some(SolidTriangleNormals {
            face,
            edges: [face; 3],
        });
    }
    for (i, segment) in segments.iter().enumerate() {
        let Some(local) = result[i] else { continue };
        let mut edges = local.edges;
        for (column, edge) in [0, 1, 3].into_iter().enumerate() {
            let Some((other, other_edge)) = neighbors[i][edge] else {
                edges[column] = free_edge_normal(
                    [
                        positions[&segment.nodes[edge]],
                        positions[&segment.nodes[(edge + 1) % 4]],
                    ],
                    local.face,
                )?;
                continue;
            };
            if other == i
                || other >= segments.len()
                || ![0, 1, 3].contains(&other_edge)
                || neighbors[other][other_edge] != Some((i, edge))
            {
                return Err("invalid TYPE25 normal neighbor link");
            }
            let adjacent =
                result[other].ok_or("TYPE25 normal neighbor is not an active solid triangle")?;
            let mut own_nodes = [segment.nodes[edge], segment.nodes[(edge + 1) % 4]];
            let mut other_nodes = [
                segments[other].nodes[other_edge],
                segments[other].nodes[(other_edge + 1) % 4],
            ];
            own_nodes.sort_unstable();
            other_nodes.sort_unstable();
            if own_nodes != other_nodes {
                return Err("TYPE25 normal neighbors do not share an edge");
            }
            edges[column] = shared_edge_bisector(local.face, adjacent.face)?;
        }
        result[i] = Some(SolidTriangleNormals { edges, ..local });
    }
    Ok(result)
}

/// Unaveraged shell normals on the original and appended reverse sides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellFaceNormals {
    /// Four centroid subtriangles; triangle faces use slots 0, 1 and 3.
    pub front: [[f32; 3]; 4],
    /// Negated/permuted source normals, preserving original rounding.
    pub reverse: [[f32; 3]; 4],
}

/// Computes TYPE25 shell face normals before adjacency and free-edge processing.
///
/// Supply three vertices for triangles or four for quadrilaterals, in original
/// segment order. I25NORMP rounds coordinates to REAL*4 before centroid and
/// cross-product arithmetic. Degenerate subtriangles retain zero normals as in
/// the source. The reverse side corresponds to nodes [2,1,4,3], not an
/// independently recomputed centroid. These are not final edge bisectors or
/// shell corner normals.
///
/// # Errors
/// Rejects vertex counts other than three/four, nonfinite coordinates,
/// unrepresentable source coordinates, and arithmetic overflow.
pub fn shell_face_normals(vertices: &[[f64; 3]]) -> Result<ShellFaceNormals, &'static str> {
    if !(3..=4).contains(&vertices.len())
        || vertices
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || !(*v as f32).is_finite())
    {
        return Err("invalid TYPE25 shell normal coordinates");
    }
    let triangle = vertices.len() == 3;
    let points: [[f32; 3]; 4] =
        std::array::from_fn(|i| vertices[i.min(vertices.len() - 1)].map(|v| v as f32));
    let center: [f32; 3] = if triangle {
        points[2]
    } else {
        std::array::from_fn(|i| (points[0][i] + points[1][i] + points[2][i] + points[3][i]) / 4.)
    };
    let relative: [[f32; 3]; 4] = points.map(|p| std::array::from_fn(|i| p[i] - center[i]));
    let mut front = [[0.; 3]; 4];
    for i in 0..if triangle { 1 } else { 4 } {
        let a = relative[i];
        let b = relative[(i + 1) % 4];
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let squared = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if !squared.is_finite() {
            return Err("TYPE25 shell normal overflow");
        }
        front[i] = normalize(cross);
    }
    if triangle {
        front[1] = front[0];
        front[3] = front[0];
    }
    // I25NORMP maps original columns 1,2,3,4 to reverse columns 1,4,3,2.
    let reverse = [front[0], front[3], front[2], front[1]].map(|n| n.map(|v| -v));
    Ok(ShellFaceNormals { front, reverse })
}

/// Computes the outward normal of a free TYPE25 edge.
///
/// I25NORMP evaluates endpoint differences in f64, then stores them in REAL*4
/// before crossing with the unaveraged face normal. This differs from rounding
/// both endpoint coordinates before subtraction. Zero cross products retain
/// zero, matching the source norm floor. Applies to both solid and shell free
/// boundaries; vertex corner assembly is separate.
///
/// # Errors
/// Rejects nonfinite inputs and overflow in source-precision arithmetic.
pub fn free_edge_normal(
    endpoints: [[f64; 3]; 2],
    face_normal: [f32; 3],
) -> Result<[f32; 3], &'static str> {
    if endpoints.iter().flatten().any(|v| !v.is_finite())
        || face_normal.iter().any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 free-edge normal input");
    }
    let d: [f32; 3] = std::array::from_fn(|i| (endpoints[1][i] - endpoints[0][i]) as f32);
    let n = face_normal;
    let cross = [
        d[1] * n[2] - d[2] * n[1],
        d[2] * n[0] - d[0] * n[2],
        d[0] * n[1] - d[1] * n[0],
    ];
    let squared = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if !squared.is_finite() {
        return Err("TYPE25 free-edge normal overflow");
    }
    Ok(normalize(cross))
}
