//! Local TYPE25 erosion-time reciprocal edge repair.

// Rust guideline compliant 2026-02-21
use std::collections::{BTreeMap, BTreeSet};

/// Current segment identity, orientation, activity and source solid classification.
#[derive(Debug, Clone, Copy)]
pub struct RepairSegment {
    pub global_segment: usize,
    pub nodes: [usize; 4],
    pub active: bool,
    pub solid: bool,
}

/// Array index and zero-based source edge slot of a neighboring segment.
///
/// Triangle slots are 0, 1 and 3; slot 2 is the repeated-node edge.
pub type EdgeNeighbor = Option<(usize, usize)>;

fn edge(nodes: [usize; 4], e: usize) -> Option<(usize, usize)> {
    if e >= 4 || (e == 2 && nodes[2] == nodes[3]) {
        return None;
    }
    let (a, b) = (nodes[e], nodes[(e + 1) % 4]);
    Some((a.min(b), a.max(b)))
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
fn unit(v: [f64; 3]) -> Result<[f64; 3], &'static str> {
    let norm = dot(v, v).sqrt();
    if !norm.is_finite() {
        return Err("nonfinite TYPE25 repair normal");
    }
    Ok(v.map(|x| x / norm.max(1e-20)))
}

/// Repairs free solid edges with the engine's local greedy reservation rule.
///
/// Clears links touching inactive or newly activated segments, preserves other
/// reciprocal links, and processes free solid edges in global segment order.
/// Candidates share the undirected edge, are active, and have a free edge slot.
/// Tangent dot products are maximized; exact ties choose the smaller global ID.
/// Zero normals follow the source's norm floor and remain eligible. Each chosen
/// pair is reserved reciprocally before considering the next request. Shells
/// may be candidates but do not initiate repairs. This is one local interface;
/// distributed candidate exchange is outside this API. Call after activation
/// orientation, before recomputing edge bisectors.
///
/// # Errors
/// Rejects invalid IDs/connectivity, inconsistent previous links, invalid
/// activation indices, missing/nonfinite active coordinates, or overflow.
/// Inputs are unchanged on failure.
pub fn repair_solid_neighbors(
    segments: &[RepairSegment],
    positions: &BTreeMap<usize, [f64; 3]>,
    previous: &[[EdgeNeighbor; 4]],
    newly_activated: &[usize],
) -> Result<Vec<[EdgeNeighbor; 4]>, &'static str> {
    let valid = |n: usize| n > 0 && n <= i32::MAX as usize;
    let ids: BTreeSet<_> = segments.iter().map(|s| s.global_segment).collect();
    if previous.len() != segments.len()
        || ids.len() != segments.len()
        || segments
            .iter()
            .any(|s| !valid(s.global_segment) || s.nodes.iter().any(|&n| !valid(n)))
        || newly_activated
            .iter()
            .any(|&i| i >= segments.len() || !segments[i].active || !segments[i].solid)
    {
        return Err("invalid TYPE25 repair input");
    }
    let reset: BTreeSet<_> = newly_activated.iter().copied().collect();
    for (i, s) in segments.iter().enumerate() {
        let count = if s.nodes[2] == s.nodes[3] { 3 } else { 4 };
        if (0..count).any(|j| s.nodes[j + 1..count].contains(&s.nodes[j])) {
            return Err("repeated TYPE25 repair node");
        }
        for (e, link) in previous[i].iter().enumerate() {
            let Some((j, f)) = *link else {
                continue;
            };
            if j >= segments.len()
                || f >= 4
                || j == i
                || previous[j][f] != Some((i, e))
                || (!reset.contains(&i)
                    && !reset.contains(&j)
                    && segments[i].active
                    && segments[j].active
                    && (edge(s.nodes, e).is_none()
                        || edge(s.nodes, e) != edge(segments[j].nodes, f)))
            {
                return Err("inconsistent TYPE25 previous adjacency");
            }
        }
    }
    let mut result = previous.to_vec();
    for (i, links) in result.iter_mut().enumerate() {
        for link in links {
            if link.is_some_and(|(j, _)| {
                !segments[i].active
                    || !segments[j].active
                    || reset.contains(&i)
                    || reset.contains(&j)
            }) {
                *link = None;
            }
        }
    }
    let mut normals = vec![[0.; 3]; segments.len()];
    let mut edges: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (i, s) in segments.iter().enumerate().filter(|(_, s)| s.active) {
        let mut p = [[0.; 3]; 4];
        for (point, node) in p.iter_mut().zip(s.nodes) {
            *point = *positions
                .get(&node)
                .ok_or("missing TYPE25 repair position")?;
            if point.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite TYPE25 repair position");
            }
        }
        let a = std::array::from_fn(|k| p[2][k] - p[0][k]);
        let b = std::array::from_fn(|k| p[3][k] - p[1][k]);
        normals[i] = unit(cross(a, b))?;
        for e in 0..4 {
            if let Some(key) = edge(s.nodes, e) {
                edges.entry(key).or_default().push((i, e));
            }
        }
    }
    let mut order: Vec<_> = (0..segments.len())
        .filter(|&i| segments[i].active && segments[i].solid)
        .collect();
    order.sort_by_key(|&i| segments[i].global_segment);
    for i in order {
        for e in 0..4 {
            let Some(key) = edge(segments[i].nodes, e) else {
                continue;
            };
            if result[i][e].is_some() {
                continue;
            }
            // Both tangents use the requesting edge direction, as in the source.
            let a = positions[&segments[i].nodes[e]];
            let b = positions[&segments[i].nodes[(e + 1) % 4]];
            let direction = std::array::from_fn(|k| b[k] - a[k]);
            let local = unit(cross(normals[i], direction))?;
            let mut best = -1.01;
            let mut selected: EdgeNeighbor = None;
            for &(j, f) in &edges[&key] {
                if j == i || result[j][f].is_some() {
                    continue;
                }
                let tangent = unit(cross(normals[j], direction))?;
                let score = dot(local, tangent);
                if score > best
                    || (score == best
                        && selected.is_some_and(|(old, _)| {
                            segments[j].global_segment < segments[old].global_segment
                        }))
                {
                    best = score;
                    selected = Some((j, f));
                }
            }
            if let Some((j, f)) = selected {
                result[i][e] = Some((j, f));
                result[j][f] = Some((i, e));
            }
        }
    }
    Ok(result)
}
