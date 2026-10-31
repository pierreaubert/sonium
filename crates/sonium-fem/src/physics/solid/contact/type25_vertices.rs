//! TYPE25 contact-vertex identities from ordered segment edge connections.

// Rust guideline compliant 2026-02-21
use super::type25_neighbor_repair::EdgeNeighbor;

/// Compact contact-vertex IDs, distinct from physical mesh-node IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactVertices {
    pub count: usize,
    /// Zero-based IDs in source corner order; triangle corners 2/3 alias.
    pub segments: Vec<[usize; 4]>,
}

/// Builds source contact-vertex identities from selected and retained edge neighbors.
///
/// `alternatives` supplies resolved MNEIGH_SOLID entries in source order for
/// each edge. Empty entries represent ordinary non-eroding topology. It is
/// the caller's responsibility to apply the starter's solid-alternative
/// selection rules. This routine mirrors ADMSR allocation, ordered shallow
/// root joins, final root traversal, and compact numbering. Separate shell
/// sides and disconnected fans are not merged merely because nodes coincide.
///
/// # Errors
/// Rejects invalid faces, array sizes, links without reversed shared edges,
/// nonreciprocal selected neighbors, and invalid repeated-node edge links.
pub fn contact_vertices(
    faces: &[[usize; 4]],
    neighbors: &[[EdgeNeighbor; 4]],
    alternatives: &[[Vec<usize>; 4]],
) -> Result<ContactVertices, &'static str> {
    if faces.len() != neighbors.len() || faces.len() != alternatives.len() {
        return Err("TYPE25 vertex connectivity length mismatch");
    }
    let mut roots = Vec::new();
    let mut segments = Vec::with_capacity(faces.len());
    for face in faces {
        if face.contains(&0)
            || face[0] == face[1]
            || face[0] == face[2]
            || face[1] == face[2]
            || (face[3] != face[2] && (face[3] == face[0] || face[3] == face[1]))
        {
            return Err("invalid TYPE25 vertex face");
        }
        let mut ids = [0; 4];
        for k in 0..4 {
            if k == 3 && face[3] == face[2] {
                ids[3] = ids[2];
            } else {
                ids[k] = roots.len();
                roots.push(roots.len());
            }
        }
        segments.push(ids);
    }
    for (i, face) in faces.iter().enumerate() {
        for e in 0..4 {
            if e == 2 && face[2] == face[3] {
                if neighbors[i][e].is_some() || !alternatives[i][e].is_empty() {
                    return Err("TYPE25 repeated-node vertex edge has links");
                }
                continue;
            }
            let selected = neighbors[i][e];
            for j in selected.map(|(j, _)| j).into_iter().chain(
                alternatives[i][e]
                    .iter()
                    .copied()
                    .filter(|j| Some(*j) != selected.map(|(j, _)| j)),
            ) {
                let other = faces.get(j).ok_or("invalid TYPE25 vertex neighbor index")?;
                if j == i {
                    return Err("self-linked TYPE25 vertex edge");
                }
                let f = (0..4)
                    .find(|&f| {
                        !(f == 2 && other[2] == other[3])
                            && face[e] == other[(f + 1) % 4]
                            && face[(e + 1) % 4] == other[f]
                    })
                    .ok_or("TYPE25 vertex neighbors lack reversed edge")?;
                if selected.map(|(j, _)| j) == Some(j)
                    && (selected != Some((j, f)) || neighbors[j][f] != Some((i, e)))
                {
                    return Err("nonreciprocal TYPE25 vertex neighbor");
                }
                for (a, b) in [
                    (segments[i][e], segments[j][(f + 1) % 4]),
                    (segments[i][(e + 1) % 4], segments[j][f]),
                ] {
                    // Preserve the source's single parent lookup at each join.
                    let low = roots[a].min(roots[b]);
                    let high = roots[a].max(roots[b]);
                    if high != low {
                        roots[high] = low;
                    }
                }
            }
        }
    }
    for i in 0..roots.len() {
        let mut j = i;
        while roots[j] < j {
            j = roots[j];
        }
        roots[i] = j;
    }
    let mut tags = vec![None; roots.len()];
    let mut count = 0;
    for &root in &roots {
        if tags[root].is_none() {
            tags[root] = Some(count);
            count += 1;
        }
    }
    for row in &mut segments {
        for id in row {
            *id = tags[roots[*id]].ok_or("missing TYPE25 vertex root")?;
        }
    }
    Ok(ContactVertices { count, segments })
}
