//! Original TYPE11 closed-surface edges, frictionless search, and nodal force assembly.

// Rust guideline compliant 2026-10-09
use super::{Node, assembly};
#[path = "leak_type11_pair.rs"]
pub(crate) mod pair;
use sonium_qa::rad_parse::{CardKind, RadDeck, TypedCard};
use std::collections::{BTreeMap, BTreeSet};

// Larger boxes use the original scan to keep scratch allocation bounded.
const MAX_CELLS: usize = 4096;
// Bound dense-grid scratch independently of coordinate scale or edge length.
const MAX_GRID_CELLS: usize = 65_536;
const MAX_GRID_ENTRIES: usize = 262_144;
type Box3 = ([f64; 3], [f64; 3]);

/// Conservative spatial buckets containing positions in the original search order.
struct Grid {
    width: f64,
    origin: [i32; 3],
    limit: [i32; 3],
    dimensions: [usize; 3],
    offsets: Vec<usize>,
    entries: Vec<usize>,
}
impl Grid {
    fn cells(width: f64, lo: [f64; 3], hi: [f64; 3]) -> Option<([i32; 3], [i32; 3])> {
        if !width.is_finite() || width <= 0. {
            return None;
        }
        let mut lower = [0; 3];
        let mut upper = [0; 3];
        let mut count = 1_usize;
        for axis in 0..3 {
            let a = (lo[axis] / width).floor();
            let b = (hi[axis] / width).floor();
            if !a.is_finite()
                || !b.is_finite()
                || a < i32::MIN as f64
                || b > i32::MAX as f64
                || a > b
            {
                return None;
            }
            lower[axis] = a as i32;
            upper[axis] = b as i32;
            let span = usize::try_from(upper[axis] as i64 - lower[axis] as i64 + 1).ok()?;
            count = count.checked_mul(span)?;
            if count > MAX_CELLS {
                return None;
            }
        }
        Some((lower, upper))
    }

    fn new(width: f64, boxes: impl Iterator<Item = Box3>) -> Option<Self> {
        let ranges = boxes
            .map(|(lo, hi)| Self::cells(width, lo, hi))
            .collect::<Option<Vec<_>>>()?;
        let mut origin = [i32::MAX; 3];
        let mut limit = [i32::MIN; 3];
        for &(a, b) in &ranges {
            for axis in 0..3 {
                origin[axis] = origin[axis].min(a[axis]);
                limit[axis] = limit[axis].max(b[axis]);
            }
        }
        if ranges.is_empty() {
            origin = [0; 3];
            limit = [0; 3];
        }
        let mut dimensions = [0; 3];
        let mut cells = 1_usize;
        for axis in 0..3 {
            dimensions[axis] =
                usize::try_from(limit[axis] as i64 - origin[axis] as i64 + 1).ok()?;
            cells = cells.checked_mul(dimensions[axis])?;
            if cells > MAX_GRID_CELLS {
                return None;
            }
        }
        let mut grid = Self {
            width,
            origin,
            limit,
            dimensions,
            offsets: vec![0; cells + 1],
            entries: Vec::new(),
        };
        let mut count = 0;
        for &(a, b) in &ranges {
            for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        let cell = grid.index([x, y, z]);
                        grid.offsets[cell + 1] += 1;
                        count += 1;
                        if count > MAX_GRID_ENTRIES {
                            return None;
                        }
                    }
                }
            }
        }
        for cell in 1..=cells {
            grid.offsets[cell] += grid.offsets[cell - 1];
        }
        grid.entries.resize(count, 0);
        let mut next = grid.offsets[..cells].to_vec();
        for (position, &(a, b)) in ranges.iter().enumerate() {
            for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        let cell = grid.index([x, y, z]);
                        grid.entries[next[cell]] = position;
                        next[cell] += 1;
                    }
                }
            }
        }
        Some(grid)
    }

    fn index(&self, point: [i32; 3]) -> usize {
        let p =
            std::array::from_fn::<_, 3, _>(|i| (point[i] as i64 - self.origin[i] as i64) as usize);
        (p[0] * self.dimensions[1] + p[1]) * self.dimensions[2] + p[2]
    }

    fn overlapping(
        &self,
        end: usize,
        lo: [f64; 3],
        hi: [f64; 3],
        marked: &mut [u64],
        output: &mut Vec<usize>,
    ) {
        output.clear();
        marked.fill(0);
        let Some((mut a, mut b)) = Self::cells(self.width, lo, hi) else {
            output.extend(0..end);
            return;
        };
        for axis in 0..3 {
            a[axis] = a[axis].max(self.origin[axis]);
            b[axis] = b[axis].min(self.limit[axis]);
            if a[axis] > b[axis] {
                return;
            }
        }
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    let cell = self.index([x, y, z]);
                    for &position in &self.entries[self.offsets[cell]..self.offsets[cell + 1]] {
                        if position < end {
                            marked[position / 64] |= 1_u64 << (position % 64);
                        }
                    }
                }
            }
        }
        // Scan set bits in original order, independently of bucket traversal.
        for (word, &bits) in marked.iter().take(end.div_ceil(64)).enumerate() {
            let mut remaining = bits;
            while remaining != 0 {
                output.push(64 * word + remaining.trailing_zeros() as usize);
                remaining &= remaining - 1;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) nodes: [i64; 2],
    pub(crate) stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Contact {
    pub(crate) edges: Vec<Edge>,
    /// Source deactivation negates STFS only; an edge can remain on the main side.
    pub(crate) inactive: BTreeSet<usize>,
    pub(crate) gap: f64,
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Load {
    /// Applied contact force, added to external pressure before the nodal kick.
    pub(crate) force: [f64; 6],
    pub(crate) stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Response {
    pub(crate) nodes: BTreeMap<i64, Load>,
    /// Individual applied `[fx,fy,fz,stiffness]` slots for PARITH/ON gathering.
    pub(crate) contributions: BTreeMap<i64, Vec<[f64; 4]>>,
    pub(crate) active_pairs: usize,
    pub(crate) deactivated_edges: usize,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    pub(crate) kinematic_dt: f64,
    /// Source-oriented secondary/main edge indices, for independent search audits.
    pub(crate) pairs: BTreeSet<(usize, usize)>,
}
impl Contact {
    /// Builds original LINE/SURF33 edges and selected starter shell stiffnesses.
    ///
    /// # Errors
    /// Rejects unadmitted controls, missing surfaces, open/nonmanifold edges,
    /// unsupported part coverage, or inconsistent incident-shell stiffnesses.
    pub(crate) fn from_deck(
        deck: &RadDeck,
        initial: &assembly::initial::InitialState,
    ) -> Result<Self, String> {
        let cards: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::InterType11)
            .collect();
        if cards.len() != 1 || cards[0].id != Some(4) {
            return Err("expected original TYPE11 interface4".into());
        }
        let c = cards[0];
        let Some(TypedCard::Inter(header)) = &c.typed else {
            return Err("missing typed TYPE11 interface".into());
        };
        let numeric: Vec<Vec<f64>> = c
            .fields
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| {
                        v.parse::<f64>()
                            .map_err(|_| "invalid TYPE11 numeric field".to_owned())
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        // FIELD6=48 is obsolete. DEFINTER selects stiffness5,damping.05,
        // INACTI0,IGAP0 and FLAGREMNODE1 for these original zero controls.
        if header.head != [33, 33, 0, 0, 48, 0]
            || numeric.len() != 3
            || numeric[1] != [0., 0., 2., 0., 0.]
            || numeric[2] != [0., 0., 0., 0., 0.]
            || deck
                .cards
                .iter()
                .any(|c| c.kind.as_str().starts_with("/DEFAULT/INTER"))
        {
            return Err(format!("unsupported original TYPE11 controls:{numeric:?}"));
        }
        let lines: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::LineSurf && c.id == Some(33))
            .collect();
        if lines.len() != 1 || lines[0].fields != [vec!["4".to_owned()]] {
            return Err("unsupported original TYPE11 line surface".into());
        }
        let surfaces: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::SurfPart && c.id == Some(4))
            .collect();
        if surfaces.len() != 1 {
            return Err("missing original TYPE11 part surface".into());
        }
        let parts: BTreeSet<i64> = surfaces[0]
            .fields
            .iter()
            .flatten()
            .map(|v| {
                v.parse()
                    .map_err(|_| "invalid TYPE11 surface part".to_owned())
            })
            .collect::<Result<_, _>>()?;
        let selected: BTreeSet<_> = deck
            .cards
            .iter()
            .filter(|c| c.id.is_some_and(|id| parts.contains(&id)))
            .filter_map(|c| {
                if let Some(TypedCard::Elems(e)) = &c.typed {
                    Some(e)
                } else {
                    None
                }
            })
            .flat_map(|b| b.elems.iter().map(|e| e.id))
            .collect();
        if selected.iter().ne(initial.elements.keys()) {
            return Err("TYPE11 original surface does not cover initialized shells".into());
        }
        let mut edges: BTreeMap<(i64, i64), (usize, f64)> = BTreeMap::new();
        for element in initial.elements.values() {
            let stiffness = element.thickness * element.numerical.young;
            for (&a, &b) in element
                .nodes
                .iter()
                .zip(element.nodes.iter().cycle().skip(1))
                .take(element.nodes.len())
            {
                let key = if a < b { (a, b) } else { (b, a) };
                let e = edges.entry(key).or_insert((0, stiffness));
                if (e.1 - stiffness).abs() > 2e-15 * stiffness
                    || !stiffness.is_finite()
                    || stiffness <= 0.
                {
                    return Err("unsupported TYPE11 incident-shell stiffness".into());
                }
                e.0 += 1;
            }
        }
        if edges.values().any(|e| e.0 != 2) {
            return Err("original TYPE11 surface is open or nonmanifold".into());
        }
        let mut edges: Vec<_> = edges
            .into_iter()
            .map(|((a, b), (_, stiffness))| Edge {
                nodes: [a, b],
                stiffness,
            })
            .collect();
        // LINEDGE performs stable IW1 then IW2 ordering: upper endpoint is
        // the primary key. Source observations confirm ascending node pairs.
        edges.sort_unstable_by_key(|e| (e.nodes[1], e.nodes[0]));
        Ok(Self {
            edges,
            inactive: BTreeSet::new(),
            gap: 2.,
        })
    }

    /// Searches and assembles every original frictionless edge pair atomically.
    ///
    /// Expanded edge boxes conservatively retain the source's entire distance
    /// test. FLAGREMNODE1 excludes shared nodes; IAUTO keeps the orientation
    /// whose main first-node identifier exceeds the secondary's first node.
    /// Deactivation requests take effect after the current force epoch.
    ///
    /// # Errors
    /// Rejects invalid/incomplete nodal data, unsupported initial impacts, or
    /// invalid pair responses. A failure preserves all inactive-edge history.
    pub(crate) fn evaluate(
        &mut self,
        nodes: &BTreeMap<i64, Node>,
        completed_dt: f64,
    ) -> Result<Response, String> {
        if !completed_dt.is_finite()
            || completed_dt < 0.
            || !self.gap.is_finite()
            || self.gap <= 0.
            || nodes.values().any(|n| {
                n.state
                    .position
                    .iter()
                    .chain(n.state.velocity.iter())
                    .any(|v| !v.is_finite())
                    || !n.parameters.mass.is_finite()
                    || n.parameters.mass <= 0.
            })
        {
            return Err("invalid TYPE11 assembly kinematics/time".into());
        }
        // Capture velocity/mass here so the pair loop needs no map lookups.
        let mut geometry = Vec::with_capacity(self.edges.len());
        for edge in &self.edges {
            let first = nodes
                .get(&edge.nodes[0])
                .ok_or("missing TYPE11 edge node")?;
            let second = nodes
                .get(&edge.nodes[1])
                .ok_or("missing TYPE11 edge node")?;
            let a = first.state.position;
            let b = second.state.position;
            geometry.push((
                a,
                b,
                std::array::from_fn::<_, 3, _>(|i| a[i].min(b[i])),
                std::array::from_fn::<_, 3, _>(|i| a[i].max(b[i])),
                [first.state.velocity, second.state.velocity],
                [first.parameters.mass, second.parameters.mass],
            ));
        }
        let mut indexed: Vec<_> = (0..self.edges.len())
            .filter(|i| !self.inactive.contains(i))
            .collect();
        indexed.sort_unstable_by(|&a, &b| {
            geometry[a].2[0]
                .total_cmp(&geometry[b].2[0])
                .then(a.cmp(&b))
        });
        let grid = Grid::new(
            2. * self.gap,
            indexed.iter().map(|&i| (geometry[i].2, geometry[i].3)),
        );
        let mut candidates = Vec::new();
        let mut marked = vec![0; indexed.len().div_ceil(64)];
        let mut result = Response {
            nodes: nodes.keys().map(|&id| (id, Load::default())).collect(),
            contributions: BTreeMap::new(),
            active_pairs: 0,
            deactivated_edges: 0,
            elastic_energy: 0.,
            normal_dissipation: 0.,
            kinematic_dt: 1e20,
            pairs: BTreeSet::new(),
        };
        let mut removed = self.inactive.clone();
        for (main_id, main) in self.edges.iter().enumerate() {
            let (ma, mb, lo, hi, main_velocity, main_mass) = geometry[main_id];
            let end = indexed.partition_point(|&i| geometry[i].2[0] <= hi[0] + self.gap);
            // Preserve the original x-sorted accumulation order after the
            // conservative 3D query. Oversized boxes use the original scan.
            if let Some(grid) = &grid {
                grid.overlapping(
                    end,
                    lo.map(|v| v - self.gap),
                    hi.map(|v| v + self.gap),
                    &mut marked,
                    &mut candidates,
                );
            } else {
                candidates.clear();
                candidates.extend(0..end);
            }
            for &position in &candidates {
                let secondary_id = indexed[position];
                let secondary = self.edges[secondary_id];
                if secondary.nodes[0] >= main.nodes[0]
                    || secondary.nodes.iter().any(|n| main.nodes.contains(n))
                {
                    continue;
                }
                let (sa, sb, slo, shi, secondary_velocity, secondary_mass) =
                    geometry[secondary_id];
                if (0..3).any(|i| shi[i] < lo[i] - self.gap || slo[i] > hi[i] + self.gap) {
                    continue;
                }
                let r = pair::evaluate(pair::Input {
                    secondary: [sa, sb],
                    main: [ma, mb],
                    secondary_velocity,
                    main_velocity,
                    secondary_mass,
                    main_mass,
                    secondary_stiffness: secondary.stiffness,
                    main_stiffness: main.stiffness,
                    gap: self.gap,
                    dt: if completed_dt > 0. { completed_dt } else { 1. },
                })?;
                if !r.active {
                    continue;
                }
                if completed_dt == 0. {
                    return Err("original TYPE11 unexpectedly has initial impacts".into());
                }
                result.active_pairs += 1;
                result.pairs.insert((secondary_id, main_id));
                if r.deactivate_secondary {
                    removed.insert(secondary_id);
                }
                result.elastic_energy += r.elastic_energy;
                result.normal_dissipation += r.normal_dissipation;
                result.kinematic_dt = result.kinematic_dt.min(r.kinematic_dt);
                let ids = [
                    secondary.nodes[0],
                    secondary.nodes[1],
                    main.nodes[0],
                    main.nodes[1],
                ];
                for (slot, id) in ids.into_iter().enumerate() {
                    let load = result
                        .nodes
                        .get_mut(&id)
                        .ok_or("missing TYPE11 assembly node")?;
                    for axis in 0..3 {
                        load.force[axis] += r.forces[slot][axis];
                    }
                    // I11FOR3 doubles STIF after computing the physical forces,
                    // then forms K1..K4 with absolute interpolation weights.
                    load.stiffness += 2. * r.tangent * r.geometry.weights[slot].abs();
                    result.contributions.entry(id).or_default().push([
                        r.forces[slot][0],
                        r.forces[slot][1],
                        r.forces[slot][2],
                        2. * r.tangent * r.geometry.weights[slot].abs(),
                    ]);
                }
            }
        }
        if result
            .nodes
            .values()
            .any(|n| n.force.iter().any(|v| !v.is_finite()) || !n.stiffness.is_finite())
            || !result.elastic_energy.is_finite()
            || !result.normal_dissipation.is_finite()
            || !result.kinematic_dt.is_finite()
        {
            return Err("overflowing TYPE11 force assembly".into());
        }
        result.deactivated_edges = removed.len() - self.inactive.len();
        self.inactive = removed;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_pruning_preserves_exhaustive_search_order_and_touching_bounds() {
        for length in [0_usize, 1, 2, 3, 7, 16, 33, 129] {
            let boxes: Vec<_> = (0..length)
                .map(|i| {
                    let a = [i as f64 - 20., (i % 7) as f64 - 3., (i % 3) as f64 - 1.];
                    (
                        a,
                        [
                            a[0] + if i % 7 == 0 { 50. } else { 0.5 },
                            a[1] + 0.5,
                            a[2] + 0.5,
                        ],
                    )
                })
                .collect();
            let grid = Grid::new(2., boxes.iter().copied()).unwrap();
            let mut observed = vec![usize::MAX];
            let mut marked = vec![0; length.div_ceil(64)];
            for end in 0..=length {
                for lower in [-20., -1., 0.5, 2., 7.5, 32.5, 128.5, 200.] {
                    let lo = [lower, -2., -1.];
                    let hi = [lower + 2., 2., 1.];
                    grid.overlapping(end, lo, hi, &mut marked, &mut observed);
                    let overlaps = |i: &usize| {
                        (0..3).all(|axis| {
                            boxes[*i].1[axis] >= lo[axis] && boxes[*i].0[axis] <= hi[axis]
                        })
                    };
                    observed.retain(overlaps);
                    let expected: Vec<_> = (0..end).filter(overlaps).collect();
                    assert_eq!(
                        observed, expected,
                        "length={length},end={end},lower={lower}"
                    );
                }
            }
        }
    }

    #[test]
    fn unbounded_spans_fall_back_to_the_complete_original_scan() {
        assert!(Grid::new(1., std::iter::once(([-1e10; 3], [1e10; 3]))).is_none());
        assert!(Grid::new(1., [([0.; 3], [1.; 3]), ([1e6; 3], [1e6; 3])].into_iter()).is_none());
        assert!(Grid::new(1., std::iter::repeat_n(([0.; 3], [15.; 3]), 65)).is_none());
        let grid = Grid::new(1., std::iter::once(([0.; 3], [1.; 3]))).unwrap();
        let mut observed = Vec::new();
        grid.overlapping(7, [-1e10; 3], [1e10; 3], &mut [0], &mut observed);
        assert_eq!(observed, (0..7).collect::<Vec<_>>());
    }
}
