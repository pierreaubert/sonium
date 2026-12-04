//! Original HA8 quadrilateral new-impact search on the complete contact surface.
//!
//! New/retained owners and force histories advance in source order. Nodal
//! shooting tags and boundary refresh are scheduled by the contact-stage caller.

// Rust guideline compliant 2026-10-09
use super::{
    contact::Face,
    forces::{Scene, Selected},
};
use sonium_fem::physics::solid::contact::{
    type25_intersection::{ShellSweep, shell_intersections, solid_intersection},
    type25_normal::ImpactKind,
    type25_quad_impact::{ImpactBoundary, new_quadrilateral_impact},
    type25_quad_projection::QuadAdmissionInput,
    type25_selection::{ImpactSide, NewImpactCandidate, NewImpactSelection, select_impact_side},
};

// Opt-in cycle sub-stage timers (SONIUM_HEXA_PROFILE). Buckets:
// [clone, retained, bounds, new-owner, forces] nanoseconds, then
// [queries, retained calls, new queries, new-impact calls] counts.
fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SONIUM_HEXA_PROFILE").is_some())
}
static PROFILE_NS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static PROFILE_N: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Returns accumulated contact-cycle profile counters for diagnostics.
pub fn profile_snapshot() -> ([u64; 5], [u64; 4]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        std::array::from_fn(|i| PROFILE_NS[i].load(Relaxed)),
        std::array::from_fn(|i| PROFILE_N[i].load(Relaxed)),
    )
}

fn profile_add(bucket: usize, started: Option<std::time::Instant>) {
    if let Some(t) = started {
        PROFILE_NS[bucket].fetch_add(
            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// One eligible non-retained physical secondary and its source search clocks.
#[derive(Clone, Copy, Debug)]
pub struct Query {
    pub secondary: usize,
    pub maximum_gap: f64,
    pub previous_dt: f64,
    pub negative_contact_status: bool,
}

/// Persistent local owner/history state after startup overlap initialization.
///
/// Original HA8 starts empty, as established by the retained starter listing.
/// Shooting nodes must be refreshed by the nodal-tag stage after erosion.
#[derive(Clone, Debug, Default)]
pub struct CycleState {
    pub owners: std::collections::BTreeMap<usize, Selected>,
    pub histories: std::collections::BTreeMap<
        usize,
        sonium_fem::physics::solid::contact::type25_pair::SecondaryHistory,
    >,
    pub shooting: std::collections::BTreeSet<usize>,
}

/// Contact forces and source deletion/release observations for one cycle.
#[derive(Debug)]
pub struct CycleOutput {
    pub forces: super::forces::Forces,
    pub selected: Vec<Selected>,
    pub deleted: Vec<usize>,
    pub released: Vec<usize>,
}

/// I25OPTCD current-coordinate and velocity extrema for one front face.
#[derive(Clone, Copy, Debug)]
struct FaceBounds {
    lower: [f64; 3],
    upper: [f64; 3],
    slow: [f64; 3],
    fast: [f64; 3],
    gap: f64,
}

impl FaceBounds {
    fn new(
        vertices: [[f64; 3]; 4],
        velocity: [[f64; 3]; 4],
        gap: f64,
    ) -> Result<Self, &'static str> {
        if vertices
            .iter()
            .flatten()
            .chain(velocity.iter().flatten())
            .any(|v| !v.is_finite())
            || !gap.is_finite()
            || gap < 0.
        {
            return Err("invalid HA8 source search bounds");
        }
        Ok(Self {
            lower: std::array::from_fn(|d| {
                vertices.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min)
            }),
            upper: std::array::from_fn(|d| {
                vertices
                    .iter()
                    .map(|p| p[d])
                    .fold(f64::NEG_INFINITY, f64::max)
            }),
            slow: std::array::from_fn(|d| {
                velocity.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min)
            }),
            fast: std::array::from_fn(|d| {
                velocity
                    .iter()
                    .map(|p| p[d])
                    .fold(f64::NEG_INFINITY, f64::max)
            }),
            gap,
        })
    }

    fn valid_query(point: [f64; 3], velocity: [f64; 3], secondary_gap: f64, dt: f64) -> bool {
        point.iter().chain(&velocity).all(|v| v.is_finite())
            && secondary_gap.is_finite()
            && secondary_gap >= 0.
            && dt.is_finite()
            && dt >= 0.
    }

    /// Same I25OPTCD test as `accepts` for an already-validated query.
    ///
    /// # Errors
    /// Reports margin overflow exactly like `accepts`.
    fn accepts_unchecked(
        &self,
        point: [f64; 3],
        velocity: [f64; 3],
        secondary_gap: f64,
        dt: f64,
    ) -> Result<bool, &'static str> {
        // Original I25OPTCD uses Z/Y/X order, inclusive boundaries, zero DRAD
        // and DGAPLOAD, ONEP01=1.01 and double-precision PREC=1e-8.
        for d in [2, 1, 0] {
            let speed = (self.fast[d] - velocity[d]).max(velocity[d] - self.slow[d]);
            let margin = (self.gap + secondary_gap).max(1.01 * speed * dt).max(1e-8);
            if !margin.is_finite() {
                return Err("HA8 source search bound overflow");
            }
            if point[d] < self.lower[d] - margin || point[d] > self.upper[d] + margin {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn accepts(
        &self,
        point: [f64; 3],
        velocity: [f64; 3],
        secondary_gap: f64,
        dt: f64,
    ) -> Result<bool, &'static str> {
        if !Self::valid_query(point, velocity, secondary_gap, dt) {
            return Err("invalid HA8 source search query");
        }
        self.accepts_unchecked(point, velocity, secondary_gap, dt)
    }
}

/// Conservative unions of the existing source bounds, rebuilt each force epoch.
#[derive(Debug)]
struct SearchBounds {
    faces: Vec<Option<FaceBounds>>,
    order: Vec<usize>,
    nodes: Vec<BoundsNode>,
}

#[derive(Debug)]
struct BoundsNode {
    bounds: FaceBounds,
    range: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

impl SearchBounds {
    fn new(faces: Vec<Option<FaceBounds>>) -> Self {
        let order = faces
            .iter()
            .enumerate()
            .filter_map(|(i, face)| face.as_ref().map(|_| i))
            .collect::<Vec<_>>();
        let mut tree = Self {
            faces,
            nodes: Vec::with_capacity(2 * order.len()),
            order,
        };
        if !tree.order.is_empty() {
            tree.branch(0..tree.order.len());
        }
        tree
    }

    fn branch(&mut self, range: std::ops::Range<usize>) -> usize {
        let mut bounds = self.faces[self.order[range.start]]
            .expect("only active faces enter the search hierarchy");
        for &i in &self.order[range.clone()] {
            let face = self.faces[i]
                .as_ref()
                .expect("only active faces enter the search hierarchy");
            for d in 0..3 {
                bounds.lower[d] = bounds.lower[d].min(face.lower[d]);
                bounds.upper[d] = bounds.upper[d].max(face.upper[d]);
                bounds.slow[d] = bounds.slow[d].min(face.slow[d]);
                bounds.fast[d] = bounds.fast[d].max(face.fast[d]);
            }
            bounds.gap = bounds.gap.max(face.gap);
        }
        let index = self.nodes.len();
        self.nodes.push(BoundsNode {
            bounds,
            range: range.clone(),
            children: None,
        });
        // Eight faces amortize tree traversal without requiring individual
        // allocations. Every surviving face still receives its original test.
        if range.len() > 8 {
            let mut axis = 0;
            for d in 1..3 {
                if bounds.upper[d] - bounds.lower[d] > bounds.upper[axis] - bounds.lower[axis] {
                    axis = d;
                }
            }
            // Median partition on the widest axis yields the same child
            // face sets as the previous full sort (total order with ID
            // tie-break) at linear instead of log-linear cost per node.
            let faces = &self.faces;
            let half = range.len() / 2;
            self.order[range.clone()].select_nth_unstable_by(half, |&a, &b| {
                faces[a].as_ref().expect("active search face").lower[axis]
                    .total_cmp(&faces[b].as_ref().expect("active search face").lower[axis])
                    .then(a.cmp(&b))
            });
            let middle = range.start + half;
            let left = self.branch(range.start..middle);
            let right = self.branch(middle..range.end);
            self.nodes[index].children = Some([left, right]);
        }
        index
    }

    fn candidates_into(
        &self,
        point: [f64; 3],
        velocity: [f64; 3],
        gap: f64,
        dt: f64,
        result: &mut Vec<usize>,
    ) {
        result.clear();
        if self.nodes.is_empty() {
            return;
        }
        // Balanced ranges keep depth far below this fixed stack; on
        // overflow fall back to every active face (still exact: each
        // surviving face receives its original per-face test later).
        let valid = FaceBounds::valid_query(point, velocity, gap, dt);
        let mut stack = [0usize; 64];
        let mut depth = 1usize;
        while depth > 0 {
            depth -= 1;
            let node = &self.nodes[stack[depth]];
            // Union extrema and gap make this margin at least every child
            // margin. A rejected node therefore cannot contain an accepted face.
            // If a union overflows, decline pruning: the original ordered leaf
            // tests retain their own overflow errors and early-axis behavior.
            let rejected = if valid {
                node.bounds.accepts_unchecked(point, velocity, gap, dt) == Ok(false)
            } else {
                node.bounds.accepts(point, velocity, gap, dt) == Ok(false)
            };
            if rejected {
                continue;
            }
            if let Some([left, right]) = node.children {
                if depth + 2 > stack.len() {
                    result.clear();
                    result.extend_from_slice(&self.order);
                    break;
                }
                stack[depth] = right;
                stack[depth + 1] = left;
                depth += 2;
            } else {
                result.extend_from_slice(&self.order[node.range.clone()]);
            }
        }
        // Hierarchy layout must never change source owner/tie reduction order.
        result.sort_unstable();
    }

    #[cfg(test)]
    fn candidates(&self, point: [f64; 3], velocity: [f64; 3], gap: f64, dt: f64) -> Vec<usize> {
        let mut result = Vec::new();
        self.candidates_into(point, velocity, gap, dt, &mut result);
        result
    }
}

impl Scene<'_> {
    /// Advances owners and forces atomically after boundary and nodal-tag refresh.
    ///
    /// Deleted owners exclude re-impact for one cycle. Lost retained contacts
    /// reset force history and wait until the next cycle for new-impact search.
    /// This method does not refresh geometry or advance constrained motion.
    ///
    /// # Errors
    /// Invalid queries, ownership, geometry or late force errors preserve state.
    pub fn contact_cycle(
        &self,
        queries: &[Query],
        step: super::forces::Step,
        state: &mut CycleState,
    ) -> Result<CycleOutput, &'static str> {
        use sonium_fem::physics::solid::contact::type25_pair::{PreviousImpact, SecondaryHistory};
        let mut seen = std::collections::BTreeSet::new();
        for query in queries {
            if !seen.insert(query.secondary)
                || !self
                    .topology
                    .secondary_stiffness
                    .contains_key(&query.secondary)
                || !query.previous_dt.is_finite()
                || query.previous_dt < 0.
                || !query.maximum_gap.is_finite()
                || query.maximum_gap < 0.
            {
                return Err("invalid HA8 contact-cycle query");
            }
        }
        let profile = profile_enabled();
        if profile {
            use std::sync::atomic::Ordering::Relaxed;
            PROFILE_N[0].fetch_add(queries.len() as u64, Relaxed);
        }
        let t_clone = profile.then(std::time::Instant::now);
        let mut next = state.clone();
        profile_add(0, t_clone);
        let t_retained = profile.then(std::time::Instant::now);
        // Queries carry distinct secondaries and each touches only its
        // own owner/history entries, so classification against the
        // snapshot is independent per query. Evaluate in parallel and
        // merge serially in query order; first error in order wins.
        enum Classified {
            Shooting,
            New(SecondaryHistory),
            Deleted(SecondaryHistory),
            Retained(SecondaryHistory, Option<Selected>),
        }
        let classified: Vec<Result<Classified, &'static str>> = {
            use rayon::prelude::*;
            queries
                .par_iter()
                .with_min_len(32)
                .map(|&query| {
                    if next.shooting.contains(&query.secondary) {
                        return Ok(Classified::Shooting);
                    }
                    let Some(mut old) = next.owners.get(&query.secondary).copied() else {
                        let mut history = next
                            .histories
                            .get(&query.secondary)
                            .copied()
                            .unwrap_or_default();
                        history.prepare_cycle(PreviousImpact::None);
                        return Ok(Classified::New(history));
                    };
                    if old.secondary != query.secondary {
                        return Err("HA8 contact owner key mismatch");
                    }
                    let index = old
                        .segment
                        .checked_sub(1)
                        .ok_or("invalid HA8 cycle owner")?;
                    let segment = self
                        .topology
                        .segments
                        .get(index)
                        .ok_or("unknown HA8 cycle owner")?;
                    let mut history = next
                        .histories
                        .get(&query.secondary)
                        .copied()
                        .unwrap_or_default();
                    if segment.stiffness == 0. {
                        history.prepare_cycle(PreviousImpact::Deleted);
                        return Ok(Classified::Deleted(history));
                    }
                    history.prepare_cycle(PreviousImpact::Retained);
                    old.maximum_gap = query.maximum_gap;
                    if profile {
                        PROFILE_N[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let winner = self.retained_owner(old)?;
                    Ok(Classified::Retained(history, winner))
                })
                .collect()
        };
        let mut selected = Vec::new();
        let mut deleted = Vec::new();
        let mut released = Vec::new();
        let mut new_queries = Vec::new();
        for (&query, item) in queries.iter().zip(classified) {
            match item? {
                Classified::Shooting => {
                    next.owners.remove(&query.secondary);
                }
                Classified::New(history) => {
                    next.histories.insert(query.secondary, history);
                    new_queries.push(query);
                }
                Classified::Deleted(history) => {
                    next.histories.insert(query.secondary, history);
                    next.owners.remove(&query.secondary);
                    deleted.push(query.secondary);
                }
                Classified::Retained(history, Some(winner)) => {
                    next.histories.insert(query.secondary, history);
                    next.owners.insert(query.secondary, winner);
                    selected.push(winner);
                }
                Classified::Retained(_, None) => {
                    next.owners.remove(&query.secondary);
                    next.histories
                        .insert(query.secondary, SecondaryHistory::default());
                    released.push(query.secondary);
                }
            }
        }
        profile_add(1, t_retained);
        if profile {
            PROFILE_N[2].fetch_add(
                new_queries.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let t_bounds = profile.then(std::time::Instant::now);
        let bounds = if new_queries.is_empty() {
            None
        } else {
            Some(self.search_bounds()?)
        };
        profile_add(2, t_bounds);
        let t_new = profile.then(std::time::Instant::now);
        // New-owner selection is a pure read of scene and bounds per
        // query; evaluate in parallel, merge in query order.
        let winners: Vec<Result<Option<Selected>, &'static str>> = {
            use rayon::prelude::*;
            new_queries
                .par_iter()
                .with_min_len(32)
                .map_with(Vec::new(), |scratch, &query| {
                    self.select_new_owner(query, bounds.as_ref(), scratch)
                })
                .collect()
        };
        for (query, winner) in new_queries.into_iter().zip(winners) {
            if let Some(winner) = winner? {
                next.owners.insert(query.secondary, winner);
                selected.push(winner);
            }
        }
        profile_add(3, t_new);
        let t_forces = profile.then(std::time::Instant::now);
        let forces = self.forces(&selected, step, &mut next.histories)?;
        profile_add(4, t_forces);
        *state = next;
        Ok(CycleOutput {
            forces,
            selected,
            deleted,
            released,
        })
    }

    fn impact_boundary(&self, index: usize, reverse: bool) -> Result<ImpactBoundary, &'static str> {
        let segment = self
            .topology
            .segments
            .get(index)
            .ok_or("unknown HA8 impact face")?;
        let face = self
            .geometry
            .faces
            .get(index)
            .ok_or("missing HA8 impact face")?;
        if face.nodes != segment.nodes || !face.active {
            return Err("stale HA8 impact geometry");
        }
        let normals = self
            .geometry
            .edge_normals
            .get(index)
            .ok_or("missing HA8 impact normals")?;
        let neighbors = self
            .topology
            .neighbors
            .get(index)
            .ok_or("missing HA8 impact neighbors")?;
        // Source reverse face edge and node permutations differ.
        let edges = if reverse { [0, 3, 2, 1] } else { [0, 1, 2, 3] };
        let nodes = if reverse { [1, 0, 3, 2] } else { [0, 1, 2, 3] };
        let mut result = ImpactBoundary {
            neighbors: [false; 4],
            normals: [[0.; 3]; 4],
            corners: [None; 4],
        };
        for k in 0..4 {
            result.neighbors[k] = neighbors[edges[k]].is_some();
            result.normals[k] = normals[edges[k]].map(f64::from);
            let vertex = face.vertices[nodes[k]];
            if *self
                .geometry
                .boundary
                .counts
                .get(vertex)
                .ok_or("missing HA8 impact vertex")?
                != 0
            {
                result.corners[k] = Some(
                    *self
                        .geometry
                        .boundary
                        .corners
                        .get(vertex)
                        .ok_or("missing HA8 impact corner")?,
                );
            }
        }
        Ok(result)
    }

    /// Evaluates one front solid or shell face and arbitrates shell sides.
    ///
    /// Current-minus-DT1-times-velocity supplies the original INACTI5 sweep.
    /// Reverse shell normals, neighbors and corners use front-face indexing
    /// until side arbitration converts the winner into its own orientation.
    ///
    /// # Errors
    /// Rejects unknown/inactive/reverse/self faces, invalid clocks or geometry.
    pub fn new_impact(
        &self,
        query: Query,
        segment_id: usize,
    ) -> Result<Option<ImpactSide>, &'static str> {
        if !query.previous_dt.is_finite()
            || query.previous_dt < 0.
            || !query.maximum_gap.is_finite()
            || query.maximum_gap < 0.
        {
            return Err("invalid HA8 new-impact query");
        }
        let index = segment_id
            .checked_sub(1)
            .ok_or("invalid HA8 impact segment")?;
        let segment = self
            .topology
            .segments
            .get(index)
            .ok_or("unknown HA8 impact segment")?;
        let shell = matches!(segment.face, Face::Shell(_));
        if segment.stiffness <= 0.
            || segment.nodes.contains(&query.secondary)
            || (shell && segment.prepared.segment_type <= 0)
        {
            return Err("HA8 impact requires an active nonself front face");
        }
        let secondary_gap = *self
            .topology
            .secondary_gaps
            .get(&query.secondary)
            .ok_or("unknown HA8 impact secondary")?;
        let point = self
            .position_of(query.secondary)
            .ok_or("missing HA8 impact secondary coordinate")?;
        let velocity = self
            .velocity_of(query.secondary)
            .ok_or("missing HA8 impact secondary velocity")?;
        let previous_point = std::array::from_fn(|k| point[k] - query.previous_dt * velocity[k]);
        let mut vertices = [[0.; 3]; 4];
        let mut previous = [[0.; 3]; 4];
        for (i, n) in segment.nodes.into_iter().enumerate() {
            vertices[i] = self.position_of(n).ok_or("missing HA8 impact coordinate")?;
            let v = self.velocity_of(n).ok_or("missing HA8 impact velocity")?;
            previous[i] = std::array::from_fn(|k| vertices[i][k] - query.previous_dt * v[k]);
        }
        let sweep = ShellSweep {
            current: vertices,
            previous,
            current_point: point,
            previous_point,
            triangle: false,
        };
        let (intersections, repeated) = if shell {
            (shell_intersections(sweep)?, false)
        } else {
            let hit = solid_intersection(sweep, query.negative_contact_status)?;
            ([hit.intersects, false], hit.repeated)
        };
        let blank = ImpactBoundary {
            neighbors: [false; 4],
            normals: [[0.; 3]; 4],
            corners: [None; 4],
        };
        let mut boundaries = [self.impact_boundary(index, false)?, blank];
        let mut indices = [index, index];
        if shell {
            indices[1] = usize::try_from(segment.prepared.segment_type)
                .map_err(|_| "invalid HA8 reverse face")?
                .checked_sub(1)
                .ok_or("invalid HA8 reverse face")?;
            boundaries[1] = self.impact_boundary(indices[1], true)?;
        }
        let impact = new_quadrilateral_impact(
            QuadAdmissionInput {
                vertices,
                point,
                nodal_gaps: segment.gap.nodal,
                secondary_gap,
                maximum_gap: query.maximum_gap,
                minimum_radius: 0.,
                gap_increment: 0.,
                shell,
                positive_stiffness: true,
                negative_contact_status: query.negative_contact_status,
                intersections,
            },
            boundaries,
            repeated,
        )?;
        let sides = std::array::from_fn::<_, 2, _>(|side| {
            impact.admission.subtriangles[side].map(|i| ImpactSide {
                local_segment: indices[side] + 1,
                subtriangle: (i + 1) as u8,
                penetration: impact.penetration[side],
                coordinates: impact.admission.projection.triangles[i].closest_coordinates,
                far: impact.far[side],
            })
        });
        select_impact_side(sides[0], sides[1])
    }

    fn retained_input(
        &self,
        owner: Selected,
        segment_id: usize,
        previous_vertices: [Option<usize>; 4],
    ) -> Result<sonium_fem::physics::solid::contact::type25_retained::RetainedInput, &'static str>
    {
        use sonium_fem::physics::solid::contact::type25_retained::RetainedInput;
        let index = segment_id
            .checked_sub(1)
            .ok_or("invalid HA8 retained face")?;
        let segment = self
            .topology
            .segments
            .get(index)
            .ok_or("unknown HA8 retained face")?;
        if segment.stiffness <= 0. || segment.nodes.contains(&owner.secondary) {
            return Err("invalid or deleted HA8 retained face");
        }
        let mut vertices = [[0.; 3]; 4];
        for (i, n) in segment.nodes.into_iter().enumerate() {
            vertices[i] = self
                .position_of(n)
                .ok_or("missing HA8 retained coordinate")?;
        }
        Ok(RetainedInput {
            vertices,
            point: self
                .position_of(owner.secondary)
                .ok_or("missing HA8 retained secondary")?,
            triangle: false,
            nodal_gaps: segment.gap.nodal,
            secondary_gap: *self
                .topology
                .secondary_gaps
                .get(&owner.secondary)
                .ok_or("unknown HA8 retained secondary")?,
            maximum_gap: owner.maximum_gap,
            minimum_radius: 0.,
            gap_increment: 0.,
            shell_contact: matches!(segment.face, Face::Shell(_)),
            positive_stiffness: true,
            sliding_vertices: self
                .geometry
                .faces
                .get(index)
                .ok_or("missing HA8 retained vertices")?
                .vertices
                .map(|v| previous_vertices.contains(&Some(v))),
            // Original direct BCS apply to master170 and fixed shell obstacles.
            // Solid mains have no direct ICODT; shell mains bypass this filter.
            blocked_axes: [false; 3],
            boundary: self.impact_boundary(index, false)?,
        })
    }

    /// Rechecks a surviving owner and searches source marked-vertex replacements.
    ///
    /// The previous-owner pass precedes sparse sliding preparation. A rejected
    /// contact can be released, but never enters new-impact search in this pass.
    /// No normal/friction history is advanced here.
    ///
    /// # Errors
    /// Rejects deleted/self owners, invalid subtriangles, geometry or topology.
    pub fn retained_owner(&self, owner: Selected) -> Result<Option<Selected>, &'static str> {
        use sonium_fem::physics::solid::contact::{
            type25_retained::{
                prepare_sliding_vertices, previous_owner_geometry, retained_candidate,
            },
            type25_selection::{
                SlidingCandidate, SlidingFace, SlidingSelection, sliding_candidates,
            },
        };
        let index = owner
            .segment
            .checked_sub(1)
            .ok_or("invalid HA8 retained owner")?;
        let previous = previous_owner_geometry(
            self.retained_input(owner, owner.segment, [None; 4])?,
            owner.subtriangle,
        )?;
        let mut winner = previous
            .candidate
            .filter(|c| c.penetration > 0.)
            .map(|c| (owner.segment, c));
        if previous.requires_sliding && previous.candidate.is_some() {
            let prepared = prepare_sliding_vertices(
                previous,
                false,
                owner.subtriangle,
                self.topology.vertex_ids(index)?,
            )?;
            let mut reduction = SlidingSelection::new(SlidingCandidate {
                global_segment: owner.segment,
                local_segment: owner.segment,
                subtriangle: u8::try_from(owner.subtriangle + 1)
                    .map_err(|_| "invalid HA8 retained subtriangle")?,
                distance_squared: prepared.distance_squared,
            })?;
            let count = self.topology.segments.len();
            let mut faces = Vec::with_capacity(count);
            for (i, segment) in self.topology.segments.iter().enumerate() {
                let encoded = segment.prepared.segment_type.unsigned_abs() as usize;
                let opposite = if encoded == 0 {
                    None
                } else {
                    Some(if encoded > count {
                        encoded - count - 1
                    } else {
                        encoded - 1
                    })
                };
                faces.push(SlidingFace {
                    global_segment: segment.id,
                    nodes: segment.nodes,
                    vertices: self.topology.vertex_ids(i)?,
                    stiffness: segment.stiffness,
                    opposite,
                    excluded: false,
                });
            }
            for i in sliding_candidates(
                &faces,
                self.topology.vertices.count,
                prepared.vertices,
                index,
                owner.secondary,
            )? {
                let segment_id = self.topology.segments[i].id;
                let candidate = retained_candidate(self.retained_input(
                    owner,
                    segment_id,
                    prepared.vertices,
                )?)?;
                if let Some(candidate) = candidate.filter(|c| c.penetration > 0.)
                    && reduction.consider(SlidingCandidate {
                        global_segment: segment_id,
                        local_segment: segment_id,
                        subtriangle: (candidate.subtriangle + 1) as u8,
                        distance_squared: candidate.projection.squared_distance,
                    })?
                {
                    winner = Some((segment_id, candidate));
                }
            }
        }
        Ok(winner.map(|(segment, candidate)| Selected {
            segment,
            subtriangle: candidate.subtriangle,
            coordinates: candidate.projection.closest_coordinates,
            impact: ImpactKind::Existing,
            ..owner
        }))
    }

    fn search_bounds(&self) -> Result<SearchBounds, &'static str> {
        let mut bounds = Vec::with_capacity(self.topology.segments.len());
        for segment in &self.topology.segments {
            if segment.stiffness <= 0.
                || (matches!(segment.face, Face::Shell(_)) && segment.prepared.segment_type <= 0)
            {
                bounds.push(None);
                continue;
            }
            let mut positions = [[0.; 3]; 4];
            let mut velocity = [[0.; 3]; 4];
            for (i, n) in segment.nodes.into_iter().enumerate() {
                positions[i] = self
                    .position_of(n)
                    .ok_or("missing HA8 search bound position")?;
                velocity[i] = self
                    .velocity_of(n)
                    .ok_or("missing HA8 search bound velocity")?;
            }
            bounds.push(Some(FaceBounds::new(
                positions,
                velocity,
                segment.gap.sorting,
            )?));
        }
        Ok(SearchBounds::new(bounds))
    }

    /// Selects a new owner after original I25OPTCD axis-aligned rejection.
    ///
    /// Current geometry and velocity bounds are cached once per cycle. Stable
    /// global IDs preserve the original greatest-penetration/global-ID reduction.
    /// The caller excludes retained, shooting and just-deleted secondaries.
    ///
    /// # Errors
    /// Rejects invalid queries, physical state, bound overflow or stale geometry.
    #[cfg(test)]
    pub fn new_owner(&self, query: Query) -> Result<Option<Selected>, &'static str> {
        self.select_new_owner(query, Some(&self.search_bounds()?), &mut Vec::new())
    }

    fn select_new_owner(
        &self,
        query: Query,
        bounds: Option<&SearchBounds>,
        scratch: &mut Vec<usize>,
    ) -> Result<Option<Selected>, &'static str> {
        if !self
            .topology
            .secondary_stiffness
            .contains_key(&query.secondary)
        {
            return Err("unknown HA8 new-owner secondary");
        }
        if !query.maximum_gap.is_finite()
            || query.maximum_gap < 0.
            || !query.previous_dt.is_finite()
            || query.previous_dt < 0.
        {
            return Err("invalid HA8 owner-search query");
        }
        let point = self
            .position_of(query.secondary)
            .ok_or("missing HA8 search secondary coordinate")?;
        let velocity = self
            .velocity_of(query.secondary)
            .ok_or("missing HA8 search secondary velocity")?;
        let gap = *self
            .topology
            .secondary_gaps
            .get(&query.secondary)
            .ok_or("missing HA8 search secondary gap")?;
        let mut reduction = NewImpactSelection::default();
        let mut selected = None;
        // Query clocks were validated above; point/velocity/gap are
        // validated once here so per-face tests can skip revalidation.
        // Invalid state keeps the original per-face error path.
        let valid = FaceBounds::valid_query(point, velocity, gap, query.previous_dt);
        match bounds {
            Some(tree) => tree.candidates_into(point, velocity, gap, query.previous_dt, scratch),
            None => {
                scratch.clear();
                scratch.extend(0..self.topology.segments.len());
            }
        }
        for &index in &*scratch {
            let segment = &self.topology.segments[index];
            if segment.stiffness <= 0.
                || segment.nodes.contains(&query.secondary)
                || (matches!(segment.face, Face::Shell(_)) && segment.prepared.segment_type <= 0)
            {
                continue;
            }
            if let Some(bounds) = bounds {
                let bound = bounds
                    .faces
                    .get(segment.id - 1)
                    .ok_or("missing HA8 cached search face")?
                    .as_ref()
                    .ok_or("missing active HA8 search bound")?;
                let accepted = if valid {
                    bound.accepts_unchecked(point, velocity, gap, query.previous_dt)?
                } else {
                    bound.accepts(point, velocity, gap, query.previous_dt)?
                };
                if !accepted {
                    continue;
                }
            }
            if profile_enabled() {
                PROFILE_N[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(side) = self.new_impact(query, segment.id)?
                && reduction.consider(NewImpactCandidate {
                    global_segment: side.local_segment,
                    local_segment: side.local_segment,
                    subtriangle: side.subtriangle,
                    penetration: side.penetration,
                })?
            {
                selected = Some(Selected {
                    secondary: query.secondary,
                    segment: side.local_segment,
                    subtriangle: usize::from(side.subtriangle - 1),
                    coordinates: side.coordinates,
                    maximum_gap: query.maximum_gap,
                    impact: ImpactKind::New,
                });
            }
        }
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{contact::Topology, model};
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn cached_bounds_match_every_original_axis_control() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_search_bounds_reference.json"
        ))
        .unwrap();
        let rows = reference["records"].as_array().unwrap();
        assert_eq!(rows.len(), 548);
        for (i, row) in rows.iter().enumerate() {
            let positions = serde_json::from_value(row["vertices"].clone()).unwrap();
            let velocity = serde_json::from_value(row["main_velocity"].clone()).unwrap();
            let bound =
                FaceBounds::new(positions, velocity, row["main_gap"].as_f64().unwrap()).unwrap();
            let actual = bound
                .accepts(
                    serde_json::from_value(row["point"].clone()).unwrap(),
                    serde_json::from_value(row["secondary_velocity"].clone()).unwrap(),
                    row["secondary_gap"].as_f64().unwrap(),
                    row["dt"].as_f64().unwrap(),
                )
                .unwrap();
            assert_eq!(actual, row["accepted"].as_bool().unwrap(), "control{i}");
        }
        let zero = [[0.; 3]; 4];
        assert!(FaceBounds::new(zero, zero, f64::NAN).is_err());
        let bound = FaceBounds::new(zero, zero, 0.).unwrap();
        assert!(bound.accepts([0.; 3], [f64::MAX; 3], 0., f64::MAX).is_err());
        assert!(bound.accepts([0.; 3], [0.; 3], 0., -1.).is_err());
    }

    #[test]
    fn hierarchy_preserves_every_exhaustive_hit_and_original_face_order() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_search_bounds_reference.json"
        ))
        .unwrap();
        let rows = reference["records"].as_array().unwrap();
        let faces = rows
            .iter()
            .map(|row| {
                Some(
                    FaceBounds::new(
                        serde_json::from_value(row["vertices"].clone()).unwrap(),
                        serde_json::from_value(row["main_velocity"].clone()).unwrap(),
                        row["main_gap"].as_f64().unwrap(),
                    )
                    .unwrap(),
                )
            })
            .chain([None])
            .collect();
        let tree = SearchBounds::new(faces);
        for row in rows {
            let point = serde_json::from_value(row["point"].clone()).unwrap();
            let velocity = serde_json::from_value(row["secondary_velocity"].clone()).unwrap();
            let gap = row["secondary_gap"].as_f64().unwrap();
            let dt = row["dt"].as_f64().unwrap();
            let candidates = tree.candidates(point, velocity, gap, dt);
            assert!(candidates.windows(2).all(|w| w[0] < w[1]));
            for (i, face) in tree.faces.iter().enumerate() {
                if let Some(face) = face
                    && face.accepts(point, velocity, gap, dt).unwrap()
                {
                    assert!(
                        candidates.binary_search(&i).is_ok(),
                        "lost original face {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn hierarchy_declines_pruning_on_overflow_and_handles_no_active_faces() {
        let bound = FaceBounds::new([[0.; 3]; 4], [[f64::MAX; 3]; 4], 0.).unwrap();
        let tree = SearchBounds::new(vec![Some(bound); 17]);
        assert_eq!(
            tree.candidates([0.; 3], [0.; 3], 0., f64::MAX),
            (0..17).collect::<Vec<_>>()
        );
        let empty = SearchBounds::new(vec![None; 17]);
        assert!(empty.candidates([0.; 3], [0.; 3], 0., 1.).is_empty());
    }

    #[test]
    fn original_face_neighborhood_owners_agree_with_exhaustive_oracle() {
        let source: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_selected_forces_reference.json"
        ))
        .unwrap();
        let model = model::original().unwrap();
        for row in source["records"].as_array().unwrap() {
            let positions = serde_json::from_value(row["positions"].clone()).unwrap();
            let velocity = serde_json::from_value(row["velocity"].clone()).unwrap();
            let erased: Vec<usize> = serde_json::from_value(row["erased"].clone()).unwrap();
            let mut topology = Topology::new(&model).unwrap();
            topology.erode(&erased, &model.positions).unwrap();
            let geometry = topology.refresh_geometry(&positions).unwrap();
            let scene = Scene {
                topology: &topology,
                geometry: &geometry,
                positions: &positions,
                velocity: &velocity,
                mass: &model.mass,
                slots: &[],
                pos_flat: &[],
                vel_flat: &[],
                mass_flat: &[],
            };
            let query = Query {
                secondary: row["secondary_node"].as_u64().unwrap() as usize,
                maximum_gap: 1e30,
                previous_dt: row["dt"].as_f64().unwrap(),
                negative_contact_status: false,
            };
            let signature = |owner: Option<Selected>| {
                owner.map(|s| {
                    (
                        s.secondary,
                        s.segment,
                        s.subtriangle,
                        s.coordinates,
                        s.maximum_gap,
                    )
                })
            };
            assert_eq!(
                signature(scene.new_owner(query).unwrap()),
                signature(
                    scene
                        .select_new_owner(query, None, &mut Vec::new())
                        .unwrap()
                ),
                "{}",
                row["label"]
            );
        }
    }

    #[test]
    fn complete_original_startup_has_no_new_owner() {
        let model = model::original().unwrap();
        let mut topology = Topology::new(&model).unwrap();
        let geometry = topology.refresh_geometry(&model.positions).unwrap();
        let velocity = model
            .positions
            .keys()
            .map(|&n| (n, [0.; 3]))
            .collect::<BTreeMap<_, _>>();
        let scene = Scene {
            topology: &topology,
            geometry: &geometry,
            positions: &model.positions,
            velocity: &velocity,
            mass: &model.mass,
            slots: &[],
            pos_flat: &[],
            vel_flat: &[],
            mass_flat: &[],
        };
        // Startup geometry is checked independently by the actual original starter,
        // with a positive overlap control retained alongside its empty report.
        for &secondary in topology.secondary_stiffness.keys() {
            assert!(
                scene
                    .new_owner(Query {
                        secondary,
                        maximum_gap: 1e30,
                        previous_dt: 0.,
                        negative_contact_status: false
                    })
                    .unwrap()
                    .is_none(),
                "secondary {secondary}"
            );
        }
    }
    #[test]
    fn original_solid_crossing_and_both_shell_sides_use_physical_quad_orientation() {
        let model = model::original().unwrap();
        for family in ["solid", "shell", "exposed"] {
            for side in [-1., 1.] {
                let mut topology = Topology::new(&model).unwrap();
                let update = if family == "exposed" {
                    topology
                        .erode(
                            &model
                                .bricks
                                .iter()
                                .filter(|b| b.part == 2)
                                .map(|b| b.id)
                                .collect::<Vec<_>>(),
                            &model.positions,
                        )
                        .unwrap()
                } else {
                    Default::default()
                };
                let segment = topology
                    .segments
                    .iter()
                    .find(|s| {
                        s.stiffness > 0.
                            && match family {
                                "shell" => {
                                    matches!(s.face, Face::Shell(_)) && s.prepared.segment_type > 0
                                }
                                "exposed" => update.activated.contains(&s.id),
                                _ => matches!(s.face, Face::Solid(_)),
                            }
                    })
                    .unwrap()
                    .clone();
                let secondary = *model
                    .free
                    .iter()
                    .find(|n| !segment.nodes.contains(n))
                    .unwrap();
                let mut positions = model.positions.clone();
                let p = segment.nodes.map(|n| positions[&n]);
                let center: [f64; 3] =
                    std::array::from_fn(|k| p.iter().map(|p| p[k]).sum::<f64>() * 0.25);
                let a: [f64; 3] = std::array::from_fn(|k| p[0][k] - center[k]);
                let b: [f64; 3] = std::array::from_fn(|k| p[1][k] - center[k]);
                let raw = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let length = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
                let normal = raw.map(|v| v / length);
                // Interior of sector zero, avoiding centroid and shared-sector ties.
                let surface: [f64; 3] =
                    std::array::from_fn(|k| 0.48 * center[k] + 0.21 * p[0][k] + 0.31 * p[1][k]);
                positions.insert(
                    secondary,
                    std::array::from_fn(|k| surface[k] + side * 0.1 * normal[k]),
                );
                let mut velocity = positions
                    .keys()
                    .map(|&n| (n, [0.; 3]))
                    .collect::<BTreeMap<_, _>>();
                // Solids cross the face; shells approach within their finite gap.
                // A shell crossing admits its incoming side even after passing
                // through the midplane, so stationary gap controls isolate sides.
                velocity.insert(
                    secondary,
                    normal.map(|v| {
                        if family == "shell" {
                            0.
                        } else {
                            side * 0.2 * v
                        }
                    }),
                );
                let geometry = topology.refresh_geometry(&positions).unwrap();
                let scene = Scene {
                    topology: &topology,
                    geometry: &geometry,
                    positions: &positions,
                    velocity: &velocity,
                    mass: &model.mass,
                    slots: &[],
                    pos_flat: &[],
                    vel_flat: &[],
                    mass_flat: &[],
                };
                let query = Query {
                    secondary,
                    maximum_gap: 10.,
                    previous_dt: 1.,
                    negative_contact_status: false,
                };
                let hit = scene.new_impact(query, segment.id).unwrap();
                if family != "shell" && side > 0. {
                    assert!(hit.is_none(), "outward solid crossing {family}");
                    continue;
                }
                let hit = hit.unwrap();
                let expected_id = if family == "shell" && side < 0. {
                    segment.prepared.segment_type as usize
                } else {
                    segment.id
                };
                assert_eq!(hit.local_segment, expected_id, "{family} {side}");
                assert!(
                    (hit.penetration - if family == "shell" { 0.65 } else { 0.1 }).abs() < 1e-12,
                    "{family} {side}: {hit:?}"
                );
                let retained = scene
                    .retained_owner(Selected {
                        secondary,
                        segment: hit.local_segment,
                        subtriangle: usize::from(hit.subtriangle - 1),
                        coordinates: hit.coordinates,
                        maximum_gap: 10.,
                        impact: ImpactKind::New,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(retained.segment, expected_id);
                assert!(matches!(retained.impact, ImpactKind::Existing));
                let force_geometry = scene
                    .sample(Selected {
                        secondary,
                        segment: hit.local_segment,
                        subtriangle: usize::from(hit.subtriangle - 1),
                        coordinates: hit.coordinates,
                        maximum_gap: 10.,
                        impact: ImpactKind::New,
                    })
                    .unwrap();
                assert!((force_geometry.contact.penetration - hit.penetration).abs() < 1e-12);
                let expected = if family == "shell" { side } else { 1. };
                for (actual, n) in force_geometry.contact.normal.into_iter().zip(normal) {
                    assert!((actual - expected * n).abs() < 1e-12);
                }
                assert!(
                    scene
                        .new_impact(
                            Query {
                                previous_dt: f64::NAN,
                                ..query
                            },
                            segment.id
                        )
                        .is_err()
                );
                assert!(
                    scene
                        .new_impact(
                            Query {
                                secondary: segment.nodes[0],
                                ..query
                            },
                            segment.id
                        )
                        .is_err()
                );
            }
        }
    }
    #[test]
    fn cycle_release_reimpact_deletion_and_late_force_failure_preserve_source_schedule() {
        use super::super::forces::Step;
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_selected_forces_reference.json"
        ))
        .unwrap();
        let model = model::original().unwrap();
        for family in ["solid_closing", "shell_front_closing"] {
            let row = fixture["records"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["label"] == family)
                .unwrap();
            let positions: BTreeMap<usize, [f64; 3]> =
                serde_json::from_value(row["positions"].clone()).unwrap();
            let mut velocity: BTreeMap<usize, [f64; 3]> =
                serde_json::from_value(row["velocity"].clone()).unwrap();
            let secondary = row["secondary_node"].as_u64().unwrap() as usize;
            let owner = Selected {
                secondary,
                segment: row["segment"].as_u64().unwrap() as usize,
                subtriangle: row["subtriangle"].as_u64().unwrap() as usize,
                coordinates: serde_json::from_value(row["coordinates"].clone()).unwrap(),
                maximum_gap: 1e30,
                impact: ImpactKind::Existing,
            };
            let mut topology = Topology::new(&model).unwrap();
            let geometry = topology.refresh_geometry(&positions).unwrap();
            let mut state = CycleState::default();
            state.owners.insert(secondary, owner);
            let query = Query {
                secondary,
                maximum_gap: 1e30,
                previous_dt: 1e-4,
                negative_contact_status: false,
            };
            let step = Step {
                dt: 1e-4,
                velocity_dt: 1e-4,
                startup: false,
            };
            let scene = Scene {
                topology: &topology,
                geometry: &geometry,
                positions: &positions,
                velocity: &velocity,
                mass: &model.mass,
                slots: &[],
                pos_flat: &[],
                vel_flat: &[],
                mass_flat: &[],
            };
            let output = scene.contact_cycle(&[query], step, &mut state).unwrap();
            assert_eq!(output.selected.len(), 1);
            assert_eq!(output.forces.pairs.len(), 1);
            assert!(output.deleted.is_empty());
            assert!(output.released.is_empty());
            let before = state.clone();
            velocity.insert(secondary, [f64::NAN, 0., 0.]);
            let scene = Scene {
                topology: &topology,
                geometry: &geometry,
                positions: &positions,
                velocity: &velocity,
                mass: &model.mass,
                slots: &[],
                pos_flat: &[],
                vel_flat: &[],
                mass_flat: &[],
            };
            assert!(scene.contact_cycle(&[query], step, &mut state).is_err());
            assert_eq!(state.histories, before.histories);
            assert_eq!(
                state.owners[&secondary].segment,
                before.owners[&secondary].segment
            );
            assert_eq!(
                state.owners[&secondary].coordinates,
                before.owners[&secondary].coordinates
            );
            velocity.insert(
                secondary,
                serde_json::from_value(row["secondary_velocity"].clone()).unwrap(),
            );
            if family == "shell_front_closing" {
                let scene = Scene {
                    topology: &topology,
                    geometry: &geometry,
                    positions: &positions,
                    velocity: &velocity,
                    mass: &model.mass,
                    slots: &[],
                    pos_flat: &[],
                    vel_flat: &[],
                    mass_flat: &[],
                };
                let released = scene
                    .contact_cycle(
                        &[Query {
                            maximum_gap: 0.,
                            ..query
                        }],
                        step,
                        &mut state,
                    )
                    .unwrap();
                assert_eq!(released.released, vec![secondary]);
                assert!(released.selected.is_empty());
                assert!(state.owners.is_empty());
                assert_eq!(state.histories[&secondary].history(), &Default::default());
                let reimpact = scene.contact_cycle(&[query], step, &mut state).unwrap();
                assert_eq!(reimpact.selected.len(), 1);
                assert!(matches!(reimpact.selected[0].impact, ImpactKind::New));
            } else {
                let removed = match &topology.segments[owner.segment - 1].face {
                    Face::Solid(ids) => ids.clone(),
                    _ => unreachable!(),
                };
                topology.erode(&removed, &positions).unwrap();
                let geometry = topology.refresh_geometry(&positions).unwrap();
                let scene = Scene {
                    topology: &topology,
                    geometry: &geometry,
                    positions: &positions,
                    velocity: &velocity,
                    mass: &model.mass,
                    slots: &[],
                    pos_flat: &[],
                    vel_flat: &[],
                    mass_flat: &[],
                };
                let deleted = scene.contact_cycle(&[query], step, &mut state).unwrap();
                assert_eq!(deleted.deleted, vec![secondary]);
                assert!(deleted.selected.is_empty());
                assert!(!state.histories[&secondary].eligible());
                assert!(state.owners.is_empty());
                scene.contact_cycle(&[query], step, &mut state).unwrap();
                assert!(state.histories[&secondary].eligible());
            }
        }
    }
}
