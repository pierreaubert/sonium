//! Winning-owner reductions for new and retained TYPE25 impacts.

// Rust guideline compliant 2026-02-21

/// One admitted side before new-impact front/back arbitration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactSide {
    pub local_segment: usize,
    /// One through four, expressed in the front face's subtriangle order.
    pub subtriangle: u8,
    pub penetration: f64,
    /// Closest-point coordinates, expressed in the front face's orientation.
    pub coordinates: [f64; 2],
    pub far: u8,
}

/// Selects a new impact's side and converts reverse-side projection coordinates.
///
/// Inputs have already passed intersection/gap admission and penetration correction.
/// Equal penetrations, including positive ties, admit neither side. A reverse winner
/// swaps coordinates and maps subtriangles using source ITPERM = [1, 4, 3, 2].
/// The returned side is expressed in the winning face's orientation.
///
/// # Errors
/// Rejects invalid source handles, subtriangles, distances, coordinates, or FAR flags.
pub fn select_impact_side(
    front: Option<ImpactSide>,
    reverse: Option<ImpactSide>,
) -> Result<Option<ImpactSide>, &'static str> {
    for side in [front, reverse].into_iter().flatten() {
        if side.local_segment == 0
            || side.local_segment > i32::MAX as usize
            || !(1..=4).contains(&side.subtriangle)
            || !side.penetration.is_finite()
            || side.penetration < 0.
            || side.coordinates.iter().any(|x| !x.is_finite())
            || side.far > 3
        {
            return Err("invalid TYPE25 impact side");
        }
    }
    let a = front.map_or(0., |side| side.penetration);
    let b = reverse.map_or(0., |side| side.penetration);
    if a > b {
        Ok(front)
    } else if b > a {
        Ok(reverse.map(|mut side| {
            side.subtriangle = [1, 4, 3, 2][usize::from(side.subtriangle - 1)];
            side.coordinates.swap(0, 1);
            side
        }))
    } else {
        Ok(None)
    }
}

/// An admitted candidate after geometry, side selection and membership filtering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewImpactCandidate {
    /// Positive source MSEGLO ID, required for source-compatible tie ordering.
    pub global_segment: usize,
    /// Positive source-local segment index or an equivalent caller-owned handle.
    pub local_segment: usize,
    /// Selected subtriangle, in the chosen face's orientation (one through four).
    pub subtriangle: u8,
    pub penetration: f64,
}

/// Per-secondary reduction for I25DST3_22's new-impact branch.
///
/// Construct a fresh reduction for each eligible non-retained secondary in
/// each cycle. The selected owner receives negative IRTLM status in the source.
/// Retained-contact sliding and deletion-cycle admission are separate paths.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NewImpactSelection {
    selected: Option<NewImpactCandidate>,
}

impl NewImpactSelection {
    /// Returns the greatest-penetration owner, or none before any admitted candidate.
    pub fn selected(&self) -> Option<NewImpactCandidate> {
        self.selected
    }

    /// Considers an admitted candidate, breaking exact ties by larger global segment ID.
    ///
    /// Returns whether the candidate replaced the current selection. Equal
    /// penetration and equal global ID retain the first candidate, including
    /// its local index and subtriangle. No tolerance is applied to the tie.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite penetration, invalid source segment IDs,
    /// or a subtriangle outside one through four. Errors preserve selection.
    pub fn consider(&mut self, candidate: NewImpactCandidate) -> Result<bool, &'static str> {
        if !candidate.penetration.is_finite()
            || candidate.penetration <= 0.
            || candidate.global_segment == 0
            || candidate.global_segment > i32::MAX as usize
            || candidate.local_segment == 0
            || candidate.local_segment > i32::MAX as usize
            || !(1..=4).contains(&candidate.subtriangle)
        {
            return Err("invalid admitted TYPE25 new impact");
        }
        let replace = self.selected.is_none_or(|old| {
            old.penetration < candidate.penetration
                || (old.penetration == candidate.penetration
                    && old.global_segment < candidate.global_segment)
        });
        if replace {
            self.selected = Some(candidate);
        }
        Ok(replace)
    }
}

/// A geometrically admitted candidate for a retained secondary's sliding search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlidingCandidate {
    pub global_segment: usize,
    pub local_segment: usize,
    /// Subtriangle in the selected face orientation, one through four.
    pub subtriangle: u8,
    /// Source DIST metric (squared closest-point distance), before any square root.
    pub distance_squared: f64,
}

impl SlidingCandidate {
    fn valid(self) -> bool {
        self.global_segment > 0
            && self.global_segment <= i32::MAX as usize
            && self.local_segment > 0
            && self.local_segment <= i32::MAX as usize
            && (1..=4).contains(&self.subtriangle)
            && self.distance_squared.is_finite()
            && self.distance_squared >= 0.
    }
}

/// Local I25DST3_21 owner reduction after retained-contact geometry admission.
///
/// The retained distance remains frozen throughout a cycle. Candidates must
/// already have positive stiffness and penetration and a selected subtriangle.
/// This type does not perform geometry, membership, or erosion filtering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlidingSelection {
    selected: SlidingCandidate,
    retained_distance_squared: f64,
    best_distance_squared: f64,
}

impl SlidingSelection {
    /// Starts a cycle with the retained owner and the source's EP20 search sentinel.
    ///
    /// # Errors
    /// Rejects invalid segment IDs, subtriangle, or negative/nonfinite distance.
    pub fn new(retained: SlidingCandidate) -> Result<Self, &'static str> {
        if !retained.valid() {
            return Err("invalid retained TYPE25 impact");
        }
        Ok(Self {
            selected: retained,
            retained_distance_squared: retained.distance_squared,
            best_distance_squared: 1e20,
        })
    }

    /// Returns the retained owner or its winning sliding replacement.
    pub fn selected(&self) -> SlidingCandidate {
        self.selected
    }

    /// Returns source TIME_S(2), including its sentinel before the first replacement.
    pub fn best_distance_squared(&self) -> f64 {
        self.best_distance_squared
    }

    /// Considers an admitted candidate using strict distance and exact ID ties.
    ///
    /// # Errors
    /// Rejects invalid candidate fields without changing the selection.
    pub fn consider(&mut self, candidate: SlidingCandidate) -> Result<bool, &'static str> {
        if !candidate.valid() {
            return Err("invalid admitted TYPE25 sliding impact");
        }
        let distance = candidate.distance_squared;
        let replace = distance < 1.02 * self.retained_distance_squared
            && (distance < self.best_distance_squared
                || (distance == self.best_distance_squared
                    && self.selected.global_segment < candidate.global_segment));
        if replace {
            self.selected = candidate;
            self.best_distance_squared = distance;
        }
        Ok(replace)
    }
}

/// Topology and eligibility of a face in the source sliding-candidate table.
#[derive(Debug, Clone, Copy)]
pub struct SlidingFace {
    pub global_segment: usize,
    pub nodes: [usize; 4],
    pub vertices: [usize; 4],
    pub stiffness: f64,
    /// Zero-based symmetric-side index, after decoding source MSEGTYP.
    pub opposite: Option<usize>,
    /// Source removal/membership exclusions for this secondary.
    pub excluded: bool,
}

/// Enumerates permitted sliding replacements through marked contact vertices.
///
/// Marked slots are visited in order, followed by source-local face order at
/// each vertex. Each result occurs once. The current owner, its symmetric side,
/// inactive faces, incident faces and explicit membership exclusions are omitted.
/// Mesh-node coincidence alone does not establish contact-vertex adjacency.
///
/// # Errors
/// Rejects invalid IDs, owner/vertex/opposite indices, or nonfinite stiffness.
pub fn sliding_candidates(
    faces: &[SlidingFace],
    vertex_count: usize,
    marked: [Option<usize>; 4],
    owner: usize,
    secondary_node: usize,
) -> Result<Vec<usize>, &'static str> {
    if owner >= faces.len()
        || secondary_node == 0
        || marked.iter().flatten().any(|&v| v >= vertex_count)
        || faces.iter().any(|f| {
            f.global_segment == 0
                || f.global_segment > i32::MAX as usize
                || f.nodes.contains(&0)
                || f.vertices.iter().any(|&v| v >= vertex_count)
                || !f.stiffness.is_finite()
                || f.opposite.is_some_and(|i| i >= faces.len())
        })
    {
        return Err("invalid TYPE25 sliding candidate topology");
    }
    let mut adjacency = vec![Vec::new(); vertex_count];
    for (i, face) in faces.iter().enumerate() {
        for (corner, &v) in face.vertices.iter().enumerate() {
            if !face.vertices[..corner].contains(&v) {
                adjacency[v].push(i);
            }
        }
    }
    let mut seen = vec![false; faces.len()];
    let mut result = Vec::new();
    let owner_global = faces[owner].global_segment;
    for vertex in marked.into_iter().flatten() {
        for &i in &adjacency[vertex] {
            let face = faces[i];
            if seen[i]
                || face.stiffness <= 0.
                || face.excluded
                || face.global_segment == owner_global
                || face
                    .opposite
                    .is_some_and(|j| faces[j].global_segment == owner_global)
                || face.nodes.contains(&secondary_node)
            {
                continue;
            }
            seen[i] = true;
            result.push(i);
        }
    }
    Ok(result)
}
