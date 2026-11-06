//! Conforming edge-star bisection of a fixed canonical polygonal fluid domain.
//!
//! A selected edge is split in every incident tetrahedron and boundary face.
//! Midpoints stay in the original elements; no circle fitting or geometry motion
//! occurs. This is geometry grading, not an acoustic error estimator.

// Rust guideline compliant 2026-02-21

use crate::canonical_interior_mesh::{CanonicalChamberMesh, CanonicalInteriorMeshConfig};
use serde::Serialize;
use sha2::{Digest, Sha256};
use sonium_fem::mesh::{BoundaryType, ElementType, Mesh, Point};
use sonium_sim_speaker_modeling::ProductInteriorPatchKind;
use sonium_speaker_contract::interior_result::GradedInteriorMeshConfig;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

type Edge = [usize; 2];
type Triangle = [usize; 3];
type Tet = [usize; 4];

/// Actual work and size evidence for one completed graded mesh.
#[derive(Debug, Clone, Serialize)]
pub struct GradedRefinementDiagnostics {
    /// Requested geometry grading and work limit.
    pub policy: GradedInteriorMeshConfig,
    /// Node count before local refinement.
    pub initial_node_count: usize,
    /// Tetrahedron count before local refinement.
    pub initial_tetrahedron_count: usize,
    /// Number of original feature segments used in the distance field.
    pub feature_segment_count: usize,
    /// Actual global edge-star bisections.
    pub bisection_count: usize,
    /// Largest final edge length divided by its requested size (at most one).
    pub maximum_edge_size_ratio: f64,
    /// Relative volume change against the unrefined polygonal domain.
    pub relative_volume_change: f64,
    /// Largest relative patch area change against the original boundary.
    pub maximum_relative_patch_area_change: f64,
}

#[derive(Debug, Clone)]
struct Boundary {
    nodes: Triangle,
    kind: ProductInteriorPatchKind,
    marker: i32,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    ratio: f64,
    edge: Edge,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.ratio.total_cmp(&other.ratio) == Ordering::Equal && self.edge == other.edge
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ratio
            .total_cmp(&other.ratio)
            .then_with(|| other.edge.cmp(&self.edge))
    }
}

fn key<const N: usize>(mut ids: [usize; N]) -> [usize; N] {
    ids.sort_unstable();
    ids
}
fn edges(t: Tet) -> [Edge; 6] {
    [
        [t[0], t[1]],
        [t[0], t[2]],
        [t[0], t[3]],
        [t[1], t[2]],
        [t[1], t[3]],
        [t[2], t[3]],
    ]
    .map(key)
}
fn face_edges(t: Triangle) -> [Edge; 3] {
    [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]].map(key)
}
fn coordinates(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn difference(a: Point, b: Point) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normal(points: &[Point], t: Triangle) -> [f64; 3] {
    cross(
        difference(points[t[1]], points[t[0]]),
        difference(points[t[2]], points[t[0]]),
    )
}
fn volume(points: &[Point], t: Tet) -> f64 {
    dot(
        difference(points[t[1]], points[t[0]]),
        cross(
            difference(points[t[2]], points[t[0]]),
            difference(points[t[3]], points[t[0]]),
        ),
    ) / 6.0
}
fn segment_distance(p: Point, [a, b]: [Point; 2]) -> f64 {
    let d = difference(b, a);
    let s = (dot(difference(p, a), d) / dot(d, d)).clamp(0.0, 1.0);
    let q = Point::new_3d(a.x + s * d[0], a.y + s * d[1], a.z + s * d[2]);
    p.distance(&q)
}
fn sensitive(kind: ProductInteriorPatchKind) -> bool {
    !matches!(kind, ProductInteriorPatchKind::RigidWall(_))
}

#[derive(Debug)]
struct Refiner {
    nodes: Vec<Point>,
    tets: Vec<Tet>,
    stars: BTreeMap<Edge, BTreeSet<usize>>,
    boundary: BTreeMap<Triangle, Boundary>,
    boundary_stars: BTreeMap<Edge, BTreeSet<Triangle>>,
    features: Vec<[Point; 2]>,
    queue: BinaryHeap<Candidate>,
    policy: GradedInteriorMeshConfig,
}
impl Refiner {
    fn new(
        chamber: &CanonicalChamberMesh,
        policy: GradedInteriorMeshConfig,
    ) -> Result<Self, String> {
        let mesh = &chamber.interior.mesh;
        let mut this = Self {
            nodes: mesh.nodes.clone(),
            tets: Vec::new(),
            stars: BTreeMap::new(),
            boundary: BTreeMap::new(),
            boundary_stars: BTreeMap::new(),
            features: Vec::new(),
            queue: BinaryHeap::new(),
            policy,
        };
        for patch in &chamber.interior.patches {
            for &i in &patch.boundary_faces {
                let face = &mesh.boundaries[i];
                let nodes: Triangle = face
                    .nodes
                    .as_slice()
                    .try_into()
                    .map_err(|_| "graded refinement needs triangular boundaries")?;
                if this.boundary.contains_key(&key(nodes)) {
                    return Err("graded refinement found duplicate boundary ownership".into());
                }
                this.add_boundary(Boundary {
                    nodes,
                    kind: patch.kind,
                    marker: patch.marker,
                });
            }
        }
        if this.boundary.len() != mesh.boundaries.len() {
            return Err("graded refinement needs complete named boundary coverage".into());
        }
        // Distances use the original straight segments throughout refinement.
        // Patch transitions select source rims. A >45-degree normal change on
        // a sensitive patch also selects solid corners and physical tube lips,
        // without treating each regular-circle facet join as a singular rim.
        for (&edge, faces) in &this.boundary_stars {
            if faces.len() != 2 {
                return Err("graded refinement needs a closed manifold boundary".into());
            }
            let mut pair = faces.iter().map(|id| &this.boundary[id]);
            let a = pair.next().ok_or("missing boundary face")?;
            let b = pair.next().ok_or("missing boundary face")?;
            let na = normal(&this.nodes, a.nodes);
            let nb = normal(&this.nodes, b.nodes);
            let sharp =
                dot(na, nb) < std::f64::consts::FRAC_1_SQRT_2 * (dot(na, na) * dot(nb, nb)).sqrt();
            if (sensitive(a.kind) || sensitive(b.kind)) && (a.kind != b.kind || sharp) {
                this.features.push(edge.map(|i| this.nodes[i]));
            }
        }
        for e in &mesh.elements {
            let t: Tet = e
                .nodes
                .as_slice()
                .try_into()
                .map_err(|_| "graded refinement needs P1 tetrahedra")?;
            if volume(&this.nodes, t) <= 0.0 {
                return Err("graded refinement needs positive tetrahedra".into());
            }
            let id = this.tets.len();
            this.tets.push(t);
            this.add_tet_edges(id);
        }
        Ok(this)
    }
    fn ratio(&self, edge: Edge) -> f64 {
        let [a, b] = edge.map(|i| self.nodes[i]);
        let size = [a, b, a.midpoint(&b)]
            .into_iter()
            .map(|p| {
                let distance = self
                    .features
                    .iter()
                    .map(|&s| segment_distance(p, s))
                    .fold(f64::INFINITY, f64::min);
                self.policy
                    .max_edge_m
                    .min(self.policy.min_interface_edge_m + self.policy.growth_rate * distance)
            })
            .fold(f64::INFINITY, f64::min);
        a.distance(&b) / size
    }
    fn add_tet_edges(&mut self, id: usize) {
        for edge in edges(self.tets[id]) {
            let fresh = !self.stars.contains_key(&edge);
            self.stars.entry(edge).or_default().insert(id);
            if fresh {
                self.queue.push(Candidate {
                    ratio: self.ratio(edge),
                    edge,
                });
            }
        }
    }
    fn remove_tet_edges(&mut self, id: usize) {
        for edge in edges(self.tets[id]) {
            if let Some(star) = self.stars.get_mut(&edge) {
                star.remove(&id);
                if star.is_empty() {
                    self.stars.remove(&edge);
                }
            }
        }
    }
    fn add_boundary(&mut self, b: Boundary) {
        let id = key(b.nodes);
        for edge in face_edges(b.nodes) {
            self.boundary_stars.entry(edge).or_default().insert(id);
        }
        self.boundary.insert(id, b);
    }
    fn split(&mut self, edge: Edge) -> Result<(), String> {
        let star: Vec<_> = self
            .stars
            .get(&edge)
            .ok_or("missing selected edge star")?
            .iter()
            .copied()
            .collect();
        let midpoint = self.nodes.len();
        self.nodes
            .push(self.nodes[edge[0]].midpoint(&self.nodes[edge[1]]));
        for &id in &star {
            self.remove_tet_edges(id);
        }
        for id in star {
            let parent = self.tets[id];
            let mut a = parent;
            let mut b = parent;
            for i in 0..4 {
                if parent[i] == edge[1] {
                    a[i] = midpoint;
                }
                if parent[i] == edge[0] {
                    b[i] = midpoint;
                }
            }
            let v = volume(&self.nodes, parent);
            if [a, b].into_iter().any(|t| {
                let child = volume(&self.nodes, t);
                !child.is_finite() || child <= 0.0 || (child / v - 0.5).abs() > 1e-8
            }) {
                return Err("graded bisection lost positive half-volume children".into());
            }
            self.tets[id] = a;
            let new_id = self.tets.len();
            self.tets.push(b);
            self.add_tet_edges(id);
            self.add_tet_edges(new_id);
        }
        let boundary_star = self.boundary_stars.get(&edge).cloned().unwrap_or_default();
        for id in boundary_star {
            let face = self
                .boundary
                .remove(&id)
                .ok_or("missing boundary edge star")?;
            for e in face_edges(face.nodes) {
                let star = self
                    .boundary_stars
                    .get_mut(&e)
                    .ok_or("missing boundary incidence")?;
                star.remove(&id);
                if star.is_empty() {
                    self.boundary_stars.remove(&e);
                }
            }
            let i = (0..3)
                .find(|&i| key([face.nodes[i], face.nodes[(i + 1) % 3]]) == edge)
                .ok_or("boundary edge mismatch")?;
            let [a, b, c] = [
                face.nodes[i],
                face.nodes[(i + 1) % 3],
                face.nodes[(i + 2) % 3],
            ];
            for nodes in [[a, midpoint, c], [midpoint, b, c]] {
                self.add_boundary(Boundary {
                    nodes,
                    ..face.clone()
                });
            }
        }
        Ok(())
    }
}

/// Refine one chamber atomically, retaining its original polygonal boundary.
///
/// # Errors
/// Rejects invalid grading, exhausted size/work limits, lost boundary ownership,
/// nonpositive cells, nonconformity, or changes in volume or named patch areas.
pub(crate) fn refine(
    mut chamber: CanonicalChamberMesh,
    policy: GradedInteriorMeshConfig,
    limits: CanonicalInteriorMeshConfig,
) -> Result<CanonicalChamberMesh, String> {
    if !policy.is_valid() {
        return Err("invalid graded interior refinement policy".into());
    }
    let mut r = Refiner::new(&chamber, policy)?;
    let initial_node_count = r.nodes.len();
    let initial_tetrahedron_count = r.tets.len();
    let mut bisection_count = 0;
    while let Some(candidate) = r.queue.pop() {
        if !r.stars.contains_key(&candidate.edge) {
            continue;
        }
        if candidate.ratio <= 1.0 + 1e-12 {
            break;
        }
        let added_tets = r.stars[&candidate.edge].len();
        if bisection_count == policy.max_bisections
            || r.nodes.len() >= limits.max_nodes_per_chamber
            || r.tets.len().saturating_add(added_tets) > limits.max_tetrahedra_per_chamber
        {
            return Err(format!(
                "graded interior resolution not reached for {}: {} nodes, {} tetrahedra, {} bisections, remaining edge/target {}",
                chamber.chamber_id,
                r.nodes.len(),
                r.tets.len(),
                bisection_count,
                candidate.ratio
            ));
        }
        r.split(candidate.edge)?;
        bisection_count += 1;
    }
    let maximum_edge_size_ratio = r.stars.keys().map(|&e| r.ratio(e)).fold(0.0, f64::max);
    if maximum_edge_size_ratio > 1.0 + 1e-12 {
        return Err("graded refinement left unresolved edges".into());
    }
    let mut mesh = Mesh::new(3);
    mesh.nodes = r.nodes;
    let mut owners = BTreeMap::<Triangle, usize>::new();
    let mut fluid_volume_m3 = 0.0;
    let mut minimum_volume = f64::INFINITY;
    let mut maximum_edge = 0.0_f64;
    for t in r.tets {
        let v = volume(&mesh.nodes, t);
        if !v.is_finite() || v <= 0.0 {
            return Err("graded refinement has invalid final cell".into());
        }
        fluid_volume_m3 += v;
        minimum_volume = minimum_volume.min(v);
        for [a, b] in edges(t) {
            maximum_edge = maximum_edge.max(mesh.nodes[a].distance(&mesh.nodes[b]));
        }
        for face in [
            [t[0], t[1], t[2]],
            [t[0], t[1], t[3]],
            [t[0], t[2], t[3]],
            [t[1], t[2], t[3]],
        ] {
            *owners.entry(key(face)).or_default() += 1;
        }
        mesh.add_element(ElementType::Tetrahedron, t.to_vec());
    }
    if owners.values().any(|&count| count > 2)
        || owners.iter().filter(|(_, count)| **count == 1).count() != r.boundary.len()
        || r.boundary.keys().any(|id| owners.get(id) != Some(&1))
    {
        return Err("graded refinement lost conforming face ownership".into());
    }
    if r.boundary_stars.values().any(|s| s.len() != 2) {
        return Err("graded refinement opened the boundary".into());
    }
    mesh.detect_boundaries();
    for p in &mut chamber.interior.patches {
        p.boundary_faces.clear();
        p.area_m2 = 0.0;
    }
    for (i, b) in mesh.boundaries.iter_mut().enumerate() {
        let ids: Triangle = b
            .nodes
            .as_slice()
            .try_into()
            .map_err(|_| "nontriangle final boundary")?;
        let original = r
            .boundary
            .get(&key(ids))
            .ok_or("unclassified final boundary")?;
        b.nodes = original.nodes.to_vec();
        b.marker = original.marker;
        b.boundary_type = BoundaryType::Neumann;
        let patch = chamber
            .interior
            .patches
            .iter_mut()
            .find(|p| p.kind == original.kind)
            .ok_or("lost final patch")?;
        let n = normal(&mesh.nodes, original.nodes);
        patch.area_m2 += 0.5 * dot(n, n).sqrt();
        patch.boundary_faces.push(i);
    }
    let relative_volume_change =
        (fluid_volume_m3 / chamber.interior.diagnostics.fluid_volume_m3 - 1.0).abs();
    let mut maximum_relative_patch_area_change = 0.0_f64;
    for p in &chamber.interior.patches {
        let name = format!("{:?}", p.kind);
        let old = chamber
            .interior
            .diagnostics
            .patch_area_m2
            .get(&name)
            .ok_or("missing original patch area")?;
        maximum_relative_patch_area_change =
            maximum_relative_patch_area_change.max((p.area_m2 / old - 1.0).abs());
    }
    if relative_volume_change > 1e-9 || maximum_relative_patch_area_change > 1e-9 {
        return Err("graded refinement changed the polygonal domain or source areas".into());
    }
    let fingerprint = format!(
        "canonical-interior-v1:{:x}",
        Sha256::digest(
            serde_json::to_vec(&(
                &chamber.interior.geometry_fingerprint,
                policy,
                mesh.nodes
                    .iter()
                    .copied()
                    .map(coordinates)
                    .collect::<Vec<_>>(),
                mesh.elements.iter().map(|e| &e.nodes).collect::<Vec<_>>(),
            ))
            .map_err(|e| e.to_string())?
        )
    );
    for source in &chamber.sources {
        let area = chamber
            .interior
            .patches
            .iter()
            .find(|p| p.kind == source.patch)
            .ok_or("missing refined source")?
            .area_m2;
        chamber
            .diagnostics
            .source_area_m2
            .get_mut(&source.id)
            .ok_or("missing source area evidence")?[0] = area;
    }
    chamber.interior.geometry_fingerprint = fingerprint;
    chamber.interior.diagnostics.node_count = mesh.nodes.len();
    chamber.interior.diagnostics.tetrahedron_count = mesh.elements.len();
    chamber.interior.diagnostics.boundary_face_count = mesh.boundaries.len();
    chamber.interior.diagnostics.fluid_volume_m3 = fluid_volume_m3;
    chamber.interior.diagnostics.patch_area_m2 = chamber
        .interior
        .patches
        .iter()
        .map(|p| (format!("{:?}", p.kind), p.area_m2))
        .collect();
    chamber.interior.mesh = mesh;
    chamber.diagnostics.maximum_element_edge_m = maximum_edge;
    chamber.diagnostics.minimum_tetrahedron_volume_m3 = minimum_volume;
    chamber.diagnostics.relative_volume_closure_error =
        (fluid_volume_m3 / chamber.diagnostics.expected_polygonal_fluid_volume_m3 - 1.0).abs();
    chamber.diagnostics.graded_refinement = Some(GradedRefinementDiagnostics {
        policy,
        initial_node_count,
        initial_tetrahedron_count,
        feature_segment_count: r.features.len(),
        bisection_count,
        maximum_edge_size_ratio,
        relative_volume_change,
        maximum_relative_patch_area_change,
    });
    Ok(chamber)
}
