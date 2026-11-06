//! Conforming layered meshes for canonical chambers, exclusions and separate bores.
//!
//! A common constrained planar partition is extruded through every physical
//! depth discontinuity. Prisms use a consistent global edge diagonal, so
//! retained neighboring cells share complete tetrahedral faces. Main cavity,
//! solid exclusions, tube annuli and bore air are selected independently in
//! each layer. Physical mouths remain at z=0, not on the inner baffle plane.
//! Circular boundaries are explicit regular polygons with reported area error.
//! The bounded family requires nonoverlapping planar feature projections and
//! front/back driver faces. Unsupported layouts fail instead of changing shape.

// Rust guideline compliant 2026-02-21

use crate::interior_load::InteriorFlowSource;
use serde::Serialize;
use sha2::{Digest, Sha256};
use sonium_fem::mesh::{BoundaryType, ElementType, Mesh, Point};
use sonium_mesher::mesh::triangulate::triangulate_convex_polygon_with_holes;
use sonium_sim_speaker_modeling::{
    InteriorWall, ProductInteriorMesh, ProductInteriorMeshDiagnostics, ProductInteriorPatch,
    ProductInteriorPatchKind,
};
use sonium_speaker_contract::{
    chamber_geometry::{ChamberGeometryReport, InteriorBox, audit_chamber_geometry},
    document::ProjectDocument,
};
use std::collections::{BTreeMap, BTreeSet};

#[doc(inline)]
pub use sonium_speaker_contract::interior_result::CanonicalInteriorMeshConfig;

/// Geometry and topology evidence, without a pressure-field qualification claim.
#[derive(Debug, Clone, Serialize)]
pub struct CanonicalInteriorMeshDiagnostics {
    /// Original analytic circular-geometry accounting.
    pub analytic: ChamberGeometryReport,
    /// Independently predictable volume of the polygonal fluid geometry, m³.
    pub expected_polygonal_fluid_volume_m3: f64,
    /// Relative tetrahedral volume error against that fixed polygonal domain.
    pub relative_volume_closure_error: f64,
    /// Relative regular-polygon area deficit against a circle.
    pub circle_relative_area_deficit: f64,
    /// Maximum actual tetrahedron edge length in meters.
    pub maximum_element_edge_m: f64,
    /// Minimum actual tetrahedral volume in cubic meters.
    pub minimum_tetrahedron_volume_m3: f64,
    /// Exact physical and additional axial mesh planes in canonical meters.
    pub axial_planes_m: Vec<f64>,
    /// Actual area and nominal circular area for every source, in square meters.
    pub source_area_m2: BTreeMap<String, [f64; 2]>,
    /// Optional local-refinement evidence; axial planes above describe the base extrusion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graded_refinement: Option<crate::interior_refinement::GradedRefinementDiagnostics>,
}

/// One identified chamber using the existing product FEM mesh/patch contract.
#[derive(Debug, Clone)]
pub struct CanonicalChamberMesh {
    /// Stable canonical chamber identity.
    pub chamber_id: String,
    /// Existing tetrahedral mesh and typed boundary registry.
    pub interior: ProductInteriorMesh,
    /// Driver then port identities, preserving canonical product order.
    pub sources: Vec<InteriorFlowSource>,
    /// Stable local exclusion identities corresponding to SolidExclusion indices.
    pub solid_exclusion_ids: Vec<String>,
    /// Actual geometry and conformity checks.
    pub diagnostics: CanonicalInteriorMeshDiagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Region {
    Main,
    Driver(usize),
    Solid(usize),
    Bore(usize),
    Annulus(usize),
}

#[derive(Default)]
struct Planar {
    points: Vec<(f64, f64)>,
    lookup: BTreeMap<(u64, u64), usize>,
    triangles: Vec<([usize; 3], Region)>,
    edges: BTreeMap<[usize; 2], ProductInteriorPatchKind>,
}

impl Planar {
    fn refine(&mut self) {
        let mut mids = BTreeMap::<[usize; 2], usize>::new();
        let mut midpoint = |this: &mut Self, a: usize, b: usize| {
            let mut edge = [a, b];
            edge.sort_unstable();
            *mids.entry(edge).or_insert_with(|| {
                let p = this.points[a];
                let q = this.points[b];
                this.insert((p.0 + (q.0 - p.0) / 2.0, p.1 + (q.1 - p.1) / 2.0))
            })
        };
        for ([a, b, c], region) in std::mem::take(&mut self.triangles) {
            let ab = midpoint(self, a, b);
            let bc = midpoint(self, b, c);
            let ca = midpoint(self, c, a);
            self.triangles.extend([
                ([a, ab, ca], region),
                ([ab, b, bc], region),
                ([ca, bc, c], region),
                ([ab, bc, ca], region),
            ]);
        }
        for ([a, b], kind) in std::mem::take(&mut self.edges) {
            let m = midpoint(self, a, b);
            for mut edge in [[a, m], [m, b]] {
                edge.sort_unstable();
                self.edges.insert(edge, kind);
            }
        }
    }
    fn insert(&mut self, p: (f64, f64)) -> usize {
        let key = (
            if p.0 == 0.0 { 0 } else { p.0.to_bits() },
            if p.1 == 0.0 { 0 } else { p.1.to_bits() },
        );
        if let Some(&i) = self.lookup.get(&key) {
            return i;
        }
        let i = self.points.len();
        self.points.push(p);
        self.lookup.insert(key, i);
        i
    }
    fn triangulate(
        &mut self,
        outer: &[(f64, f64)],
        holes: &[&[(f64, f64)]],
        region: Region,
    ) -> Result<(), String> {
        let (vertices,triangles)=triangulate_convex_polygon_with_holes(outer,holes)
            .map_err(|e|format!("canonical planar partition failed ({e}); overlapping projected features require a different lowering"))?;
        let ids: Vec<_> = vertices.into_iter().map(|p| self.insert(p)).collect();
        self.triangles.extend(
            triangles
                .into_iter()
                .map(|t| ([ids[t[0]], ids[t[1]], ids[t[2]]], region)),
        );
        Ok(())
    }
    fn mark_loop(
        &mut self,
        points: &[(f64, f64)],
        kind: ProductInteriorPatchKind,
    ) -> Result<(), String> {
        let ids: Vec<_> = points.iter().copied().map(|p| self.insert(p)).collect();
        for i in 0..ids.len() {
            let mut edge = [ids[i], ids[(i + 1) % ids.len()]];
            edge.sort_unstable();
            if self.edges.insert(edge, kind).is_some() {
                return Err("canonical planar feature boundaries coincide".into());
            }
        }
        Ok(())
    }
    fn disk(&mut self, ring: &[(f64, f64)], center: (f64, f64), region: Region) {
        let center = self.insert(center);
        let ids: Vec<_> = ring.iter().copied().map(|p| self.insert(p)).collect();
        for i in 0..ids.len() {
            self.triangles
                .push(([center, ids[i], ids[(i + 1) % ids.len()]], region));
        }
    }
}

fn rectangle(b: InteriorBox, step: f64) -> Result<Vec<(f64, f64)>, String> {
    let corners = [
        (b.min_m[0], b.min_m[1]),
        (b.max_m[0], b.min_m[1]),
        (b.max_m[0], b.max_m[1]),
        (b.min_m[0], b.max_m[1]),
    ];
    let mut points = Vec::new();
    for i in 0..4 {
        let a = corners[i];
        let z = corners[(i + 1) % 4];
        let count = ((z.0 - a.0).hypot(z.1 - a.1) / step).ceil().max(1.0) as usize;
        if count > 256 {
            return Err("canonical rectangular edge exceeds 256 subdivisions".into());
        }
        for j in 0..count {
            let t = j as f64 / count as f64;
            points.push((a.0 + (z.0 - a.0) * t, a.1 + (z.1 - a.1) * t));
        }
    }
    Ok(points)
}
fn circle(center: [f64; 3], r: f64, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / n as f64;
            (center[0] + r * angle.cos(), center[1] + r * angle.sin())
        })
        .collect()
}
fn mouth(index: usize) -> ProductInteriorPatchKind {
    if index == 0 {
        ProductInteriorPatchKind::PortMouth
    } else {
        ProductInteriorPatchKind::PortMouthIndexed { port_index: index }
    }
}
fn tube(index: usize) -> ProductInteriorPatchKind {
    if index == 0 {
        ProductInteriorPatchKind::PortWall
    } else {
        ProductInteriorPatchKind::PortWallIndexed { port_index: index }
    }
}
fn normal(kind: ProductInteriorPatchKind, document: &ProjectDocument) -> Option<[f64; 3]> {
    use ProductInteriorPatchKind as K;
    match kind {
        K::DriverRear { driver_index } => Some(document.product.drivers[driver_index].normal),
        K::PortMouth | K::PortMouthIndexed { .. } => Some([0.0, 0.0, 1.0]),
        K::RigidWall(w) => Some(match w {
            InteriorWall::Left => [-1.0, 0.0, 0.0],
            InteriorWall::Right => [1.0, 0.0, 0.0],
            InteriorWall::Bottom => [0.0, -1.0, 0.0],
            InteriorWall::Top => [0.0, 1.0, 0.0],
            InteriorWall::Back => [0.0, 0.0, -1.0],
            InteriorWall::Front => [0.0, 0.0, 1.0],
        }),
        _ => None,
    }
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn delta(a: &Point, b: &Point) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

/// Lower every explicitly described canonical chamber into a conforming FEM mesh.
///
/// Uses the existing Sonium polygon triangulator and product mesh registry.
/// All chambers require geometry; front/back drivers and nonoverlapping planar
/// feature projections define the current bounded extrusion family. No source
/// position, solid or bore is replaced by an equivalent volume or cylinder.
/// Circular interfaces retain the requested polygon and actual source area.
///
/// # Errors
/// Rejects invalid documents/configuration, missing geometry, unsupported source
/// faces/projected overlaps, allocation overruns, nonconforming/disconnected
/// fluid, missing patches, incorrect source areas/planes, and volume mismatch.
pub fn build_canonical_interior_meshes(
    document: &ProjectDocument,
    config: CanonicalInteriorMeshConfig,
) -> Result<Vec<CanonicalChamberMesh>, String> {
    document.validate().map_err(|e| e.to_string())?;
    if config.uniform_refinement_levels > 2
        || ![1, 2].contains(&config.pressure_degree)
        || config.local_refinement.is_some_and(|p| !p.is_valid())
        || !(24..=192).contains(&config.circle_segments)
        || [config.max_axial_step_m, config.rectangle_edge_step_m]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        || !(4..=100_000).contains(&config.max_nodes_per_chamber)
        || !(1..=1_000_000).contains(&config.max_tetrahedra_per_chamber)
    {
        return Err(
            "invalid canonical interior feature resolution or bounded resource policy".into(),
        );
    }
    let reports = audit_chamber_geometry(&document.product).map_err(|e| e.to_string())?;
    if reports.len() != document.product.chambers.len() || reports.is_empty() {
        return Err("every chamber requires explicit geometry before resolved lowering".into());
    }
    document
        .product
        .chambers
        .iter()
        .zip(reports)
        .map(|(chamber, analytic)| {
            let mesh = build_chamber(document, chamber, analytic, config)?;
            let mesh = if let Some(policy) = config.local_refinement {
                crate::interior_refinement::refine(mesh, policy, config)
            } else {
                Ok(mesh)
            }?;
            if config.pressure_degree == 2 {
                promote_pressure(mesh, config)
            } else {
                Ok(mesh)
            }
        })
        .collect()
}

fn promote_pressure(
    mut chamber: CanonicalChamberMesh,
    config: CanonicalInteriorMeshConfig,
) -> Result<CanonicalChamberMesh, String> {
    let mut edges = BTreeSet::new();
    for e in &chamber.interior.mesh.elements {
        for &(a, b) in ElementType::Tetrahedron.local_edges() {
            let mut edge = [e.nodes[a], e.nodes[b]];
            edge.sort_unstable();
            edges.insert(edge);
        }
    }
    if chamber
        .interior
        .mesh
        .nodes
        .len()
        .saturating_add(edges.len())
        > config.max_nodes_per_chamber
    {
        return Err(format!(
            "quadratic interior pressure node budget exceeded for {}",
            chamber.chamber_id
        ));
    }
    chamber.interior.mesh = sonium_mesher::mesh::promote_to_p2(&chamber.interior.mesh);
    chamber.interior.diagnostics.node_count = chamber.interior.mesh.nodes.len();
    Ok(chamber)
}

fn build_chamber(
    document: &ProjectDocument,
    chamber: &sonium_speaker_contract::document::Chamber,
    analytic: ChamberGeometryReport,
    config: CanonicalInteriorMeshConfig,
) -> Result<CanonicalChamberMesh, String> {
    let g = chamber
        .geometry
        .as_ref()
        .ok_or("missing chamber geometry")?;
    let drivers: Vec<_> = document
        .product
        .drivers
        .iter()
        .enumerate()
        .filter(|(_, d)| d.rear_chamber_id == chamber.id)
        .collect();
    let ports: Vec<_> = document
        .product
        .ports
        .iter()
        .enumerate()
        .filter(|(_, p)| p.chamber_id == chamber.id)
        .collect();
    let outer = rectangle(g.bounds, config.rectangle_edge_step_m)?;
    let mut feature_loops = Vec::<(Vec<(f64, f64)>, Region)>::new();
    for &(index, d) in &drivers {
        if d.normal[2].abs() < 1.0 - 1e-8 {
            return Err(format!(
                "driver {} requires a non-extruded side-wall lowering",
                d.id
            ));
        }
        let center = d
            .rear_interface_position_m
            .ok_or("missing rear interface")?;
        feature_loops.push((
            circle(
                center,
                (d.lumped.sd_m2 / std::f64::consts::PI).sqrt(),
                config.circle_segments,
            ),
            Region::Driver(index),
        ));
    }
    for (index, s) in g.solid_exclusions.iter().enumerate() {
        feature_loops.push((
            rectangle(s.bounds, config.rectangle_edge_step_m)?,
            Region::Solid(index),
        ));
    }
    for &(index, p) in &ports {
        feature_loops.push((
            circle(
                p.position_m.ok_or("missing mouth")?,
                p.radius_m + p.wall_thickness_m.ok_or("missing tube wall")?,
                config.circle_segments,
            ),
            Region::Annulus(index),
        ));
    }
    if outer.len()
        + feature_loops.iter().map(|(r, _)| r.len()).sum::<usize>()
        + ports.len() * config.circle_segments
        > 4096
    {
        return Err("canonical planar partition exceeds 4096 input vertices".into());
    }
    let mut planar = Planar::default();
    planar.triangulate(
        &outer,
        &feature_loops
            .iter()
            .map(|(r, _)| r.as_slice())
            .collect::<Vec<_>>(),
        Region::Main,
    )?;
    for i in 0..outer.len() {
        let a = outer[i];
        let b = outer[(i + 1) % outer.len()];
        let wall = if a.1 == g.bounds.min_m[1] && b.1 == a.1 {
            InteriorWall::Bottom
        } else if a.0 == g.bounds.max_m[0] && b.0 == a.0 {
            InteriorWall::Right
        } else if a.1 == g.bounds.max_m[1] && b.1 == a.1 {
            InteriorWall::Top
        } else {
            InteriorWall::Left
        };
        let mut edge = [planar.insert(a), planar.insert(b)];
        edge.sort_unstable();
        planar
            .edges
            .insert(edge, ProductInteriorPatchKind::RigidWall(wall));
    }
    for (ring, region) in &feature_loops {
        match *region {
            Region::Driver(index) => planar.disk(
                ring,
                {
                    let p = document.product.drivers[index]
                        .rear_interface_position_m
                        .ok_or("missing rear plane")?;
                    (p[0], p[1])
                },
                *region,
            ),
            Region::Solid(index) => {
                planar.triangulate(ring, &[], *region)?;
                planar.mark_loop(
                    ring,
                    ProductInteriorPatchKind::SolidExclusion { solid_index: index },
                )?;
            }
            Region::Annulus(index) => {
                let p = &document.product.ports[index];
                let center = p.position_m.ok_or("missing port")?;
                let inner = circle(center, p.radius_m, config.circle_segments);
                planar.triangulate(ring, &[inner.as_slice()], *region)?;
                planar.disk(&inner, (center[0], center[1]), Region::Bore(index));
                planar.mark_loop(ring, tube(index))?;
                planar.mark_loop(&inner, tube(index))?;
            }
            _ => return Err("unexpected planar feature region".into()),
        }
    }
    for _ in 0..config.uniform_refinement_levels {
        if planar.triangles.len().saturating_mul(4) > config.max_tetrahedra_per_chamber {
            return Err("canonical planar refinement exceeds its resource policy".into());
        }
        planar.refine();
    }
    let mut breaks = vec![g.bounds.min_m[2], g.bounds.max_m[2]];
    for s in &g.solid_exclusions {
        breaks.extend([s.bounds.min_m[2], s.bounds.max_m[2]]);
    }
    for &(_, p) in &ports {
        let z = p.position_m.ok_or("missing mouth")?[2];
        breaks.extend([z - p.length_m, z]);
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    let mut planes = Vec::new();
    for z in breaks.windows(2) {
        let count = ((z[1] - z[0]) / config.max_axial_step_m).ceil().max(1.0) as usize;
        if count > 256 || planes.len().saturating_add(count) > 256 {
            return Err("canonical cavity exceeds 256 axial layers".into());
        }
        if z[1] - z[0] <= 128.0 * f64::EPSILON * (g.bounds.max_m[2] - g.bounds.min_m[2]).max(1.0) {
            return Err("canonical physical depth planes are numerically indistinguishable".into());
        }
        for j in 0..count {
            planes.push(z[0] + (z[1] - z[0]) * j as f64 / count as f64);
        }
    }
    planes.push(*breaks.last().ok_or("empty axial domain")?);
    for _ in 0..config.uniform_refinement_levels {
        if planes.len().saturating_mul(2) > 256 {
            return Err("refined canonical cavity exceeds axial plane policy".into());
        }
        let mut refined = Vec::new();
        for z in planes.windows(2) {
            refined.extend([z[0], z[0] + (z[1] - z[0]) / 2.0]);
        }
        refined.push(*planes.last().ok_or("empty refined cavity")?);
        planes = refined;
    }
    let n = planar.points.len();
    if n.saturating_mul(planes.len()) > config.max_nodes_per_chamber {
        return Err(format!(
            "chamber {} exceeds provisional node bound",
            chamber.id
        ));
    }
    let mut raw = Mesh::new(3);
    for &z in &planes {
        for &(x, y) in &planar.points {
            raw.add_node(Point::new_3d(x, y, z));
        }
    }
    for (layer, z) in planes.windows(2).enumerate() {
        let mid = (z[0] + z[1]) / 2.0;
        let in_main = mid > g.bounds.min_m[2] && mid < g.bounds.max_m[2];
        for &(mut tri, region) in &planar.triangles {
            let keep = match region {
                Region::Main | Region::Driver(_) => in_main,
                Region::Solid(i) => {
                    in_main
                        && !(mid > g.solid_exclusions[i].bounds.min_m[2]
                            && mid < g.solid_exclusions[i].bounds.max_m[2])
                }
                Region::Annulus(i) => {
                    let p = &document.product.ports[i];
                    let end = p.position_m.ok_or("missing mouth")?[2];
                    in_main && !(mid > end - p.length_m && mid < end)
                }
                Region::Bore(i) => {
                    let p = &document.product.ports[i];
                    let end = p.position_m.ok_or("missing mouth")?[2];
                    in_main || (mid > end - p.length_m && mid < end)
                }
            };
            if !keep {
                continue;
            }
            if raw.elements.len().saturating_add(3) > config.max_tetrahedra_per_chamber {
                return Err("canonical tetrahedron resource bound exceeded".into());
            }
            tri.sort_unstable();
            let [a, b, c] = tri.map(|i| layer * n + i);
            let [d, e, f] = tri.map(|i| (layer + 1) * n + i);
            for mut tet in [[a, b, c, f], [a, b, e, f], [a, d, e, f]] {
                let volume = dot(
                    delta(&raw.nodes[tet[1]], &raw.nodes[tet[0]]),
                    cross(
                        delta(&raw.nodes[tet[2]], &raw.nodes[tet[0]]),
                        delta(&raw.nodes[tet[3]], &raw.nodes[tet[0]]),
                    ),
                ) / 6.0;
                if !volume.is_finite() || volume == 0.0 {
                    return Err("canonical extrusion produced a degenerate tetrahedron".into());
                }
                if volume < 0.0 {
                    tet.swap(1, 2);
                }
                raw.add_element(ElementType::Tetrahedron, tet.to_vec());
            }
        }
    }
    if raw.elements.is_empty() {
        return Err("canonical chamber has no fluid cells".into());
    }
    let mut used = vec![false; raw.nodes.len()];
    for e in &raw.elements {
        for &i in &e.nodes {
            used[i] = true;
        }
    }
    let mut mesh = Mesh::new(3);
    let mut map = vec![usize::MAX; raw.nodes.len()];
    let mut original = Vec::new();
    for (i, &active) in used.iter().enumerate() {
        if active {
            map[i] = mesh.add_node(raw.nodes[i]);
            original.push(i);
        }
    }
    for e in &raw.elements {
        mesh.add_element(
            ElementType::Tetrahedron,
            e.nodes.iter().map(|&i| map[i]).collect(),
        );
    }
    mesh.detect_boundaries();
    let mut owners = BTreeMap::<[usize; 3], (usize, usize)>::new();
    let mut neighbors = vec![Vec::new(); mesh.elements.len()];
    let mut volume = 0.0;
    let mut minimum_volume = f64::INFINITY;
    let mut max_edge = 0.0_f64;
    for (ei, e) in mesh.elements.iter().enumerate() {
        let [a, b, c, d] = [e.nodes[0], e.nodes[1], e.nodes[2], e.nodes[3]];
        let v = dot(
            delta(&mesh.nodes[b], &mesh.nodes[a]),
            cross(
                delta(&mesh.nodes[c], &mesh.nodes[a]),
                delta(&mesh.nodes[d], &mesh.nodes[a]),
            ),
        ) / 6.0;
        if !v.is_finite() || v <= 0.0 {
            return Err("canonical retained tetrahedron has invalid orientation".into());
        }
        volume += v;
        minimum_volume = minimum_volume.min(v);
        for i in 0..4 {
            for j in 0..i {
                let x = delta(&mesh.nodes[e.nodes[i]], &mesh.nodes[e.nodes[j]]);
                max_edge = max_edge.max(dot(x, x).sqrt());
            }
        }
        for mut face in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
            face.sort_unstable();
            if let Some((owner, count)) = owners.get_mut(&face) {
                *count += 1;
                neighbors[ei].push(*owner);
                neighbors[*owner].push(ei);
                if *count > 2 {
                    return Err("canonical fluid has nonmanifold tetrahedral faces".into());
                }
            } else {
                owners.insert(face, (ei, 1));
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        if seen.insert(i) {
            pending.extend(neighbors[i].iter().copied().filter(|j| !seen.contains(j)));
        }
    }
    if seen.len() != mesh.elements.len() {
        return Err("canonical chamber fluid is disconnected".into());
    }
    let tri_regions: BTreeMap<_, _> = planar
        .triangles
        .iter()
        .map(|&(mut t, r)| {
            t.sort_unstable();
            (t, r)
        })
        .collect();
    let mut patch_faces = BTreeMap::<ProductInteriorPatchKind, Vec<usize>>::new();
    let mut boundary_edges = BTreeMap::<[usize; 2], usize>::new();
    for bi in 0..mesh.boundaries.len() {
        let face = &mesh.boundaries[bi];
        let ids = [face.nodes[0], face.nodes[1], face.nodes[2]];
        let original_ids = ids.map(|i| original[i]);
        let layers = original_ids.map(|i| i / n);
        let mut projection = original_ids.map(|i| i % n);
        projection.sort_unstable();
        let kind = if layers[0] == layers[1] && layers[1] == layers[2] {
            let region = *tri_regions
                .get(&projection)
                .ok_or("unbound horizontal interface")?;
            let z = planes[layers[0]];
            match region {
                Region::Driver(i)
                    if (z - document.product.drivers[i]
                        .rear_interface_position_m
                        .ok_or("missing rear plane")?[2])
                        .abs()
                        < 1e-12 =>
                {
                    ProductInteriorPatchKind::DriverRear { driver_index: i }
                }
                Region::Bore(i)
                    if z == document.product.ports[i]
                        .position_m
                        .ok_or("missing mouth")?[2] =>
                {
                    mouth(i)
                }
                Region::Annulus(i)
                    if z == document.product.ports[i]
                        .position_m
                        .ok_or("missing mouth")?[2]
                        - document.product.ports[i].length_m =>
                {
                    tube(i)
                }
                Region::Solid(i) => ProductInteriorPatchKind::SolidExclusion { solid_index: i },
                _ if z == g.bounds.min_m[2] => {
                    ProductInteriorPatchKind::RigidWall(InteriorWall::Back)
                }
                _ if z == g.bounds.max_m[2] => {
                    ProductInteriorPatchKind::RigidWall(InteriorWall::Front)
                }
                _ => return Err("unclassified horizontal cavity boundary".into()),
            }
        } else {
            let ids: BTreeSet<_> = projection.into_iter().collect();
            if ids.len() != 2 {
                return Err("canonical vertical boundary is not an extruded edge".into());
            }
            let edge: Vec<_> = ids.into_iter().collect();
            *planar
                .edges
                .get(&[edge[0], edge[1]])
                .ok_or("unbound extruded cavity boundary")?
        };
        let mut key = ids;
        key.sort_unstable();
        let &(owner, count) = owners.get(&key).ok_or("boundary has no owner")?;
        if count != 1 {
            return Err("internal tetrahedral face was exposed as boundary".into());
        }
        let face_center = std::array::from_fn::<_, 3, _>(|axis| {
            ids.iter()
                .map(|&i| match axis {
                    0 => mesh.nodes[i].x,
                    1 => mesh.nodes[i].y,
                    _ => mesh.nodes[i].z,
                })
                .sum::<f64>()
                / 3.0
        });
        let cell_center = std::array::from_fn::<_, 3, _>(|axis| {
            mesh.elements[owner]
                .nodes
                .iter()
                .map(|&i| match axis {
                    0 => mesh.nodes[i].x,
                    1 => mesh.nodes[i].y,
                    _ => mesh.nodes[i].z,
                })
                .sum::<f64>()
                / 4.0
        });
        let winding = cross(
            delta(&mesh.nodes[ids[1]], &mesh.nodes[ids[0]]),
            delta(&mesh.nodes[ids[2]], &mesh.nodes[ids[0]]),
        );
        if dot(
            winding,
            std::array::from_fn(|i| face_center[i] - cell_center[i]),
        ) < 0.0
        {
            mesh.boundaries[bi].nodes.swap(1, 2);
        }
        mesh.boundaries[bi].boundary_type = BoundaryType::Neumann;
        patch_faces.entry(kind).or_default().push(bi);
        for mut edge in [[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[0]]] {
            edge.sort_unstable();
            *boundary_edges.entry(edge).or_default() += 1;
        }
    }
    if boundary_edges.values().any(|&count| count != 2) {
        return Err("canonical boundary has open or nonmanifold edges".into());
    }
    let mut patches = Vec::new();
    let mut area_registry = BTreeMap::new();
    for (offset, (kind, faces)) in patch_faces.into_iter().enumerate() {
        let marker = 30_000 + i32::try_from(offset).map_err(|_| "too many canonical patches")?;
        let area: f64 = faces
            .iter()
            .map(|&i| face_area(&mesh, &mesh.boundaries[i].nodes))
            .sum();
        if !area.is_finite() || area <= 0.0 {
            return Err("canonical boundary patch has invalid area".into());
        }
        for &i in &faces {
            mesh.boundaries[i].marker = marker;
        }
        area_registry.insert(format!("{kind:?}"), area);
        patches.push(ProductInteriorPatch {
            kind,
            marker,
            boundary_faces: faces,
            area_m2: area,
            canonical_normal_m: normal(kind, document),
        });
    }
    let mut sources = Vec::new();
    let mut source_areas = BTreeMap::new();
    for &(i, d) in &drivers {
        sources.push(InteriorFlowSource {
            id: d.id.clone(),
            patch: ProductInteriorPatchKind::DriverRear { driver_index: i },
        });
    }
    for &(i, p) in &ports {
        sources.push(InteriorFlowSource {
            id: p.id.clone(),
            patch: mouth(i),
        });
    }
    let factor = (std::f64::consts::TAU / config.circle_segments as f64).sin()
        / (std::f64::consts::TAU / config.circle_segments as f64);
    for source in &sources {
        let patch = patches
            .iter()
            .find(|p| p.kind == source.patch)
            .ok_or_else(|| format!("missing canonical interface {}", source.id))?;
        let (nominal, center) = match source.patch {
            ProductInteriorPatchKind::DriverRear { driver_index: i } => (
                document.product.drivers[i].lumped.sd_m2,
                document.product.drivers[i]
                    .rear_interface_position_m
                    .ok_or("missing rear center")?,
            ),
            ProductInteriorPatchKind::PortMouth => {
                let p = &document.product.ports[0];
                (
                    std::f64::consts::PI * p.radius_m.powi(2),
                    p.position_m.ok_or("missing mouth")?,
                )
            }
            ProductInteriorPatchKind::PortMouthIndexed { port_index: i } => {
                let p = &document.product.ports[i];
                (
                    std::f64::consts::PI * p.radius_m.powi(2),
                    p.position_m.ok_or("missing mouth")?,
                )
            }
            _ => return Err("unexpected canonical flow source".into()),
        };
        if (patch.area_m2 / (nominal * factor) - 1.0).abs() > 1e-9 {
            return Err(format!(
                "canonical interface {} has incorrect polygon area",
                source.id
            ));
        }
        let mut centroid = [0.0; 3];
        for &i in &patch.boundary_faces {
            let face = &mesh.boundaries[i];
            let area = face_area(&mesh, &face.nodes);
            for (axis, value) in centroid.iter_mut().enumerate() {
                *value += area
                    * face
                        .nodes
                        .iter()
                        .map(|&j| match axis {
                            0 => mesh.nodes[j].x,
                            1 => mesh.nodes[j].y,
                            _ => mesh.nodes[j].z,
                        })
                        .sum::<f64>()
                    / 3.0;
            }
        }
        if (0..3).any(|i| (centroid[i] / patch.area_m2 - center[i]).abs() > 1e-9) {
            return Err("canonical source centroid or physical plane changed".into());
        }
        source_areas.insert(source.id.clone(), [patch.area_m2, nominal]);
    }
    let expected = analytic.gross_volume_m3 - analytic.excluded_solid_volume_m3
        + factor * (analytic.bore_air_volume_m3 - analytic.port_envelope_volume_m3);
    let closure = (volume - expected).abs() / expected;
    if !volume.is_finite() || expected <= 0.0 || !closure.is_finite() || closure > 1e-9 {
        return Err(format!(
            "canonical polygonal fluid volume mismatch: actual {volume}, expected {expected}"
        ));
    }
    let fingerprint = format!(
        "canonical-interior-v1:{:x}",
        Sha256::digest(
            serde_json::to_vec(&(
                chamber,
                &document.product.drivers,
                &document.product.ports,
                config
            ))
            .map_err(|e| e.to_string())?
        )
    );
    Ok(CanonicalChamberMesh {
        chamber_id: chamber.id.clone(),
        sources,
        solid_exclusion_ids: g.solid_exclusions.iter().map(|s| s.id.clone()).collect(),
        diagnostics: CanonicalInteriorMeshDiagnostics {
            analytic,
            expected_polygonal_fluid_volume_m3: expected,
            relative_volume_closure_error: closure,
            circle_relative_area_deficit: 1.0 - factor,
            maximum_element_edge_m: max_edge,
            minimum_tetrahedron_volume_m3: minimum_volume,
            axial_planes_m: planes,
            source_area_m2: source_areas,
            graded_refinement: None,
        },
        interior: ProductInteriorMesh {
            diagnostics: ProductInteriorMeshDiagnostics {
                node_count: mesh.nodes.len(),
                tetrahedron_count: mesh.elements.len(),
                boundary_face_count: mesh.boundaries.len(),
                fluid_volume_m3: volume,
                expected_box_volume_m3: g
                    .bounds
                    .max_m
                    .iter()
                    .zip(g.bounds.min_m)
                    .map(|(a, b)| a - b)
                    .product(),
                patch_area_m2: area_registry,
            },
            mesh,
            patches,
            geometry_fingerprint: fingerprint,
        },
    })
}

/// Prepare all canonical interior fluid boundaries for native named-part inspection.
///
/// Retains the actual volume-mesh coordinates and each chamber's source/solid
/// selections. This prepares geometry only; no FEM pressure field is solved.
///
/// # Errors
/// Rejects disabled/unknown studies, unsupported or invalid meshes, and preview
/// display budgets. Geometry errors never fall back to an exterior surface.
pub fn preview_canonical_interiors(
    document: &ProjectDocument,
    study_id: &str,
    config: CanonicalInteriorMeshConfig,
) -> Result<sonium_speaker_contract::geometry_preview::GeometryPreview, String> {
    if !document
        .studies
        .iter()
        .any(|s| s.study.id == study_id && s.study.enabled)
    {
        return Err("unknown or disabled canonical interior preview study".into());
    }
    let chambers = build_canonical_interior_meshes(document, config)?;
    preview_prepared_canonical_interiors(document, study_id, config, &chambers)
}

pub(crate) fn preview_prepared_canonical_interiors(
    document: &ProjectDocument,
    study_id: &str,
    config: CanonicalInteriorMeshConfig,
    chambers: &[CanonicalChamberMesh],
) -> Result<sonium_speaker_contract::geometry_preview::GeometryPreview, String> {
    use sonium_speaker_contract::geometry_preview::{GeometryPreview, PreviewPart};
    use sonium_speaker_contract::radiation_result::RadiationGeometry;
    let total_tets: usize = chambers
        .iter()
        .map(|c| c.interior.mesh.elements.len())
        .sum();
    let mut geometry = RadiationGeometry {
        nodes_m: Vec::new(),
        triangles: Vec::new(),
        source_index: Vec::new(),
    };
    let mut parts = Vec::new();
    let mut part_index = Vec::new();
    for c in chambers {
        let offset = geometry.nodes_m.len();
        geometry
            .nodes_m
            .extend(c.interior.mesh.nodes.iter().map(|p| [p.x, p.y, p.z]));
        for patch in &c.interior.patches {
            use ProductInteriorPatchKind as K;
            let (label, kind, source) = match patch.kind {
                K::DriverRear { driver_index: i } => (
                    format!("{} / {} rear", c.chamber_id, document.product.drivers[i].id),
                    "driver",
                    Some(i),
                ),
                K::PortMouth => (
                    format!("{} / {} mouth", c.chamber_id, document.product.ports[0].id),
                    "port",
                    Some(document.product.drivers.len()),
                ),
                K::PortMouthIndexed { port_index: i } => (
                    format!("{} / {} mouth", c.chamber_id, document.product.ports[i].id),
                    "port",
                    Some(document.product.drivers.len() + i),
                ),
                K::PortWall => (
                    format!("{} / {} tube", c.chamber_id, document.product.ports[0].id),
                    "port-wall",
                    None,
                ),
                K::PortWallIndexed { port_index: i } => (
                    format!("{} / {} tube", c.chamber_id, document.product.ports[i].id),
                    "port-wall",
                    None,
                ),
                K::SolidExclusion { solid_index: i } => (
                    format!("{} / {}", c.chamber_id, c.solid_exclusion_ids[i]),
                    "solid-envelope",
                    None,
                ),
                K::RigidWall(w) => (format!("{} / {w:?}", c.chamber_id), "cavity-wall", None),
                _ => return Err("unexpected canonical interior preview patch".into()),
            };
            let part = parts.len();
            let chamber_key = c.chamber_id.replace('~', "~0").replace('/', "~1");
            let escape = |id: &str| id.replace('~', "~0").replace('/', "~1");
            let key = match patch.kind {
                K::DriverRear { driver_index: i } => {
                    format!("driver/{}/rear", escape(&document.product.drivers[i].id))
                }
                K::PortMouth => format!("port/{}/mouth", escape(&document.product.ports[0].id)),
                K::PortMouthIndexed { port_index: i } => {
                    format!("port/{}/mouth", escape(&document.product.ports[i].id))
                }
                K::PortWall => format!("port/{}/wall", escape(&document.product.ports[0].id)),
                K::PortWallIndexed { port_index: i } => {
                    format!("port/{}/wall", escape(&document.product.ports[i].id))
                }
                K::SolidExclusion { solid_index: i } => {
                    format!("solid/{}", escape(&c.solid_exclusion_ids[i]))
                }
                K::RigidWall(w) => format!("wall/{w:?}"),
                _ => return Err("unbound canonical preview identity".into()),
            };
            parts.push(PreviewPart {
                id: format!("chamber/{chamber_key}/{key}"),
                label,
                kind: kind.into(),
            });
            for &i in &patch.boundary_faces {
                let face = &c.interior.mesh.boundaries[i];
                let triangles = if face.nodes.len() == 6 {
                    vec![[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
                } else {
                    vec![[0, 1, 2]]
                };
                for triangle in triangles {
                    geometry
                        .triangles
                        .push(triangle.map(|j| face.nodes[j] + offset));
                    geometry.source_index.push(source);
                    part_index.push(part);
                }
            }
        }
    }
    let preview=GeometryPreview{interior_fluid:true,schema_version:1,input_hash:format!("{:x}",Sha256::digest(serde_json::to_vec_pretty(document).map_err(|e|e.to_string())?)),
        model:"canonical interior FEM boundary mesh".into(),requested_study_id:study_id.into(),prepared_study_id:study_id.into(),
        geometry,part_index,parts,product_from_mesh_offset_m:Some([0.0;3]),mesh_frequency_hz:None,
        assumptions:vec![format!("Actual boundaries of {} independent chamber meshes and {total_tets} tetrahedra; no solved cavity pressure or circuit feedback",document.product.chambers.len()),
            "Canonical product coordinates; rear interfaces, outer port mouths and full front-wall bore passages retain their supplied positions".into(),
            format!("{}-sided circular interfaces and fixed polygonal tube walls; named solid envelopes are the supplied rectangular approximations",config.circle_segments),
            "Conforming connected fluid meshes and volume/area checks are not frequency/mesh convergence or measured-speaker qualification".into()]};
    preview.inspect()?;
    Ok(preview)
}

fn face_area(mesh: &Mesh, ids: &[usize]) -> f64 {
    let a = cross(
        delta(&mesh.nodes[ids[1]], &mesh.nodes[ids[0]]),
        delta(&mesh.nodes[ids[2]], &mesh.nodes[ids[0]]),
    );
    dot(a, a).sqrt() / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graded_refinement_preserves_domain_sources_and_is_deterministic() {
        use sonium_speaker_contract::interior_result::GradedInteriorMeshConfig;
        let document = reference();
        let coarse = build_canonical_interior_meshes(&document, Default::default()).unwrap();
        let config = CanonicalInteriorMeshConfig {
            local_refinement: Some(GradedInteriorMeshConfig {
                max_edge_m: 0.12,
                min_interface_edge_m: 0.025,
                growth_rate: 0.75,
                max_bisections: 20000,
            }),
            max_nodes_per_chamber: 20000,
            max_tetrahedra_per_chamber: 100000,
            ..Default::default()
        };
        let fine = build_canonical_interior_meshes(&document, config).unwrap();
        let repeat = build_canonical_interior_meshes(&document, config).unwrap();
        for ((a, b), c) in coarse.iter().zip(&fine).zip(&repeat) {
            let diagnostics = b.diagnostics.graded_refinement.as_ref().unwrap();
            assert!(diagnostics.bisection_count > 0);
            assert!(diagnostics.feature_segment_count > 0);
            assert!(diagnostics.maximum_edge_size_ratio <= 1.0 + 1e-12);
            assert!(b.diagnostics.maximum_element_edge_m <= 0.12 * (1.0 + 1e-12));
            assert!(b.interior.mesh.nodes.len() > a.interior.mesh.nodes.len());
            assert_eq!(
                b.interior.geometry_fingerprint,
                c.interior.geometry_fingerprint
            );
            assert_eq!(b.interior.mesh.nodes, c.interior.mesh.nodes);
            assert_ne!(
                a.interior.geometry_fingerprint,
                b.interior.geometry_fingerprint
            );
            assert!(diagnostics.relative_volume_change < 1e-10);
            assert!(diagnostics.maximum_relative_patch_area_change < 1e-10);
            for (id, areas) in &a.diagnostics.source_area_m2 {
                assert!((b.diagnostics.source_area_m2[id][0] / areas[0] - 1.0).abs() < 1e-10);
            }
            // Physical checks exercise the assembled pressure space,
            // interface work conservation, continuity, and reciprocal rear load.
            let operator = crate::interior_load::InteriorAcousticOperator::build(
                &b.interior,
                &b.sources,
                120.0,
                1.204,
                343.0,
            )
            .unwrap();
            assert_eq!(operator.sources().len(), b.sources.len());
        }
        let preview = preview_canonical_interiors(&document, "geometry", config).unwrap();
        preview.inspect().unwrap();
        let mut exhausted = config;
        exhausted.local_refinement.as_mut().unwrap().max_bisections = 1;
        assert!(
            build_canonical_interior_meshes(&document, exhausted)
                .unwrap_err()
                .contains("resolution not reached")
        );
        exhausted = config;
        exhausted.max_nodes_per_chamber = coarse[0].interior.mesh.nodes.len();
        assert!(
            crate::interior_refinement::refine(
                coarse[0].clone(),
                exhausted.local_refinement.unwrap(),
                exhausted,
            )
            .unwrap_err()
            .contains("resolution not reached")
        );
        exhausted = config;
        exhausted.local_refinement.as_mut().unwrap().growth_rate = f64::NAN;
        assert!(build_canonical_interior_meshes(&document, exhausted).is_err());
        let raw = serde_json::to_value(CanonicalInteriorMeshConfig::default()).unwrap();
        assert!(raw.get("local_refinement").is_none());
        assert_eq!(
            serde_json::from_value::<CanonicalInteriorMeshConfig>(raw).unwrap(),
            CanonicalInteriorMeshConfig::default()
        );
    }

    fn reference() -> ProjectDocument {
        let models = [
            ("woofer", 0.45, "bass", 0.082),
            ("mid", 0.77, "mid", 0.013),
            ("hf", 0.95, "hf", 0.000616),
        ];
        let drivers:Vec<_>=models.into_iter().map(|(id,y,rear,sd)|serde_json::json!({
            "id":id,"position_m":[0.0,y,0.0],"rear_interface_position_m":[0.0,y,-0.025],"normal":[0.0,0.0,1.0],"rear_chamber_id":rear,
            "lumped":{"re_ohm":6.0,"le_h":0.0003,"bl_t_m":6.0,"mms_kg":0.01,"cms_m_per_n":0.001,"rms_n_s_per_m":1.0,"sd_m2":sd,"xmax_m":0.003}
        })).collect();
        let displaced = 0.23 * 0.23 * 0.255
            + 0.09 * 0.09 * 0.055
            + 2.0 * std::f64::consts::PI * 0.048_f64.powi(2) * 0.175;
        let value = serde_json::json!({"schema_version":2,"name":"assumed layered geometry test","imports":[],
            "product":{"cabinet":{"outer_size_m":[0.5,1.1,0.45],"wall_thickness_m":0.025},"drivers":drivers,
                "ports":[{"id":"left","chamber_id":"bass","position_m":[-0.1,0.1,0.0],"radius_m":0.045,"wall_thickness_m":0.003,"length_m":0.2,"end_correction_m":0.065},
                         {"id":"right","chamber_id":"bass","position_m":[0.1,0.1,0.0],"radius_m":0.045,"wall_thickness_m":0.003,"length_m":0.2,"end_correction_m":0.065}],
                "chambers":[{"id":"bass","volume_m3":0.189-displaced,"geometry":{"bounds":{"min_m":[-0.225,0.025,-0.425],"max_m":[0.225,1.075,-0.025]},
                    "solid_exclusions":[{"id":"mid-enclosure","bounds":{"min_m":[-0.115,0.655,-0.28],"max_m":[0.115,0.885,-0.025]}},
                                        {"id":"hf-cup","bounds":{"min_m":[-0.045,0.905,-0.08],"max_m":[0.045,0.995,-0.025]}}]}},
                    {"id":"mid","volume_m3":0.18*0.18*0.23,"geometry":{"bounds":{"min_m":[-0.09,0.68,-0.255],"max_m":[0.09,0.86,-0.025]}}},
                    {"id":"hf","volume_m3":0.045*0.045*0.035,"geometry":{"bounds":{"min_m":[-0.0225,0.9275,-0.06],"max_m":[0.0225,0.9725,-0.025]}}}]},
            "studies":[{"study":{"id":"geometry","kind":"driver_linear","fidelity":"lumped","enabled":true},"inputs":{"type":"driver_linear","driver_id":"woofer","drive":{"voltage_vrms":2.83,"start_hz":30.0,"end_hz":60.0,"points":3}}}]
        });
        ProjectDocument::decode(&value.to_string()).unwrap()
    }

    #[test]
    fn three_chambers_keep_both_ports_full_passages_and_explicit_rear_sources() {
        let document = reference();
        let meshes = build_canonical_interior_meshes(&document, Default::default()).unwrap();
        assert_eq!(meshes.len(), 3);
        assert_eq!(
            meshes[0]
                .sources
                .iter()
                .map(|s| s.id.as_str())
                .collect::<Vec<_>>(),
            ["woofer", "left", "right"]
        );
        assert_eq!(
            meshes[0].sources[2].patch,
            ProductInteriorPatchKind::PortMouthIndexed { port_index: 1 }
        );
        for c in &meshes {
            assert!(c.diagnostics.relative_volume_closure_error < 1e-12);
            assert!(
                c.interior
                    .geometry_fingerprint
                    .starts_with("canonical-interior-v1:")
            );
            for source in &c.sources {
                let patch = c.interior.patch(source.patch).unwrap();
                for &face in &patch.boundary_faces {
                    let expected =
                        if matches!(source.patch, ProductInteriorPatchKind::DriverRear { .. }) {
                            -0.025
                        } else {
                            0.0
                        };
                    assert!(
                        c.interior.mesh.boundaries[face].nodes.iter().all(|&i| c
                            .interior
                            .mesh
                            .nodes[i]
                            .z
                            == expected)
                    );
                }
            }
        }
        assert!(meshes[0].diagnostics.axial_planes_m.contains(&-0.2));
        assert!(meshes[0].diagnostics.axial_planes_m.contains(&-0.025));
        assert!(meshes[0].diagnostics.axial_planes_m.contains(&0.0));
        let preview =
            preview_canonical_interiors(&document, "geometry", Default::default()).unwrap();
        assert!(preview.interior_fluid);
        assert_eq!(preview.product_from_mesh_offset_m, Some([0.0; 3]));
        assert_eq!(preview.parts.iter().filter(|p| p.kind == "port").count(), 2);
        assert!(
            preview
                .parts
                .iter()
                .any(|p| p.id == "chamber/bass/port/right/mouth")
        );
        assert_eq!(
            preview.parts.iter().filter(|p| p.kind == "driver").count(),
            3
        );
        assert_eq!(
            preview
                .parts
                .iter()
                .filter(|p| p.kind == "solid-envelope")
                .count(),
            2
        );
        preview.inspect().unwrap();
    }

    #[test]
    fn uniform_refinement_preserves_polygonal_geometry_and_named_source_areas() {
        let document = reference();
        let coarse = build_canonical_interior_meshes(&document, Default::default()).unwrap();
        let fine = build_canonical_interior_meshes(
            &document,
            CanonicalInteriorMeshConfig {
                uniform_refinement_levels: 1,
                max_nodes_per_chamber: 20000,
                max_tetrahedra_per_chamber: 100000,
                ..Default::default()
            },
        )
        .unwrap();
        for (a, b) in coarse.iter().zip(&fine) {
            assert_eq!(
                b.interior.mesh.elements.len(),
                8 * a.interior.mesh.elements.len()
            );
            assert!(
                (a.interior.diagnostics.fluid_volume_m3 - b.interior.diagnostics.fluid_volume_m3)
                    .abs()
                    < 1e-12
            );
            assert!(
                b.diagnostics.maximum_element_edge_m
                    <= a.diagnostics.maximum_element_edge_m / 2.0 + 1e-12
            );
            assert_ne!(
                a.interior.geometry_fingerprint,
                b.interior.geometry_fingerprint
            );
            for (source, areas) in &a.diagnostics.source_area_m2 {
                assert!((areas[0] - b.diagnostics.source_area_m2[source][0]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn unsupported_or_unknown_geometry_is_rejected_without_replacement() {
        let mut document = reference();
        document.product.chambers[1].geometry = None;
        assert!(
            build_canonical_interior_meshes(&document, Default::default())
                .unwrap_err()
                .contains("every chamber requires explicit")
        );
        let mut document = reference();
        document.product.drivers[0].normal = [1.0, 0.0, 0.0];
        document.product.drivers[0].rear_interface_position_m = Some([0.225, 0.45, -0.2]);
        document.validate().unwrap();
        assert!(
            build_canonical_interior_meshes(&document, Default::default())
                .unwrap_err()
                .contains("non-extruded")
        );
        let document = reference();
        assert!(
            build_canonical_interior_meshes(
                &document,
                CanonicalInteriorMeshConfig {
                    max_nodes_per_chamber: 50,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            build_canonical_interior_meshes(
                &document,
                CanonicalInteriorMeshConfig {
                    uniform_refinement_levels: 3,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(preview_canonical_interiors(&document, "unknown", Default::default()).is_err());
    }

    #[test]
    fn legacy_single_cavity_adapter_cannot_drop_canonical_interfaces() {
        use sonium_sim_speaker_modeling::fem_bem_coupling::mesh_bridge::{
            ProductCouplingMesh, ProductCouplingMeshError,
        };
        use sonium_sim_speaker_modeling::{
            CabinetDesign, CrossoverBranch, CrossoverNetwork, ProductDesign, ProductDriver,
        };
        let d = ProductDesign {
            cabinet: CabinetDesign {
                port: None,
                ..Default::default()
            },
            drivers: vec![ProductDriver {
                id: "driver".into(),
                radius_m: 0.04,
                position_m: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                force_factor_tm: 6.0,
                coil_resistance_ohm: 6.0,
                coil_reactance_ohm: 0.2,
                mechanical_resistance_n_s_per_m: 1.0,
                mechanical_reactance_n_s_per_m: 0.1,
                crossover_branch: 0,
            }],
            crossover: CrossoverNetwork {
                branches: vec![CrossoverBranch::default()],
            },
            waveguide: None,
            structural_acoustic: None,
        };
        d.validate().unwrap();
        let mesh = build_canonical_interior_meshes(&reference(), Default::default())
            .unwrap()
            .remove(0);
        use sonium_sim_speaker_modeling::fem_bem_coupling::monolithic::{
            MonolithicProductCouplingError, MonolithicSealedProductCoupling,
        };
        assert!(matches!(
            MonolithicSealedProductCoupling::new(&d, mesh.interior.clone(), 343.0, 1.204),
            Err(MonolithicProductCouplingError::UnsupportedCanonicalInterior)
        ));
        let mut stale = ProductCouplingMesh::build(
            &d,
            sonium_sim_speaker_modeling::ProductInteriorMeshConfig::default(),
        )
        .unwrap();
        stale.interior = mesh.interior.clone();
        assert!(matches!(
            MonolithicSealedProductCoupling::from_coupling_mesh(&d, stale, 343.0, 1.204),
            Err(MonolithicProductCouplingError::UnsupportedCanonicalInterior)
        ));
        assert!(matches!(
            ProductCouplingMesh::from_interior(&d, mesh.interior),
            Err(ProductCouplingMeshError::UnsupportedCanonicalInterior)
        ));
    }
}
