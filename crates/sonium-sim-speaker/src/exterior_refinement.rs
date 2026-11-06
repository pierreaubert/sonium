//! Bounded conforming refinement around actual exterior source patches.
//!
//! A fixed physical size field uses each original patch's equivalent radius
//! and distance to its triangles. Shared-edge bisection preserves the original
//! polyhedral geometry, source polygons and region identities. Longest-edge
//! propagation limits sliver creation. This is geometric grading, not an
//! acoustic error estimator or a claim of converged radiation loads.

// Rust guideline compliant 2026-02-21

use crate::mesh_gen::{MeshRegion, SpeakerMesh, refine_planar_surface_mesh};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

type Edge = (usize, usize);
type EdgeIncidence = BTreeMap<Edge, Vec<(usize, usize)>>;

/// Physical size policy for a bounded flat exterior reference mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradedExteriorMeshConfig {
    /// Maximum edge length anywhere on the surface, in meters.
    pub maximum_edge_m: f64,
    /// Minimum edge target divided by each patch's equivalent radius.
    pub aperture_edge_fraction: f64,
    /// Linear increase of target size with distance from a source patch.
    pub growth_rate: f64,
    /// Maximum number of shared-edge bisections; exhaustion returns an error.
    pub max_bisections: usize,
    /// Maximum output vertices, within the explicit 900-vertex preprocessing envelope.
    pub max_nodes: usize,
    /// Maximum output triangles, within the explicit 1800-panel preprocessing envelope.
    pub max_triangles: usize,
}

/// Geometric refinement evidence, separate from acoustic qualification.
#[derive(Debug, Clone, Serialize)]
pub struct GradedExteriorMeshReport {
    /// Exact policy executed by the refiner.
    pub config: GradedExteriorMeshConfig,
    /// Original vertex count.
    pub input_nodes: usize,
    /// Refined vertex count.
    pub output_nodes: usize,
    /// Original triangle count.
    pub input_triangles: usize,
    /// Refined triangle count.
    pub output_triangles: usize,
    /// Number of conforming shared-edge bisections.
    pub bisections: usize,
    /// Largest final edge/size-target ratio at endpoints and midpoint.
    pub maximum_edge_target_ratio: f64,
    /// Number of actual source-triangle distance evaluations.
    pub feature_distance_evaluations: usize,
    /// Signed polyhedral volume before and after refinement, in cubic meters.
    pub enclosed_volume_m3: [f64; 2],
    /// Actual source areas before refinement, keyed by stable source index.
    pub input_source_areas_m2: BTreeMap<usize, f64>,
    /// Actual source areas after refinement, keyed by stable source index.
    pub output_source_areas_m2: BTreeMap<usize, f64>,
}

#[derive(Debug)]
struct Feature {
    vertices: [[f64; 3]; 3],
    minimum_edge_m: f64,
}

fn source(region: MeshRegion) -> Result<Option<usize>, String> {
    match region {
        MeshRegion::WooferAperture => Ok(Some(0)),
        MeshRegion::TweeterAperture => Ok(Some(1)),
        MeshRegion::DriverAperture(i) => Ok(Some(i)),
        MeshRegion::CabinetWall | MeshRegion::Waveguide => Ok(None),
        MeshRegion::PortAperture => {
            Err("graded exterior requires individually identified port sources".into())
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}
fn triangle_edges(t: [usize; 3]) -> [Edge; 3] {
    [edge(t[0], t[1]), edge(t[1], t[2]), edge(t[2], t[0])]
}
fn length_squared(mesh: &SpeakerMesh, e: Edge) -> f64 {
    let delta = sub(mesh.nodes[e.0], mesh.nodes[e.1]);
    dot(delta, delta)
}

fn point_triangle_distance(point: [f64; 3], triangle: [[f64; 3]; 3]) -> f64 {
    let first = sub(triangle[1], triangle[0]);
    let second = sub(triangle[2], triangle[0]);
    let normal = cross(first, second);
    let n2 = dot(normal, normal);
    let relative = sub(point, triangle[0]);
    let u = dot(cross(relative, second), normal) / n2;
    let v = dot(cross(first, relative), normal) / n2;
    if u >= 0. && v >= 0. && u + v <= 1. {
        return dot(relative, normal).abs() / n2.sqrt();
    }
    [(0, 1), (1, 2), (2, 0)]
        .into_iter()
        .map(|(i, j)| {
            let segment = sub(triangle[j], triangle[i]);
            let relative = sub(point, triangle[i]);
            let t = (dot(relative, segment) / dot(segment, segment)).clamp(0., 1.);
            let delta = std::array::from_fn(|a| relative[a] - t * segment[a]);
            dot(delta, delta).sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}

fn size_target(
    point: [f64; 3],
    features: &[Feature],
    maximum_edge_m: f64,
    growth_rate: f64,
    evaluations: &mut usize,
) -> Result<f64, String> {
    *evaluations = evaluations.saturating_add(features.len());
    if *evaluations > 100_000_000 {
        return Err("graded exterior exceeded 100 million feature-distance evaluations".into());
    }
    let mut target = maximum_edge_m;
    for feature in features {
        let distance = point_triangle_distance(point, feature.vertices);
        if !distance.is_finite() {
            return Err("unresolvable source-feature distance".into());
        }
        target = target.min(feature.minimum_edge_m + growth_rate * distance);
    }
    Ok(target)
}

fn incidence(mesh: &SpeakerMesh) -> Result<EdgeIncidence, String> {
    let mut result = EdgeIncidence::new();
    for (i, t) in mesh.triangles.iter().enumerate() {
        for (local, e) in triangle_edges(*t).into_iter().enumerate() {
            result.entry(e).or_default().push((i, local));
        }
    }
    for (e, owners) in &result {
        if owners.len() != 2 {
            return Err(format!(
                "graded exterior edge {e:?} has {} owners; expected two",
                owners.len()
            ));
        }
        let (a, i) = owners[0];
        let (b, j) = owners[1];
        if mesh.triangles[a][i] != mesh.triangles[b][(j + 1) % 3] {
            return Err(format!(
                "graded exterior edge {e:?} has inconsistent winding"
            ));
        }
    }
    Ok(result)
}

fn geometric_measures(mesh: &SpeakerMesh) -> Result<(f64, BTreeMap<usize, f64>), String> {
    let mut volume = 0.;
    let mut areas = BTreeMap::new();
    let origin = mesh.nodes[0];
    for (t, r) in mesh.triangles.iter().zip(&mesh.region) {
        let [a, b, c] = t.map(|i| mesh.nodes[i]);
        let normal = cross(sub(b, a), sub(c, a));
        let area = dot(normal, normal).sqrt() * 0.5;
        if !area.is_finite() || area <= 0. {
            return Err("graded exterior requires nondegenerate finite panels".into());
        }
        volume += dot(sub(a, origin), cross(sub(b, origin), sub(c, origin))) / 6.;
        if let Some(s) = source(*r)? {
            *areas.entry(s).or_default() += area;
        }
    }
    if !volume.is_finite() || volume <= 0. || areas.is_empty() {
        return Err(
            "graded exterior requires positive outward volume and identified sources".into(),
        );
    }
    Ok((volume, areas))
}

fn validate_vertex_fans(mesh: &SpeakerMesh, edges: &EdgeIncidence) -> Result<(), String> {
    let mut fans = vec![Vec::new(); mesh.nodes.len()];
    for (i, t) in mesh.triangles.iter().enumerate() {
        for &v in t {
            fans[v].push(i);
        }
    }
    for (v, fan) in fans.iter().enumerate() {
        let Some(&first) = fan.first() else {
            return Err("graded exterior has an unused vertex".into());
        };
        let mut visited = BTreeSet::new();
        let mut stack = vec![first];
        while let Some(t) = stack.pop() {
            if !visited.insert(t) {
                continue;
            }
            for e in triangle_edges(mesh.triangles[t]) {
                if e.0 == v || e.1 == v {
                    stack.extend(edges[&e].iter().map(|&(owner, _)| owner));
                }
            }
        }
        if visited.len() != fan.len() {
            return Err(format!(
                "graded exterior vertex {v} has disconnected surface fans"
            ));
        }
    }
    Ok(())
}

/// Refines a closed flat exterior around its original source patches.
///
/// The target is `min(h_max, fraction*sqrt(patch_area/pi)+growth*distance)`
/// over actual source triangles. Edge endpoints and midpoint share the most
/// restrictive target. Longest-edge propagation bisects both incident faces
/// using one midpoint, preserving manifold incidence and parent winding.
/// The input is never mutated, including on budget exhaustion.
///
/// # Errors
/// Rejects invalid policies, open/inward/disconnected/curved meshes, unnamed
/// ports, resource exhaustion and failed area/volume conservation checks.
pub fn refine_graded_exterior_mesh(
    input: &SpeakerMesh,
    config: &GradedExteriorMeshConfig,
) -> Result<(SpeakerMesh, GradedExteriorMeshReport), String> {
    if !config.maximum_edge_m.is_finite()
        || config.maximum_edge_m <= 0.
        || !config.aperture_edge_fraction.is_finite()
        || config.aperture_edge_fraction <= 0.
        || !config.growth_rate.is_finite()
        || config.growth_rate < 0.
        || !(1..=900).contains(&config.max_nodes)
        || !(1..=1800).contains(&config.max_triangles)
        || config.max_bisections > 1024
        || input.nodes.is_empty()
        || input.nodes.len() > config.max_nodes
    {
        return Err("graded exterior requires positive finite sizes, nonnegative growth and bounded 900-node/1800-panel preprocessing resources".into());
    }
    let mut mesh = refine_planar_surface_mesh(input, 0, config.max_triangles)?;
    let edges = incidence(&mesh)?;
    validate_vertex_fans(&mesh, &edges)?;
    let mut visited = BTreeSet::from([0]);
    loop {
        let previous = visited.len();
        for &(a, b) in edges.keys() {
            if visited.contains(&a) || visited.contains(&b) {
                visited.insert(a);
                visited.insert(b);
            }
        }
        if visited.len() == previous {
            break;
        }
    }
    if visited.len() != mesh.nodes.len() {
        return Err(
            "graded exterior requires one connected surface without unused vertices".into(),
        );
    }
    let (initial_volume, initial_areas) = geometric_measures(&mesh)?;
    let mut features = Vec::new();
    for (t, r) in mesh.triangles.iter().zip(&mesh.region) {
        if let Some(s) = source(*r)? {
            let minimum_edge_m =
                config.aperture_edge_fraction * (initial_areas[&s] / std::f64::consts::PI).sqrt();
            if !minimum_edge_m.is_finite() || minimum_edge_m <= 0. {
                return Err("unresolvable source edge target".into());
            }
            features.push(Feature {
                vertices: t.map(|i| mesh.nodes[i]),
                minimum_edge_m,
            });
        }
    }
    let mut bisections = 0;
    let mut evaluations = 0usize;
    // Geometry and the physical size field are fixed. Cache exact samples,
    // rather than repeating feature-distance work after every bisection.
    let mut node_targets = mesh
        .nodes
        .iter()
        .map(|&point| {
            size_target(
                point,
                &features,
                config.maximum_edge_m,
                config.growth_rate,
                &mut evaluations,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut edge_targets = BTreeMap::<Edge, f64>::new();
    let maximum_ratio = loop {
        let owners = incidence(&mesh)?;
        let mut worst = (0., None);
        for &e in owners.keys() {
            let target = if let Some(&target) = edge_targets.get(&e) {
                target
            } else {
                let middle =
                    std::array::from_fn(|i| 0.5 * mesh.nodes[e.0][i] + 0.5 * mesh.nodes[e.1][i]);
                let target = node_targets[e.0].min(node_targets[e.1]).min(size_target(
                    middle,
                    &features,
                    config.maximum_edge_m,
                    config.growth_rate,
                    &mut evaluations,
                )?);
                edge_targets.insert(e, target);
                target
            };
            let ratio = length_squared(&mesh, e).sqrt() / target;
            if !ratio.is_finite() {
                return Err("nonfinite graded edge ratio".into());
            }
            if ratio > worst.0 {
                worst = (ratio, Some(e));
            }
        }
        if worst.0 <= 1. + 1e-12 {
            break worst.0;
        }
        if bisections >= config.max_bisections
            || mesh.nodes.len() + 1 > config.max_nodes
            || mesh.triangles.len() + 2 > config.max_triangles
        {
            return Err(format!(
                "graded exterior budget exhausted after {bisections} bisections at {} nodes/{} triangles; maximum edge/target ratio {}",
                mesh.nodes.len(),
                mesh.triangles.len(),
                worst.0
            ));
        }
        let mut selected = worst.1.ok_or("missing violating edge")?;
        // Total ordering by length then node IDs prevents equal-length cycles.
        loop {
            let mut longest = selected;
            for &(t, _) in &owners[&selected] {
                for e in triangle_edges(mesh.triangles[t]) {
                    let compare =
                        length_squared(&mesh, e).total_cmp(&length_squared(&mesh, longest));
                    if compare.is_gt() || (compare.is_eq() && e > longest) {
                        longest = e;
                    }
                }
            }
            if longest == selected {
                break;
            }
            selected = longest;
        }
        let midpoint = mesh.nodes.len();
        mesh.nodes.push(std::array::from_fn(|a| {
            0.5 * mesh.nodes[selected.0][a] + 0.5 * mesh.nodes[selected.1][a]
        }));
        node_targets.push(size_target(
            mesh.nodes[midpoint],
            &features,
            config.maximum_edge_m,
            config.growth_rate,
            &mut evaluations,
        )?);
        edge_targets.remove(&selected);
        mesh.node_normals.push([0.; 3]);
        for &(owner, local) in &owners[&selected] {
            let t = mesh.triangles[owner];
            let [a, b, c] = [t[local], t[(local + 1) % 3], t[(local + 2) % 3]];
            mesh.triangles[owner] = [a, midpoint, c];
            mesh.triangles.push([midpoint, b, c]);
            mesh.region.push(mesh.region[owner]);
        }
        bisections += 1;
    };
    let (volume, areas) = geometric_measures(&mesh)?;
    if (volume - initial_volume).abs() > 1e-11 * initial_volume
        || areas.len() != initial_areas.len()
        || initial_areas
            .iter()
            .any(|(s, a)| (areas.get(s).copied().unwrap_or(0.) - a).abs() > 1e-11 * a)
    {
        return Err("graded exterior failed signed-volume/source-area conservation".into());
    }
    let report = GradedExteriorMeshReport {
        config: config.clone(),
        input_nodes: input.nodes.len(),
        output_nodes: mesh.nodes.len(),
        input_triangles: input.triangles.len(),
        output_triangles: mesh.triangles.len(),
        bisections,
        maximum_edge_target_ratio: maximum_ratio,
        feature_distance_evaluations: evaluations,
        enclosed_volume_m3: [initial_volume, volume],
        input_source_areas_m2: initial_areas,
        output_source_areas_m2: areas,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetrahedron() -> SpeakerMesh {
        SpeakerMesh {
            nodes: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            node_normals: vec![[0.; 3]; 4],
            region: vec![
                MeshRegion::DriverAperture(0),
                MeshRegion::CabinetWall,
                MeshRegion::CabinetWall,
                MeshRegion::CabinetWall,
            ],
        }
    }

    fn policy() -> GradedExteriorMeshConfig {
        GradedExteriorMeshConfig {
            maximum_edge_m: 0.6,
            aperture_edge_fraction: 1.,
            growth_rate: 1.,
            max_bisections: 500,
            max_nodes: 600,
            max_triangles: 1024,
        }
    }

    #[test]
    fn graded_closed_tetrahedron_preserves_independent_geometry_and_is_deterministic() {
        let input = tetrahedron();
        let (mesh, report) =
            refine_graded_exterior_mesh(&input, &policy()).expect("graded tetrahedron");
        let (again, _) = refine_graded_exterior_mesh(&input, &policy()).expect("repeat");
        assert_eq!(mesh.nodes, again.nodes);
        assert_eq!(mesh.triangles, again.triangles);
        assert!(report.bisections > 0 && report.maximum_edge_target_ratio <= 1. + 1e-12);
        assert!((report.enclosed_volume_m3[1] - 1. / 6.).abs() < 1e-14);
        assert!((report.output_source_areas_m2[&0] - 0.5).abs() < 1e-14);
        assert_eq!(mesh.nodes.len(), 4 + report.bisections);
        assert_eq!(mesh.triangles.len(), 4 + 2 * report.bisections);
        // One source triangle: initial vertices/edges and at most five new
        // exact samples per bisection, independent of repeated edge scans.
        assert!(report.feature_distance_evaluations <= 10 + 5 * report.bisections);
        for t in &mesh.triangles {
            let vertices = t.map(|i| mesh.nodes[i]);
            // Every child remains on one of the four original planes.
            assert!((0..4).any(|face| vertices.iter().all(|p| {
                let coordinate = if face == 3 {
                    p.iter().sum::<f64>() - 1.
                } else {
                    p[face]
                };
                coordinate.abs() < 1e-14
            })));
            let n = cross(sub(vertices[1], vertices[0]), sub(vertices[2], vertices[0]));
            let center =
                std::array::from_fn(|a| vertices.iter().map(|p| p[a]).sum::<f64>() / 3. - 0.25);
            assert!(
                dot(n, center) > 0.,
                "child winding must point away from the interior"
            );
        }
        let mut translated = input.clone();
        for p in &mut translated.nodes {
            for (value, shift) in p.iter_mut().zip([1000., -400., 50.]) {
                *value += shift;
            }
        }
        let (translated, _) =
            refine_graded_exterior_mesh(&translated, &policy()).expect("translated");
        assert_eq!(mesh.triangles, translated.triangles);
    }

    #[test]
    fn source_triangle_distance_matches_plane_edge_and_vertex_limits() {
        let t = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        for (p, expected) in [
            ([0.2, 0.3, 2.], 2.),
            ([1., 1., 1.], 1.5_f64.sqrt()),
            ([-1., -1., 0.], 2_f64.sqrt()),
            ([0.5, -0.2, 0.], 0.2),
        ] {
            assert!((point_triangle_distance(p, t) - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn invalid_geometry_and_exhausted_resources_never_return_a_partial_mesh() {
        let original = tetrahedron();
        let mut config = policy();
        config.max_nodes = 4;
        assert!(
            refine_graded_exterior_mesh(&original, &config)
                .unwrap_err()
                .contains("budget exhausted")
        );
        assert_eq!(original.nodes.len(), 4);
        assert_eq!(original.triangles.len(), 4);
        let mut open = original.clone();
        open.triangles.pop();
        open.region.pop();
        assert!(refine_graded_exterior_mesh(&open, &policy()).is_err());
        let mut inward = original.clone();
        for t in &mut inward.triangles {
            t.swap(0, 1);
        }
        assert!(refine_graded_exterior_mesh(&inward, &policy()).is_err());
        let mut curved = original.clone();
        curved.node_normals[0] = [0., 0., 1.];
        assert!(refine_graded_exterior_mesh(&curved, &policy()).is_err());
        let mut pinched = original.clone();
        pinched
            .nodes
            .extend([[-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]);
        pinched.node_normals.extend([[0.; 3]; 3]);
        for t in &original.triangles {
            let mut t = t.map(|i| if i == 0 { 0 } else { i + 3 });
            t.swap(0, 1);
            pinched.triangles.push(t);
        }
        pinched.region.extend(original.region.iter().copied());
        assert!(
            refine_graded_exterior_mesh(&pinched, &policy())
                .unwrap_err()
                .contains("disconnected surface fans")
        );
        config = policy();
        config.growth_rate = f64::NAN;
        assert!(refine_graded_exterior_mesh(&original, &config).is_err());
        config = policy();
        config.maximum_edge_m = 2.;
        config.aperture_edge_fraction = 10.;
        config.max_bisections = 0;
        let (_, report) =
            refine_graded_exterior_mesh(&original, &config).expect("already within policy");
        assert_eq!(report.bisections, 0);
        assert!(report.maximum_edge_target_ratio < 1.);
    }
}
