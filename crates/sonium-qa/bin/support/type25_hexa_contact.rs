//! Original HA8 TYPE25 surface identities, stiffness, gaps and erosion topology.
//!
//! Every internal solid face retains its starter slot and negative stiffness
//! until exposure. Both sides of fixed shell obstacles remain present. This
//! module does not replace transient ownership, contact forces or nodal tags.

// Rust guideline compliant 2026-02-21
use super::model::Model;
use sonium_fem::physics::solid::contact::{
    eroding_surface::{ElementFace, ErodingSurface},
    type25_boundaries::{BoundaryFace, FreeBoundaryNormals, update_free_boundaries},
    type25_gap::{
        MainFaceGap, MainGapSegment, initial_main_gaps, initial_shell_solid_secondary_gaps,
    },
    type25_membership::SurfaceMembership,
    type25_neighbor_repair::{EdgeNeighbor, RepairSegment, repair_solid_neighbors},
    type25_neighbors::initial_segment_topology,
    type25_normals::{shared_edge_bisector, shell_face_normals},
    type25_segments::{
        PreparedSegment, SurfaceSegment, brick_surface_faces, orient_activated_solid_segment,
        prepare_segments,
    },
    type25_stiffness::{NodalContributions, SolidOwner, solid_face_stiffness},
    type25_vertices::{ContactVertices, contact_vertices, solid_vertex_alternatives},
};
use std::collections::{BTreeMap, BTreeSet};

/// Persistent material owners of a prepared solid face or fixed obstacle shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Face {
    Solid(Vec<usize>),
    Shell(usize),
}

/// One persistent one-based TYPE25 contact segment.
#[derive(Clone, Debug)]
pub struct Segment {
    pub id: usize,
    pub prepared: PreparedSegment,
    pub nodes: [usize; 4],
    pub face: Face,
    pub stiffness: f64,
    pub gap: MainFaceGap,
}

/// Full original self-contact interface, including inactive internal faces.
#[derive(Clone, Debug)]
pub struct Topology {
    pub segments: Vec<Segment>,
    pub secondary_stiffness: BTreeMap<usize, f64>,
    pub secondary_gaps: BTreeMap<usize, f64>,
    pub neighbors: Vec<[EdgeNeighbor; 4]>,
    pub deleted: BTreeSet<usize>,
    pub vertices: ContactVertices,
    pub vertex_marked: Vec<bool>,
    pub vertex_alternatives: Vec<[Vec<usize>; 4]>,
    pub boundary_corners: Vec<[[f32; 3]; 2]>,
    element_nodes: BTreeMap<usize, [usize; 8]>,
    surface: ErodingSurface,
}

/// Current source-precision normals and free-boundary corner observations.
#[derive(Debug)]
pub struct Geometry {
    pub faces: Vec<BoundaryFace>,
    pub boundary: FreeBoundaryNormals,
    pub edge_normals: Vec<[[f32; 3]; 4]>,
}

/// Source segment changes after one scheduled contact-erosion pass.
#[derive(Debug, Default)]
pub struct ErosionUpdate {
    pub removed: usize,
    pub activated: Vec<usize>,
    pub deactivated: Vec<usize>,
    /// Source positive-to-zero transition schedules TAGOFF3N even after prior removal.
    pub refresh_nodal_tags: bool,
}

fn key(mut nodes: [usize; 4]) -> [usize; 4] {
    nodes.sort_unstable();
    nodes
}

fn area(nodes: [usize; 4], positions: &BTreeMap<usize, [f64; 3]>) -> Result<f64, &'static str> {
    let p = nodes.map(|n| positions[&n]);
    let a: [f64; 3] = std::array::from_fn(|d| p[2][d] - p[0][d]);
    let b: [f64; 3] = std::array::from_fn(|d| p[3][d] - p[1][d]);
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let area = 0.5 * cross.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !area.is_finite() || area <= 0. {
        return Err("invalid original HA8 contact area");
    }
    Ok(area)
}

impl Topology {
    /// Initializes the original combined solid/shell TYPE25 self-contact surface.
    ///
    /// This uses reference geometry and physical brick volumes. Shell modulus
    /// and thickness are the original steel E=210 and t=1.5. The rigid master
    /// is not a contact secondary; all connected physical solid/shell nodes are.
    ///
    /// # Errors
    /// Rejects invalid topology, stiffness, gaps, geometry or source adjacency.
    pub fn new(model: &Model) -> Result<Self, String> {
        let mut all_faces = Vec::new();
        let mut owners: BTreeMap<[usize; 4], Vec<usize>> = BTreeMap::new();
        let mut records = Vec::new();
        let mut nodal: BTreeMap<usize, NodalContributions> = BTreeMap::new();
        let mut element_nodes = BTreeMap::new();
        let mut reference_volume = BTreeMap::new();
        for brick in &model.bricks {
            element_nodes.insert(brick.id, brick.nodes);
            reference_volume.insert(brick.id, brick.geometry.volume);
            for n in brick.nodes {
                let entry = nodal.entry(n).or_default();
                let volume = brick.geometry.volume / 8.;
                entry.solid_volume += volume;
                entry.bulk_volume += (70. / 3.) * volume;
            }
            for face in brick_surface_faces(brick.nodes)? {
                owners.entry(key(face)).or_default().push(brick.id);
                records.push((brick.id, face));
                all_faces.push(ElementFace {
                    element: brick.id,
                    nodes: face.to_vec(),
                });
            }
        }
        let surface = ErodingSurface::new(all_faces)?;
        for list in owners.values_mut() {
            list.sort_unstable();
        }
        // CREATE_SURFACE_FROM_ELEMENT/SORT_SURF resolve element/node ties
        // before I25SURFI's stable canonical sorting and duplicate filtering.
        records.sort_by_key(|&(element, nodes)| (element, nodes));
        let mut input: Vec<_> = records
            .into_iter()
            .map(|(_, nodes)| SurfaceSegment {
                nodes,
                source_type: 1,
                membership: SurfaceMembership::First,
            })
            .collect();
        let mut shell_ids = BTreeMap::new();
        let mut thickness = BTreeMap::new();
        for shell in &model.shells {
            shell_ids.insert(shell.nodes, shell.id);
            for n in shell.nodes {
                thickness.insert(n, 0.75);
                let entry = nodal.entry(n).or_default();
                entry.shell_modulus_thickness += 210. * 1.5;
                entry.shell_count += 1;
            }
            input.push(SurfaceSegment {
                nodes: shell.nodes,
                source_type: 3,
                membership: SurfaceMembership::First,
            });
        }
        let prepared = prepare_segments(&input)?;
        let gap_inputs: Vec<_> = prepared
            .iter()
            .map(|p| MainGapSegment {
                nodes: p.nodes,
                solid: p.segment_type == 0,
            })
            .collect();
        let gaps = initial_main_gaps(&thickness, &gap_inputs, 1., 1e30)?;
        let secondary_gaps = initial_shell_solid_secondary_gaps(
            &thickness,
            &gap_inputs,
            &nodal.keys().copied().collect::<Vec<_>>(),
            1.,
            1e30,
            true,
        )?;
        let mut segments = Vec::with_capacity(prepared.len());
        for (i, (prepared, gap)) in prepared.into_iter().zip(gaps).enumerate() {
            let (face, stiffness) = if prepared.segment_type == 0 {
                let list = &owners[&key(prepared.nodes)];
                let owner = |id: usize| SolidOwner {
                    volume: reference_volume[&id],
                    bulk_modulus: 70. / 3.,
                    fill_fraction: 1.,
                };
                let stiffness = solid_face_stiffness(
                    area(prepared.nodes, &model.positions)?,
                    1.,
                    owner(list[0]),
                    list.get(1).map(|&id| owner(id)),
                )?;
                (Face::Solid(list.clone()), stiffness)
            } else {
                (
                    Face::Shell(shell_ids[&input[prepared.input_index].nodes]),
                    210. * 1.5,
                )
            };
            segments.push(Segment {
                id: i + 1,
                nodes: prepared.nodes,
                prepared,
                face,
                stiffness,
                gap,
            });
        }
        let selected: Vec<_> = segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        let faces: Vec<_> = selected.iter().map(|&i| segments[i].nodes).collect();
        let initial = initial_segment_topology(&faces, &model.positions)?;
        let mut neighbors = vec![[None; 4]; segments.len()];
        for (i, row) in initial.neighbors.into_iter().enumerate() {
            neighbors[selected[i]] = row.map(|link| link.map(|(j, e)| (selected[j], e)));
        }
        let faces: Vec<_> = segments.iter().map(|s| s.nodes).collect();
        let solid: Vec<_> = segments
            .iter()
            .map(|s| matches!(s.face, Face::Solid(_)))
            .collect();
        let mut vertex_marked: Vec<_> = segments.iter().map(|s| s.stiffness < 0.).collect();
        for (&i, multiple) in selected.iter().zip(initial.multiple_neighbors) {
            vertex_marked[i] |= solid[i] && multiple;
        }
        let vertex_alternatives =
            solid_vertex_alternatives(&faces, &solid, &vertex_marked, &neighbors)?;
        let vertices = contact_vertices(&faces, &neighbors, &vertex_alternatives)?;
        let boundary_corners = vec![[[0.; 3]; 2]; vertices.count];
        let secondary_stiffness = nodal
            .into_iter()
            .map(|(n, c)| c.stiffness().map(|k| (n, k)))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            segments,
            secondary_stiffness,
            secondary_gaps,
            neighbors,
            deleted: BTreeSet::new(),
            vertices,
            vertex_marked,
            vertex_alternatives,
            boundary_corners,
            element_nodes,
            surface,
        })
    }

    /// Returns exposed solid faces with their surviving owner's orientation.
    pub fn exposed_faces(&self) -> impl Iterator<Item = &ElementFace> {
        self.surface.exposed_faces()
    }

    /// Applies the source contact-removal pass scheduled by material zero transitions.
    ///
    /// Fading alone does not schedule this pass. When any element first reaches
    /// zero, all currently fading elements are removed from the contact surface.
    /// A later zero transition still schedules nodal-tag refresh even when that
    /// element lost its contact faces during an earlier pass.
    ///
    /// # Errors
    /// Rejects incomplete/invalid activity, unknown or nonzero transitioned IDs,
    /// and any invalid erosion update without changing contact state.
    pub fn apply_failure_transitions(
        &mut self,
        activity: &BTreeMap<usize, f64>,
        newly_zero: &[usize],
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<ErosionUpdate, String> {
        if activity.len() != self.element_nodes.len()
            || activity.iter().any(|(id, a)| {
                !self.element_nodes.contains_key(id) || !a.is_finite() || !(0. ..=1.).contains(a)
            })
            || newly_zero.iter().any(|id| activity.get(id) != Some(&0.))
        {
            return Err("invalid HA8 contact failure transitions".into());
        }
        if newly_zero.is_empty() {
            return Ok(ErosionUpdate::default());
        }
        let fading: Vec<_> = activity
            .iter()
            .filter(|(_, a)| **a < 1.)
            .map(|(&id, _)| id)
            .collect();
        let mut update = self.erode(&fading, positions)?;
        update.refresh_nodal_tags = true;
        Ok(update)
    }

    /// Returns permanent contact-vertex IDs in a segment's current orientation.
    ///
    /// # Errors
    /// Rejects unknown slots or changed physical connectivity.
    pub fn vertex_ids(&self, index: usize) -> Result<[usize; 4], &'static str> {
        let segment = self
            .segments
            .get(index)
            .ok_or("invalid HA8 contact segment")?;
        let mut result = [0; 4];
        for (k, n) in segment.nodes.iter().enumerate() {
            let old = segment
                .prepared
                .nodes
                .iter()
                .position(|old| old == n)
                .ok_or("changed HA8 contact vertex connectivity")?;
            result[k] = self.vertices.segments[index][old];
        }
        Ok(result)
    }

    /// Refreshes source-precision geometry without rebuilding contact identities.
    ///
    /// Free-boundary corner slots retain their source encounter history. Shared
    /// edge normals average unblended face/subtriangle columns, then normalize
    /// in REAL*4. Ordinary reverse shells use the source's negated/permuted
    /// columns rather than independently recomputing their rounded centroid.
    ///
    /// # Errors
    /// Missing geometry, invalid adjacency or overflow leaves corner history unchanged.
    pub fn refresh_geometry(
        &mut self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<Geometry, &'static str> {
        let mut normals = vec![[[0.; 3]; 4]; self.segments.len()];
        for (i, segment) in self.segments.iter().enumerate() {
            if segment.stiffness <= 0. || segment.prepared.segment_type < 0 {
                continue;
            }
            let mut p = [[0.; 3]; 4];
            for (j, n) in segment.nodes.into_iter().enumerate() {
                p[j] = *positions.get(&n).ok_or("missing HA8 normal coordinate")?;
            }
            // I25NORMP's IS_QUAD branch is shared by solid and shell quads.
            let raw = shell_face_normals(&p)?;
            normals[i] = raw.front;
            if segment.prepared.segment_type > 0 {
                let opposite = segment.prepared.segment_type as usize - 1;
                let reverse = self
                    .segments
                    .get(opposite)
                    .ok_or("missing HA8 reverse shell")?;
                let [a, b, c, d] = segment.nodes;
                if reverse.nodes != [b, a, d, c]
                    || reverse.prepared.segment_type != -(segment.id as i32)
                {
                    return Err("invalid HA8 reverse shell");
                }
                normals[opposite] = raw.reverse;
            }
        }
        let mut faces = Vec::with_capacity(self.segments.len());
        for (i, segment) in self.segments.iter().enumerate() {
            faces.push(BoundaryFace {
                nodes: segment.nodes,
                vertices: self.vertex_ids(i)?,
                active: segment.stiffness > 0.,
                free_edges: self.neighbors[i].map(|n| n.is_none()),
                normals: normals[i],
            });
        }
        let boundary = update_free_boundaries(
            &faces,
            self.vertices.count,
            positions,
            &self.boundary_corners,
        )?;
        let mut edge_normals = boundary.edges.clone();
        for (i, segment) in self.segments.iter().enumerate() {
            if segment.stiffness <= 0. {
                continue;
            }
            for e in 0..4 {
                if let Some((j, f)) = self.neighbors[i][e] {
                    if j >= self.segments.len()
                        || f >= 4
                        || self.segments[j].stiffness <= 0.
                        || self.neighbors[j][f] != Some((i, e))
                    {
                        return Err("invalid HA8 current normal neighbor");
                    }
                    edge_normals[i][e] = shared_edge_bisector(normals[i][e], normals[j][f])?;
                }
            }
        }
        self.boundary_corners = boundary.corners.clone();
        Ok(Geometry {
            faces,
            boundary,
            edge_normals,
        })
    }

    /// Applies scheduled contact removals without renumbering any segment.
    ///
    /// The caller schedules this only when a material point reaches zero;
    /// that source pass removes all currently fading solids from contact.
    /// Newly exposed stiffness is the absolute stored two-owner value, not
    /// a recomputation from the surviving brick's deformed volume.
    ///
    /// # Errors
    /// Unknown IDs, invalid activation geometry or failed adjacency repair
    /// leave the entire proposed topology unchanged.
    pub fn erode(
        &mut self,
        elements: &[usize],
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<ErosionUpdate, String> {
        if elements
            .iter()
            .any(|id| !self.element_nodes.contains_key(id))
        {
            return Err("unknown original HA8 contact element".into());
        }
        let mut deleted = self.deleted.clone();
        deleted.extend(elements.iter().copied());
        let mut update = ErosionUpdate {
            removed: deleted.len() - self.deleted.len(),
            ..Default::default()
        };
        if update.removed == 0 {
            return Ok(update);
        }
        let mut segments = self.segments.clone();
        for segment in &mut segments {
            let Face::Solid(owners) = &segment.face else {
                continue;
            };
            if segment.stiffness == 0. {
                continue;
            }
            let count = owners.iter().filter(|id| !deleted.contains(id)).count();
            if count == 0 {
                segment.stiffness = 0.;
                update.deactivated.push(segment.id);
            } else if count == 1 && segment.stiffness < 0. {
                let associated = *owners.last().ok_or("missing HA8 face owner")?;
                segment.nodes = orient_activated_solid_segment(
                    segment.nodes,
                    &self.element_nodes[&associated],
                    !deleted.contains(&associated),
                    positions,
                )?;
                segment.stiffness = segment.stiffness.abs();
                update.activated.push(segment.id);
            }
        }
        let proposed: Vec<_> = segments
            .iter()
            .map(|s| RepairSegment {
                global_segment: s.id,
                nodes: s.nodes,
                active: s.stiffness > 0.,
                solid: matches!(s.face, Face::Solid(_)),
            })
            .collect();
        let activated: Vec<_> = update.activated.iter().map(|id| id - 1).collect();
        let neighbors = repair_solid_neighbors(&proposed, positions, &self.neighbors, &activated)?;
        let mut surface = self.surface.clone();
        surface.erode(elements)?;
        self.segments = segments;
        self.neighbors = neighbors;
        self.deleted = deleted;
        self.surface = surface;
        Ok(update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_original_vertex_map_and_adjacency_match_compiled_starter_kernels() {
        let model = super::super::model::original().unwrap();
        let topology = Topology::new(&model).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_contact_vertices_reference.json"
        ))
        .unwrap();
        let row = &fixture["records"][0];
        let marked: Vec<bool> = serde_json::from_value(row["internal"].clone()).unwrap();
        assert_eq!(topology.vertex_marked, marked);
        assert_eq!(
            topology.vertices.count,
            row["expected_count"].as_u64().unwrap() as usize
        );
        let vertices: Vec<[usize; 4]> =
            serde_json::from_value(row["expected_vertices"].clone()).unwrap();
        let alternatives: Vec<[Vec<usize>; 4]> =
            serde_json::from_value(row["expected_alternatives"].clone()).unwrap();
        assert_eq!(topology.vertices.segments, vertices);
        assert_eq!(topology.vertex_alternatives, alternatives);
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_contact_neighbors_reference.json"
        ))
        .unwrap();
        let selected: Vec<_> = topology
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        let expected: Vec<[Option<usize>; 4]> =
            serde_json::from_value(fixture["records"][0]["expected_neighbors"].clone()).unwrap();
        assert_eq!(expected.len(), selected.len());
        for (i, row) in expected.iter().enumerate() {
            assert_eq!(
                topology.neighbors[selected[i]].map(|v| v.map(|(j, _)| j)),
                row.map(|j| j.map(|j| selected[j]))
            );
        }
    }

    #[test]
    fn complete_geometry_matches_source_before_and_after_erosion() {
        let model = super::super::model::original().unwrap();
        let mut topology = Topology::new(&model).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_contact_final_edges_reference.json"
        ))
        .unwrap();
        let normals: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_contact_normals_reference.json"
        ))
        .unwrap();
        let normal_map: BTreeMap<_, _> = normals["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| (r["label"].as_str().unwrap(), r))
            .collect();
        let mut compared = 0;
        for row in fixture["records"].as_array().unwrap() {
            let label = row["label"].as_str().unwrap();
            let positions = serde_json::from_value(row["positions"].clone()).unwrap();
            let parts = match label {
                "eroded_middle_warped" => Some(true),
                "all_solids_removed" => Some(false),
                _ => None,
            };
            if let Some(middle) = parts {
                let removed: Vec<_> = model
                    .bricks
                    .iter()
                    .filter(|b| (b.part == 2) == middle)
                    .map(|b| b.id)
                    .collect();
                topology.erode(&removed, &positions).unwrap();
            }
            let previous: Vec<[[f32; 3]; 2]> =
                serde_json::from_value(row["previous_corners"].clone()).unwrap();
            assert_eq!(topology.boundary_corners, previous);
            let geometry = topology.refresh_geometry(&positions).unwrap();
            assert_eq!(topology.vertices.count, 754);
            let counts: Vec<usize> =
                serde_json::from_value(row["expected_counts"].clone()).unwrap();
            let corners: Vec<[[f32; 3]; 2]> =
                serde_json::from_value(row["expected_corners"].clone()).unwrap();
            let edges: Vec<[[f32; 3]; 4]> =
                serde_json::from_value(row["expected_edges"].clone()).unwrap();
            let final_edges: Vec<[[f32; 3]; 4]> =
                serde_json::from_value(row["expected_final_edges"].clone()).unwrap();
            assert_eq!(geometry.boundary.counts, counts, "{label} counts");
            assert_eq!(geometry.boundary.corners, corners, "{label} corner slots");
            assert_eq!(geometry.boundary.edges, edges, "{label} boundary edges");
            assert_eq!(geometry.edge_normals, final_edges, "{label} averaged edges");
            for (i, face) in geometry.faces.iter().enumerate() {
                let key = format!("{label}:{i}");
                if let Some(reference) = normal_map.get(key.as_str()) {
                    let front: [[f32; 3]; 4] =
                        serde_json::from_value(reference["front"].clone()).unwrap();
                    assert_eq!(face.normals, front, "{key} raw source normals");
                    if topology.segments[i].prepared.segment_type > 0 {
                        let reverse: [[f32; 3]; 4] =
                            serde_json::from_value(reference["reverse"].clone()).unwrap();
                        let opposite = topology.segments[i].prepared.segment_type as usize - 1;
                        assert_eq!(geometry.faces[opposite].normals, reverse);
                    }
                    compared += 1;
                } else if !face.active {
                    assert_eq!(face.normals, [[0.; 3]; 4]);
                }
            }
        }
        assert_eq!(compared, 1264);
        let before = topology.boundary_corners.clone();
        assert!(topology.refresh_geometry(&BTreeMap::new()).is_err());
        assert_eq!(topology.boundary_corners, before);
    }

    #[test]
    fn original_starter_prefix_and_all_reverse_obstacle_sides_keep_exact_ids() {
        let model = super::super::model::original().unwrap();
        let topology = Topology::new(&model).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_starter_segments_reference.json"
        ))
        .unwrap();
        let expected = fixture["interfaces"]["1"].as_array().unwrap();
        assert_eq!(expected.len(), 622);
        assert_eq!(topology.segments.len(), 802);
        for (i, (segment, expected)) in topology.segments.iter().zip(expected).enumerate() {
            let expected: [usize; 4] = serde_json::from_value(expected.clone()).unwrap();
            assert_eq!(segment.id, i + 1);
            assert_eq!(
                segment.nodes, expected,
                "source starter segment{}",
                segment.id
            );
            assert_eq!(segment.prepared.nodes, expected);
        }
        assert_eq!(topology.secondary_stiffness.len(), 408);
        assert!(!topology.secondary_stiffness.contains_key(&model.master));
        assert_eq!(topology.secondary_gaps.len(), 408);
        assert!(
            topology
                .secondary_stiffness
                .values()
                .all(|k| k.is_finite() && *k > 0.)
        );
        assert_eq!(
            topology
                .segments
                .iter()
                .filter(|s| matches!(s.face, Face::Solid(_)) && s.stiffness > 0.)
                .count(),
            164
        );
        assert_eq!(
            topology
                .segments
                .iter()
                .filter(|s| s.stiffness < 0.)
                .count(),
            278
        );
        assert_eq!(topology.exposed_faces().count(), 164);
        assert_eq!(model.shells.len(), 180);
        assert!(model.shells.iter().all(|s| s.area > 0.));
        for segment in &topology.segments {
            match &segment.face {
                Face::Solid(_) => {
                    assert_eq!(segment.gap.nodal, [0.; 4]);
                    assert_eq!(segment.gap.sorting, 0.);
                }
                Face::Shell(_) => {
                    assert_eq!(segment.stiffness, 315.);
                    assert_eq!(segment.gap.nodal, [0.75; 4]);
                    if segment.prepared.segment_type > 0 {
                        let opposite =
                            &topology.segments[segment.prepared.segment_type as usize - 1];
                        let [a, b, c, d] = segment.nodes;
                        assert_eq!(opposite.nodes, [b, a, d, c]);
                        assert_eq!(opposite.prepared.segment_type, -(segment.id as i32));
                        assert_eq!(opposite.face, segment.face);
                    }
                }
            }
        }
        for (i, row) in topology.neighbors.iter().enumerate() {
            for (edge, link) in row.iter().enumerate() {
                if let Some((j, e)) = *link {
                    assert_eq!(topology.neighbors[j][e], Some((i, edge)));
                    assert!(
                        topology.segments[i].stiffness > 0. && topology.segments[j].stiffness > 0.
                    );
                }
            }
        }
    }

    #[test]
    fn original_middle_layer_erosion_preserves_slots_and_stored_stiffness() {
        let model = super::super::model::original().unwrap();
        let mut topology = Topology::new(&model).unwrap();
        let original = topology.segments.clone();
        let middle: Vec<_> = model
            .bricks
            .iter()
            .filter(|b| b.part == 2)
            .map(|b| b.id)
            .collect();
        // Changed geometry must not revalue the reference contact stiffness.
        let positions = model
            .positions
            .iter()
            .map(|(&n, p)| (n, p.map(|x| 2. * x + 7.)))
            .collect();
        let update = topology.erode(&middle, &positions).unwrap();
        assert_eq!(update.removed, 40);
        assert!(!update.activated.is_empty());
        assert!(!update.deactivated.is_empty());
        assert_eq!(topology.exposed_faces().count(), 216);
        assert_eq!(topology.segments.len(), original.len());
        let exposed: BTreeSet<_> = topology
            .exposed_faces()
            .map(|f| key(f.nodes.clone().try_into().unwrap()))
            .collect();
        let active: BTreeSet<_> = topology
            .segments
            .iter()
            .filter(|s| matches!(s.face, Face::Solid(_)) && s.stiffness > 0.)
            .map(|s| key(s.nodes))
            .collect();
        assert_eq!(exposed, active);
        for (old, new) in original.iter().zip(&topology.segments) {
            assert_eq!(old.id, new.id);
            assert_eq!(old.prepared, new.prepared);
            if new.stiffness != 0. {
                assert_eq!(old.stiffness.abs(), new.stiffness.abs());
            }
            if matches!(new.face, Face::Shell(_)) {
                assert_eq!(old.nodes, new.nodes);
            }
        }
        assert_eq!(topology.erode(&middle, &positions).unwrap().removed, 0);
        let outer: Vec<_> = model
            .bricks
            .iter()
            .filter(|b| b.part != 2)
            .map(|b| b.id)
            .collect();
        topology.erode(&outer, &positions).unwrap();
        assert_eq!(topology.exposed_faces().count(), 0);
        assert_eq!(
            topology
                .segments
                .iter()
                .filter(|s| s.stiffness > 0.)
                .count(),
            360
        );
    }

    #[test]
    fn invalid_erosion_cannot_commit_topology_or_neighbor_changes() {
        let model = super::super::model::original().unwrap();
        let mut topology = Topology::new(&model).unwrap();
        let before: Vec<_> = topology
            .segments
            .iter()
            .map(|s| (s.id, s.nodes, s.stiffness))
            .collect();
        let neighbors = topology.neighbors.clone();
        assert!(
            topology
                .erode(&[model.bricks[0].id, usize::MAX], &model.positions)
                .is_err()
        );
        let middle: Vec<_> = model
            .bricks
            .iter()
            .filter(|b| b.part == 2)
            .map(|b| b.id)
            .collect();
        assert!(topology.erode(&middle, &BTreeMap::new()).is_err());
        assert_eq!(
            before,
            topology
                .segments
                .iter()
                .map(|s| (s.id, s.nodes, s.stiffness))
                .collect::<Vec<_>>()
        );
        assert_eq!(neighbors, topology.neighbors);
        assert!(topology.deleted.is_empty());
        assert_eq!(topology.exposed_faces().count(), 164);
    }
}
