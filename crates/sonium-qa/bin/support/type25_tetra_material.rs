//! Original TYPE25 tetrahedral constitutive assembly; contact and motion remain separate.

// Rust guideline compliant 2026-02-21
use serde::Deserialize;
use sonium_fem::physics::solid::{
    contact::{
        eroding_surface::{ElementFace, ErodingSurface},
        type25_gap::{MainGapSegment, initial_main_gaps, initial_shell_solid_secondary_gaps},
        type25_membership::{SurfaceMembership, cross_surface_pair},
        type25_neighbor_repair::{EdgeNeighbor, RepairSegment, repair_solid_neighbors},
        type25_neighbors::initial_segment_neighbors,
        type25_segments::{
            PreparedSegment, SurfaceSegment, orient_activated_solid_segment, prepare_segments,
            tetrahedron_surface_faces,
        },
        type25_stiffness::{NodalContributions, SolidOwner, solid_face_stiffness},
    },
    fracture::{
        ductile::JohnsonCookDamage,
        johnson_explicit::{JohnsonExplicitFailure, JohnsonFailureState},
    },
    nonlinear_solid::{
        Tet4Geom, tet_explicit_kinematics::tet4_large_strain_kinematics,
        tet_volume_smoothing::TetVolumeSmoothing,
    },
    plasticity::law2_solid::ExplicitLaw2Solid,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
struct Element {
    id: usize,
    part: usize,
    kind: String,
    nodes: Vec<usize>,
    positive_orientation_nodes: Option<[usize; 4]>,
}
#[derive(Debug, Deserialize)]
struct Model {
    nodes: BTreeMap<usize, [f64; 3]>,
    elements: Vec<Element>,
    prescribed_master: usize,
    rigid_slave_nodes: Vec<usize>,
}

/// Original rigid translation, with the source's default mass-centered master.
#[derive(Debug)]
pub struct PrescribedTranslation {
    pub master: usize,
    pub slaves: Vec<usize>,
    pub center: [f64; 3],
    pub mass: f64,
}

/// Exposed solid contact face with a stable native slot and reference stiffness.
#[derive(Debug)]
pub struct SolidContactFace {
    /// Native connectivity-sorted slot, not a verified starter segment ID.
    pub slot: usize,
    pub element: usize,
    pub nodes: [usize; 3],
    pub stiffness: f64,
}

/// Physical face identity; each interface assigns its own ordered segment IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContactFace {
    SolidSlot(usize),
    ShellElement(usize),
}

/// An ordered original segment linked to its physical face.
#[derive(Debug)]
pub struct ContactSegment {
    /// One-based interface segment ID, retained through erosion.
    pub global_segment: usize,
    pub face: ContactFace,
    pub prepared: PreparedSegment,
    /// Current orientation, changed once when an internal solid face activates.
    pub nodes: [usize; 4],
    /// Negative internal, positive active, or zero deleted; reference magnitude persists.
    pub stiffness: f64,
}

/// Segment events for subsequent retained-impact cleanup and geometry refresh.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ContactErosionUpdate {
    pub removed_elements: usize,
    /// (Interface ID, one-based segment ID).
    pub activated: Vec<(usize, usize)>,
    pub deactivated: Vec<(usize, usize)>,
}

/// Original interface membership, independent of geometric impact admission.
#[derive(Debug)]
pub struct ContactMembership {
    pub id: usize,
    pub secondary: BTreeMap<usize, SurfaceMembership>,
    pub main: BTreeMap<ContactFace, SurfaceMembership>,
    pub secondary_gaps: BTreeMap<usize, f64>,
    pub segments: Vec<ContactSegment>,
    /// Solid and shell adjacency in full segment-index/source-edge slots.
    pub segment_neighbors: Vec<[EdgeNeighbor; 4]>,
    /// Starter contact identities persist through activation and orientation changes.
    pub contact_vertices: sonium_fem::physics::solid::contact::type25_vertices::ContactVertices,
    contact_vertex_nodes: Vec<[usize; 4]>,
    pub boundary_corners: Vec<[[f32; 3]; 2]>,
    cross_only: bool,
}

/// Shell-local contact vertex table with full segment indices for scatter.
#[derive(Debug)]
pub struct ShellContactVertices {
    pub segment_indices: Vec<usize>,
    pub vertices: sonium_fem::physics::solid::contact::type25_vertices::ContactVertices,
}

/// Original shell contact vertices and their free-boundary geometry.
#[derive(Debug)]
pub struct ShellBoundaryGeometry {
    pub mapping: ShellContactVertices,
    pub boundaries: sonium_fem::physics::solid::contact::type25_boundaries::FreeBoundaryNormals,
}

impl ContactMembership {
    fn initialize_contact_vertices(
        &mut self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<(), &'static str> {
        use sonium_fem::physics::solid::contact::type25_vertices::{
            contact_vertices, solid_vertex_alternatives,
        };
        let faces: Vec<_> = self.segments.iter().map(|s| s.nodes).collect();
        let solid: Vec<_> = self
            .segments
            .iter()
            .map(|s| matches!(s.face, ContactFace::SolidSlot(_)))
            .collect();
        let mut linked: Vec<_> = self.segments.iter().map(|s| s.stiffness < 0.).collect();
        let active: Vec<_> = self
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        let exposed: Vec<_> = active.iter().map(|&i| faces[i]).collect();
        let topology =
            sonium_fem::physics::solid::contact::type25_neighbors::initial_segment_topology(
                &exposed, positions,
            )?;
        for (&i, multiple) in active.iter().zip(topology.multiple_neighbors) {
            linked[i] |= solid[i] && multiple;
        }
        let alternatives =
            solid_vertex_alternatives(&faces, &solid, &linked, &self.segment_neighbors)?;
        self.contact_vertices = contact_vertices(&faces, &self.segment_neighbors, &alternatives)?;
        self.contact_vertex_nodes = faces;
        self.boundary_corners = vec![[[0.; 3]; 2]; self.contact_vertices.count];
        Ok(())
    }

    /// Returns persistent contact identities in a segment's current orientation.
    pub fn contact_vertex_ids(&self, index: usize) -> Result<[usize; 4], &'static str> {
        let segment = self
            .segments
            .get(index)
            .ok_or("invalid contact vertex segment")?;
        let original = self
            .contact_vertex_nodes
            .get(index)
            .ok_or("missing reference vertex nodes")?;
        let ids = self
            .contact_vertices
            .segments
            .get(index)
            .ok_or("missing reference contact vertices")?;
        let mut mapped = [0; 4];
        for (k, &node) in segment.nodes.iter().enumerate() {
            let old = original
                .iter()
                .position(|&n| n == node)
                .ok_or("changed contact vertex connectivity")?;
            mapped[k] = ids[old];
        }
        Ok(mapped)
    }

    /// Builds current full-interface inputs before free-boundary and shared-edge averaging.
    pub fn boundary_faces(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<
        Vec<sonium_fem::physics::solid::contact::type25_boundaries::BoundaryFace>,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::{
            type25_boundaries::BoundaryFace, type25_normals::triangle_normal,
        };
        let mut normals = self.shell_normals(positions)?;
        let mut faces = Vec::with_capacity(self.segments.len());
        for (i, segment) in self.segments.iter().enumerate() {
            if matches!(segment.face, ContactFace::SolidSlot(_)) && segment.stiffness > 0. {
                let mut points = [[0.; 3]; 3];
                for k in 0..3 {
                    points[k] = *positions
                        .get(&segment.nodes[k])
                        .ok_or("missing solid boundary node")?;
                }
                let normal = triangle_normal(points)?;
                normals[i] = [normal, normal, [0.; 3], normal];
            }
            faces.push(BoundaryFace {
                nodes: segment.nodes,
                vertices: self.contact_vertex_ids(i)?,
                active: segment.stiffness > 0.,
                free_edges: self.segment_neighbors[i].map(|n| n.is_none()),
                normals: normals[i],
            });
        }
        Ok(faces)
    }

    /// Recomputes full-interface boundary geometry from the preceding cycle's slots.
    pub fn boundary_snapshot(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_boundaries::FreeBoundaryNormals,
        &'static str,
    > {
        sonium_fem::physics::solid::contact::type25_boundaries::update_free_boundaries(
            &self.boundary_faces(positions)?,
            self.contact_vertices.count,
            positions,
            &self.boundary_corners,
        )
    }

    /// Assembles the original shell free-boundary corner slots in shell-local vertex order.
    pub fn shell_boundaries(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<ShellBoundaryGeometry, &'static str> {
        use sonium_fem::physics::solid::contact::type25_boundaries::{
            BoundaryFace, assemble_free_boundaries,
        };
        let mapping = self.shell_contact_vertices()?;
        let normals = self.shell_normals(positions)?;
        let faces: Vec<_> = mapping
            .segment_indices
            .iter()
            .enumerate()
            .map(|(j, &i)| BoundaryFace {
                nodes: self.segments[i].nodes,
                vertices: mapping.vertices.segments[j],
                active: self.segments[i].stiffness > 0.,
                free_edges: self.segment_neighbors[i].map(|n| n.is_none()),
                normals: normals[i],
            })
            .collect();
        let boundaries = assemble_free_boundaries(&faces, mapping.vertices.count, positions)?;
        Ok(ShellBoundaryGeometry {
            mapping,
            boundaries,
        })
    }

    /// Maps shell contact vertices separately from the retained eroding-solid topology.
    pub fn shell_contact_vertices(&self) -> Result<ShellContactVertices, &'static str> {
        use sonium_fem::physics::solid::contact::type25_vertices::contact_vertices;
        let segment_indices: Vec<_> = self
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.prepared.segment_type != 0 && s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        let local: BTreeMap<_, _> = segment_indices
            .iter()
            .enumerate()
            .map(|(j, &i)| (i, j))
            .collect();
        let faces: Vec<_> = segment_indices
            .iter()
            .map(|&i| self.segments[i].nodes)
            .collect();
        let mut neighbors = vec![[None; 4]; faces.len()];
        for (j, &i) in segment_indices.iter().enumerate() {
            for e in 0..4 {
                if let Some((other, f)) = self.segment_neighbors[i][e] {
                    neighbors[j][e] = Some((
                        *local
                            .get(&other)
                            .ok_or("shell contact vertex links to non-shell segment")?,
                        f,
                    ));
                }
            }
        }
        let alternatives: Vec<_> = faces
            .iter()
            .map(|_| std::array::from_fn(|_| Vec::new()))
            .collect();
        let vertices = contact_vertices(&faces, &neighbors, &alternatives)?;
        Ok(ShellContactVertices {
            segment_indices,
            vertices,
        })
    }

    /// Returns shell edge normals after free-boundary conversion and neighbor averaging.
    /// Vertex corner slots are not assembled by this method.
    pub fn shell_edge_normals(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<Vec<[[f32; 3]; 4]>, &'static str> {
        use sonium_fem::physics::solid::contact::type25_normals::{
            free_edge_normal, shared_edge_bisector,
        };
        let face = self.shell_normals(positions)?;
        let mut result = face.clone();
        for (i, segment) in self.segments.iter().enumerate() {
            if segment.prepared.segment_type == 0 || segment.stiffness <= 0. {
                continue;
            }
            for e in 0..4 {
                if e == 2 && segment.nodes[2] == segment.nodes[3] {
                    continue;
                }
                result[i][e] = if let Some((j, f)) = self.segment_neighbors[i][e] {
                    if j >= self.segments.len()
                        || f >= 4
                        || self.segments[j].prepared.segment_type == 0
                        || self.segments[j].stiffness <= 0.
                        || self.segment_neighbors[j][f] != Some((i, e))
                    {
                        return Err("invalid or unsupported TYPE25 shell normal neighbor");
                    }
                    shared_edge_bisector(face[i][e], face[j][f])?
                } else {
                    free_edge_normal(
                        [
                            *positions
                                .get(&segment.nodes[e])
                                .ok_or("missing shell edge endpoint")?,
                            *positions
                                .get(&segment.nodes[(e + 1) % 4])
                                .ok_or("missing shell edge endpoint")?,
                        ],
                        face[i][e],
                    )?
                };
            }
        }
        Ok(result)
    }

    /// Returns unaveraged shell columns in full segment order; solid slots are zero.
    pub fn shell_normals(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<Vec<[[f32; 3]; 4]>, &'static str> {
        use sonium_fem::physics::solid::contact::type25_normals::shell_face_normals;
        let mut result = vec![[[0.; 3]; 4]; self.segments.len()];
        for (i, segment) in self.segments.iter().enumerate() {
            if segment.prepared.segment_type <= 0 || segment.stiffness <= 0. {
                continue;
            }
            let opposite = segment.prepared.segment_type as usize - 1;
            let reverse = self
                .segments
                .get(opposite)
                .ok_or("missing reverse TYPE25 shell")?;
            let n = segment.nodes;
            if reverse.prepared.segment_type != -((i + 1) as i32)
                || reverse.nodes != [n[1], n[0], n[3], n[2]]
                || reverse.stiffness <= 0.
            {
                return Err("invalid reverse TYPE25 shell");
            }
            let mut points = [[0.; 3]; 4];
            for j in 0..4 {
                points[j] = *positions
                    .get(&n[j])
                    .ok_or("missing TYPE25 shell normal node")?;
            }
            let count = if n[2] == n[3] { 3 } else { 4 };
            let normals = shell_face_normals(&points[..count])?;
            result[i] = normals.front;
            result[opposite] = normals.reverse;
        }
        Ok(result)
    }

    /// Refreshes current solid geometry after adjacency repair; shell geometry is separate.
    pub fn solid_normals(
        &self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<
        Vec<Option<sonium_fem::physics::solid::contact::type25_normals::SolidTriangleNormals>>,
        &'static str,
    > {
        let segments: Vec<_> = self
            .segments
            .iter()
            .map(|s| RepairSegment {
                global_segment: s.global_segment,
                nodes: s.nodes,
                active: s.stiffness > 0.,
                solid: matches!(s.face, ContactFace::SolidSlot(_)),
            })
            .collect();
        sonium_fem::physics::solid::contact::type25_normals::refresh_solid_triangle_normals(
            &segments,
            positions,
            &self.segment_neighbors,
        )
    }

    fn initialize_segment_neighbors(
        segments: &[ContactSegment],
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<Vec<[EdgeNeighbor; 4]>, String> {
        let selected: Vec<_> = segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        let faces: Vec<_> = selected.iter().map(|&i| segments[i].nodes).collect();
        let initial = initial_segment_neighbors(&faces, positions)?;
        let mut neighbors = vec![[None; 4]; segments.len()];
        for (i, links) in initial.iter().enumerate() {
            for (e, &link) in links.iter().enumerate() {
                if let Some((j, f)) = link {
                    neighbors[selected[i]][e] = Some((selected[j], f));
                }
            }
        }
        Ok(neighbors)
    }

    /// Checks membership only; retained internal faces still require activity filtering.
    pub fn permits(&self, secondary: usize, main: ContactFace) -> bool {
        let (Some(&node), Some(&face)) = (self.secondary.get(&secondary), self.main.get(&main))
        else {
            return false;
        };
        !self.cross_only || cross_surface_pair(face, node)
    }
}

/// Reference inputs for one original fixed shell obstacle.
#[derive(Debug)]
pub struct FixedShellFace {
    pub id: usize,
    pub nodes: [usize; 4],
    pub area: f64,
    /// Geometric half-thickness, before free-edge secondary gap exclusions.
    pub half_thickness: f64,
    pub main_nodal_gaps: [f64; 4],
    pub stiffness: f64,
}

/// Original part-5 obstacles; all their translations and rotations are fixed.
#[derive(Debug)]
pub struct FixedShellObstacles {
    pub faces: Vec<FixedShellFace>,
    pub nodal_mass: BTreeMap<usize, f64>,
    pub nodal_stiffness: BTreeMap<usize, f64>,
}

impl FixedShellObstacles {
    fn original(model: &Model) -> Result<Self, String> {
        // Original MAT/4 and PROP/SHELL/4. Source CINMAS uses rho*t*A/4
        // per node and E*t per incident shell; ASSTIFI averages the latter.
        let (density, thickness, young) = (7.9e-6, 1.5, 210.);
        let mut faces = Vec::new();
        let mut nodal_mass = BTreeMap::new();
        let mut contributions: BTreeMap<usize, NodalContributions> = BTreeMap::new();
        for element in model.elements.iter().filter(|e| e.kind == "SHELL") {
            if element.part != 5 {
                return Err("unexpected original TYPE25 shell part".into());
            }
            let nodes: [usize; 4] = element
                .nodes
                .clone()
                .try_into()
                .map_err(|_| "original TYPE25 obstacle must be a quadrilateral")?;
            let vertices = nodes.map(|node| model.nodes[&node]);
            let a: [f64; 3] = std::array::from_fn(|d| vertices[2][d] - vertices[0][d]);
            let b: [f64; 3] = std::array::from_fn(|d| vertices[3][d] - vertices[1][d]);
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let norm = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
            let area = norm * 0.5;
            if !area.is_finite() || area <= 0. {
                return Err("invalid original TYPE25 shell area".into());
            }
            // These original obstacles are planar. Do not silently use this
            // reference-area formula as a warped-shell formulation.
            let plane_error = (0..3)
                .map(|d| (vertices[1][d] - vertices[0][d]) * cross[d])
                .sum::<f64>()
                .abs()
                / norm;
            if plane_error > 1e-10 {
                return Err("original TYPE25 fixed shell is no longer planar".into());
            }
            let stiffness = young * thickness;
            for node in nodes {
                *nodal_mass.entry(node).or_insert(0.) += density * thickness * area * 0.25;
                let contribution = contributions.entry(node).or_default();
                contribution.shell_count += 1;
                contribution.shell_modulus_thickness += stiffness;
            }
            faces.push(FixedShellFace {
                id: element.id,
                nodes,
                area,
                half_thickness: thickness * 0.5,
                main_nodal_gaps: [0.; 4],
                stiffness,
            });
        }
        if faces.len() != 180 || nodal_mass.len() != 188 {
            return Err("original TYPE25 fixed-shell scope changed".into());
        }
        let shell_half_thickness = nodal_mass
            .keys()
            .map(|&node| (node, thickness * 0.5))
            .collect();
        let segments: Vec<_> = faces
            .iter()
            .map(|face| MainGapSegment {
                nodes: face.nodes,
                solid: false,
            })
            .collect();
        let gaps = initial_main_gaps(&shell_half_thickness, &segments, 1., 1e30)?;
        for (face, gap) in faces.iter_mut().zip(gaps) {
            face.main_nodal_gaps = gap.nodal;
        }
        Ok(Self {
            faces,
            nodal_mass,
            nodal_stiffness: contributions
                .into_iter()
                .map(|(node, contribution)| contribution.stiffness().map(|k| (node, k)))
                .collect::<Result<_, _>>()?,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct PointState {
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub failure: JohnsonFailureState,
    pub internal_work: f64,
    pub bulk_pressure: f64,
    pub viscous_work: f64,
    compression: f64,
    previous_volume: f64,
}

#[derive(Debug)]
pub struct TetraMaterialAssembly {
    pub position: BTreeMap<usize, [f64; 3]>,
    pub velocity: BTreeMap<usize, [f64; 3]>,
    pub mass: BTreeMap<usize, f64>,
    /// Reference stiffness for the 220 solid nodes; fixed shell nodes are separate.
    pub solid_contact_stiffness: BTreeMap<usize, f64>,
    /// All reference faces, including negative-stiffness internal faces.
    pub solid_face_slots: BTreeMap<[usize; 3], (usize, f64)>,
    pub contact_interfaces: [ContactMembership; 2],
    pub last_contact_erosion: ContactErosionUpdate,
    pub fixed_shells: FixedShellObstacles,
    pub prescribed_translation: PrescribedTranslation,
    constrained_reference: BTreeMap<usize, [f64; 3]>,
    solid_face_elements: Vec<Vec<usize>>,
    deleted_elements: BTreeSet<usize>,
    /// Positive-to-zero material deletion schedules the next nodal-tag pass.
    pending_nodal_tags: bool,
    pub states: Vec<PointState>,
    pub surface: ErodingSurface,
    connectivity: Vec<[usize; 4]>,
    rigid_elements: Vec<bool>,
    ids: Vec<usize>,
    reference_volume: Vec<f64>,
    smoothing: TetVolumeSmoothing,
    failure: JohnsonExplicitFailure,
}

/// Resolved original-shell sample; impact search supplies the subtriangle and coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellSample {
    pub interface_id: usize,
    pub global_segment: usize,
    pub secondary_node: usize,
    pub subtriangle: usize,
    pub projected_coordinates: [f64; 2],
    pub maximum_gap: f64,
}

/// One retained-path within-face projection and its original shell geometry.
#[derive(Debug)]
pub struct ProjectedShellGeometry {
    pub subtriangle: usize,
    pub projection: sonium_fem::physics::solid::contact::type25_projection::TriangleProjection,
    pub geometry: sonium_fem::physics::solid::contact::type25_quad_geometry::QuadGeometry,
}

/// New-impact search request for a secondary already eligible this cycle.
#[derive(Debug, Clone, Copy)]
pub struct NewImpactQuery {
    pub interface_id: usize,
    pub secondary_node: usize,
    pub maximum_gap: f64,
    pub previous_dt: f64,
    pub negative_contact_status: bool,
}

/// Retained search request after the previous owner survived deletion cleanup.
#[derive(Debug, Clone, Copy)]
pub struct RetainedQuery {
    pub interface_id: usize,
    pub secondary_node: usize,
    pub maximum_gap: f64,
    pub retained: sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate,
    /// Frozen source ISLIDE identities, not physical mesh node IDs.
    pub previous_vertices: [Option<usize>; 4],
}

/// Selected handle and optional replacement geometry from the sliding search.
#[derive(Debug, Clone, Copy)]
pub struct RetainedOwner {
    pub selected: sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate,
    /// Absent when no candidate passes the strict frozen-distance cutoff.
    pub replacement:
        Option<sonium_fem::physics::solid::contact::type25_retained::RetainedCandidate>,
}

/// A selected owner in its own face orientation, ready for force geometry.
#[derive(Debug, Clone, Copy)]
pub struct SelectedContact {
    pub sample: ShellSample,
    pub impact: sonium_fem::physics::solid::contact::type25_normal::ImpactKind,
}

/// Original contact-kernel time inputs; cycle rollover is performed by the caller.
#[derive(Debug, Clone, Copy)]
pub struct ContactStep {
    pub dt: f64,
    pub velocity_dt: f64,
    pub startup: bool,
}

/// Balanced physical nodal forces and source energy/work diagnostics.
#[derive(Debug, Default)]
pub struct ContactForces {
    pub nodal: BTreeMap<usize, [f64; 3]>,
    pub pairs: Vec<sonium_fem::physics::solid::contact::type25_pair::PairResponse>,
    pub elastic_energy: f64,
    pub normal_dissipation_rate: f64,
    pub normal_source_work: f64,
    pub friction_source_work: f64,
}

/// Discrete momentum and kinetic-energy balance for the original motion constraints.
#[derive(Debug, Default)]
pub struct MotionBalance {
    /// Applied impulse needed to impose fixed-shell and prescribed rigid motion.
    pub constraint_impulses: BTreeMap<usize, [f64; 3]>,
    pub kinetic_before: f64,
    pub kinetic_after: f64,
    /// Force impulse dotted with the mean pre/post-update velocity.
    pub force_work: f64,
    /// Constraint impulse dotted with the mean pre/post-update velocity.
    /// This discrete balance is not yet mapped to the external work output.
    pub constraint_work: f64,
}

/// Local active-secondary ownership and histories between contact cycles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContactCycleState {
    pub owners: BTreeMap<(usize, usize), ShellSample>,
    pub histories: BTreeMap<
        (usize, usize),
        sonium_fem::physics::solid::contact::type25_pair::SecondaryHistory,
    >,
    /// Starter-only ICONT_I<0 flags; callers must initialize these from starter geometry.
    pub negative_initial_contacts: BTreeSet<(usize, usize)>,
    /// Secondaries finalized as shooting nodes before contact search (STFNS=0).
    pub shooting_secondaries: BTreeSet<(usize, usize)>,
}

/// Selected starter geometry before INACTI=5 initial-overlap finalization.
#[derive(Debug, Clone, Copy)]
pub struct StarterContact {
    pub sample: ShellSample,
    pub penetration_offset: f64,
}

/// One active local secondary requested for the cycle.
#[derive(Debug, Clone, Copy)]
pub struct ContactCycleQuery {
    pub interface_id: usize,
    pub secondary_node: usize,
    pub maximum_gap: f64,
}

/// Search/force results and explicit ownership transitions for one cycle.
#[derive(Debug)]
pub struct ContactCycleOutput {
    pub forces: ContactForces,
    pub selected: Vec<SelectedContact>,
    pub deleted: Vec<(usize, usize)>,
    pub released: Vec<(usize, usize)>,
}

struct ContactGeometrySnapshot {
    solid: Vec<Option<sonium_fem::physics::solid::contact::type25_normals::SolidTriangleNormals>>,
    shell: Vec<[[f32; 3]; 4]>,
    boundaries: sonium_fem::physics::solid::contact::type25_boundaries::FreeBoundaryNormals,
    vertices: Vec<[usize; 4]>,
}

/// Coupled original tetra evolution with caller-selected displacement timesteps.
///
/// This diagnostic runner has no automatic stability control or full-time
/// parity validation. It must not be used to promote a full parity gate.
#[derive(Debug)]
pub struct OriginalTetraTransient {
    pub assembly: TetraMaterialAssembly,
    pub contact: ContactCycleState,
    pub time: f64,
    previous_dt: f64,
    previous_velocity_dt: f64,
    external_work: f64,
    pending_external_work: f64,
    contact_friction_work: f64,
    contact_damping_work: f64,
    queries: Vec<ContactCycleQuery>,
    failed: bool,
}

/// Coupled step diagnostics with explicitly phased source energy fields.
#[derive(Debug)]
pub struct TransientStep {
    /// Material/contact evaluation time, preceding the returned motion state.
    pub force_time: f64,
    /// ECRIT kinetic energy using velocities centered at `force_time`.
    pub force_time_kinetic: f64,
    /// FIXVEL accumulated prescribed-motion work at `force_time`.
    pub force_time_external_work: f64,
    /// Accumulated signed source friction work at `force_time`.
    pub contact_friction_work: f64,
    /// Accumulated signed source viscous work at `force_time`.
    pub contact_damping_work: f64,
    pub motion: MotionBalance,
    pub contact: ContactCycleOutput,
    pub internal_work: f64,
}

impl OriginalTetraTransient {
    /// Loads the unchanged original mesh with its verified empty startup contacts.
    pub fn new() -> Result<Self, String> {
        let assembly = TetraMaterialAssembly::original()?;
        let contact = assembly.initialize_original_contact_state()?;
        let queries = assembly
            .contact_interfaces
            .iter()
            .flat_map(|interface| {
                interface
                    .secondary
                    .keys()
                    .map(|&secondary_node| ContactCycleQuery {
                        interface_id: interface.id,
                        secondary_node,
                        // I25BUC_VOX1 initializes original unrestricted GAPMAX to EP30.
                        maximum_gap: 1e30,
                    })
            })
            .collect();
        Ok(Self {
            assembly,
            contact,
            time: 0.,
            previous_dt: 0.,
            previous_velocity_dt: 0.,
            external_work: 0.,
            pending_external_work: 0.,
            contact_friction_work: 0.,
            contact_damping_work: 0.,
            queries,
            failed: false,
        })
    }

    /// Advances contact, material forces, and constrained motion in source order.
    ///
    /// The initial undeformed zero-velocity material state has zero force and
    /// requires no constitutive increment. Contact starts empty at rest. Later
    /// forces use the completed displacement interval and preceding DT12, then
    /// motion uses half the sum of the old and new displacement intervals.
    ///
    /// # Errors
    /// Invalid timesteps fail before evolution. An evolution failure poisons
    /// the runner because constitutive histories may already have changed.
    pub fn step(&mut self, dt: f64) -> Result<TransientStep, String> {
        if self.failed {
            return Err("cannot resume failed original tetra evolution".into());
        }
        let next_time = self.time + dt;
        // Bound only accumulated clock roundoff, always below a quarter step.
        // Snap the final timestamp without changing the displacement interval.
        let end_tolerance = (8. * f64::EPSILON * 5. * (5. / dt).ceil())
            .max(1e-12)
            .min(dt / 4.);
        if !dt.is_finite()
            || dt <= 0.
            || !next_time.is_finite()
            || next_time <= self.time
            || next_time > 5. + end_tolerance
        {
            return Err("invalid original tetra displacement interval".into());
        }
        let next_time = if (next_time - 5.).abs() <= end_tolerance {
            5.
        } else {
            next_time
        };
        let result = self.step_inner(dt, next_time);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn step_inner(&mut self, dt: f64, next_time: f64) -> Result<TransientStep, String> {
        let startup = self.previous_dt == 0.;
        let contact = self.assembly.contact_cycle(
            &self.queries,
            ContactStep {
                // The positive startup placeholder is unused by verified empty
                // startup contacts; material likewise receives no fictitious strain.
                dt: if startup { dt } else { self.previous_dt },
                velocity_dt: self.previous_velocity_dt,
                startup,
            },
            self.previous_dt,
            &mut self.contact,
        )?;
        let mut forces = if startup {
            BTreeMap::new()
        } else {
            self.assembly.assemble(self.previous_dt, self.time)?
        };
        let contact_friction_work =
            self.contact_friction_work + contact.forces.friction_source_work;
        let contact_damping_work = self.contact_damping_work + contact.forces.normal_source_work;
        if !contact_friction_work.is_finite() || !contact_damping_work.is_finite() {
            return Err("nonfinite original tetra contact work".into());
        }
        for (&node, force) in &contact.forces.nodal {
            let total = forces.entry(node).or_insert([0.; 3]);
            for d in 0..3 {
                total[d] += force[d];
            }
        }
        let velocity_dt = 0.5 * (self.previous_dt + dt);
        let force_time_kinetic = self
            .assembly
            .kinetic_at_force_time(&forces, self.previous_dt)?;
        let motion = self
            .assembly
            .advance_original_motion(&forces, dt, velocity_dt, next_time)?;
        // FIXVEL: DW = m*(v_new+v_old)*(a_imposed-a_free)/4,
        // WFEXT += previous carry + DT1*DW; carry = DT2*DW.
        // Here only constant rigid translation does constraint work; stationary
        // constraints contribute zero. The discrete impulse work is 2*DT12*DW.
        let work_rate = motion.constraint_work / (self.previous_dt + dt);
        let force_time_external_work =
            self.external_work + self.pending_external_work + self.previous_dt * work_rate;
        let pending_external_work = dt * work_rate;
        if !force_time_external_work.is_finite() || !pending_external_work.is_finite() {
            return Err("nonfinite original tetra external work".into());
        }
        let internal_work = self.assembly.states.iter().map(|s| s.internal_work).sum();
        let force_time = self.time;
        self.time = next_time;
        self.previous_dt = dt;
        self.previous_velocity_dt = velocity_dt;
        self.external_work = force_time_external_work;
        self.pending_external_work = pending_external_work;
        self.contact_friction_work = contact_friction_work;
        self.contact_damping_work = contact_damping_work;
        Ok(TransientStep {
            force_time,
            force_time_kinetic,
            force_time_external_work,
            contact_friction_work,
            contact_damping_work,
            motion,
            contact,
            internal_work,
        })
    }
}

impl TetraMaterialAssembly {
    /// Computes source ECRIT kinetic energy at the force-evaluation time.
    ///
    /// ECRIT uses V + (DT1/2)*A for free nodes, where V is the stored
    /// staggered velocity. Original rigid translation is constant after
    /// startup and fixed shells have zero acceleration. Physical slave masses
    /// account for rigid-body inertia once; the master remains massless.
    ///
    /// # Errors
    /// Rejects invalid intervals, missing nodal data, or nonfinite results.
    pub fn kinetic_at_force_time(
        &self,
        forces: &BTreeMap<usize, [f64; 3]>,
        previous_dt: f64,
    ) -> Result<f64, &'static str> {
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid kinetic energy interval");
        }
        let mut kinetic = 0.;
        for node in self.position.keys() {
            let mass = *self
                .fixed_shells
                .nodal_mass
                .get(node)
                .or_else(|| self.mass.get(node))
                .ok_or("missing kinetic energy mass")?;
            let mut velocity = *self
                .velocity
                .get(node)
                .ok_or("missing kinetic energy velocity")?;
            if !mass.is_finite() || mass < 0. {
                return Err("invalid kinetic energy mass");
            }
            if !self.constrained_reference.contains_key(node) {
                if mass == 0. {
                    return Err("massless free kinetic energy node");
                }
                let force = forces.get(node).copied().unwrap_or([0.; 3]);
                for d in 0..3 {
                    velocity[d] += (0.5 * previous_dt) * (force[d] * (1. / mass));
                }
            }
            kinetic += 0.5 * mass * velocity.iter().map(|v| v * v).sum::<f64>();
        }
        if !kinetic.is_finite() {
            return Err("nonfinite centered kinetic energy");
        }
        Ok(kinetic)
    }

    /// Returns material history by original external tetrahedron ID.
    pub fn material_state(&self, element: usize) -> Option<&PointState> {
        self.ids
            .iter()
            .position(|&id| id == element)
            .and_then(|i| self.states.get(i))
    }
    /// Resolves original-model shooting nodes at the caller's nodal-tag phase.
    ///
    /// TAGOFF3N keeps solid nodes only for abs(OFF)=1 or 2; fading solids
    /// therefore stop supporting nodes before final deletion. Original fixed
    /// shells remain active. Rigid membership does not itself supply element
    /// support. Call only when the engine's nodal-tag pass is due, before search.
    /// This method does not choose that phase or update main-face erosion.
    ///
    /// # Errors
    /// Rejects missing material states or unknown shooting-node positions
    /// without changing contact state.
    pub fn finalize_original_shooting_nodes(
        &self,
        state: &mut ContactCycleState,
    ) -> Result<Vec<usize>, &'static str> {
        if self.states.len() != self.ids.len() {
            return Err("missing original material states for nodal tags");
        }
        let mut supported = BTreeSet::new();
        for ((id, nodes), material) in self.ids.iter().zip(&self.connectivity).zip(&self.states) {
            let activity = material.failure.activity().abs();
            if !self.deleted_elements.contains(id) && (activity == 1. || activity == 2.) {
                supported.extend(nodes.iter().copied());
            }
        }
        for face in &self.fixed_shells.faces {
            supported.extend(face.nodes);
        }
        let shooting: BTreeSet<_> = self
            .contact_interfaces
            .iter()
            .flat_map(|interface| interface.secondary.keys().copied())
            .filter(|node| !supported.contains(node))
            .collect();
        let shooting: Vec<_> = shooting.into_iter().collect();
        self.finalize_shooting_secondaries(&shooting, state)?;
        Ok(shooting)
    }

    /// Finalizes externally resolved shooting nodes before contact search.
    ///
    /// Matches CHECK_NODAL_STATE followed by serial I25BUCE_CRIT and I25IRTLM:
    /// all interface memberships become inactive and ownership is cleared, while
    /// force histories and starter flags remain untouched. Repeated retirement
    /// is harmless. This does not derive TAGOFF3N activity from element erosion.
    ///
    /// # Errors
    /// Returns an error without changing state if a physical node is unknown.
    pub fn finalize_shooting_secondaries(
        &self,
        nodes: &[usize],
        state: &mut ContactCycleState,
    ) -> Result<(), &'static str> {
        if nodes.iter().any(|node| !self.position.contains_key(node)) {
            return Err("unknown shooting node");
        }
        for &node in nodes {
            for interface in &self.contact_interfaces {
                if interface.secondary.contains_key(&node) {
                    let key = (interface.id, node);
                    state.shooting_secondaries.insert(key);
                    state.owners.remove(&key);
                }
            }
        }
        Ok(())
    }

    fn contact_geometry_snapshot(
        &self,
        interface_id: usize,
    ) -> Result<ContactGeometrySnapshot, &'static str> {
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown contact geometry interface")?;
        Ok(ContactGeometrySnapshot {
            solid: interface.solid_normals(&self.position)?,
            shell: interface.shell_edge_normals(&self.position)?,
            boundaries: interface.boundary_snapshot(&self.position)?,
            vertices: (0..interface.segments.len())
                .map(|i| interface.contact_vertex_ids(i))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Selects new owners after source axis-aligned broad-phase rejection.
    /// Queries must exclude retained contacts and secondaries deleted this cycle.
    /// Bounds and geometry are cached once per requested interface. The original
    /// deck has zero DRAD and DGAPLOAD and uniform fixed-shell main gaps.
    pub fn new_impact_owners(
        &self,
        queries: &[NewImpactQuery],
    ) -> Result<
        Vec<Option<sonium_fem::physics::solid::contact::type25_selection::ImpactSide>>,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_selection::{
            NewImpactCandidate, NewImpactSelection,
        };
        let mut geometry = BTreeMap::new();
        let mut bounds = BTreeMap::new();
        for query in queries {
            if !query.maximum_gap.is_finite()
                || query.maximum_gap < 0.
                || !query.previous_dt.is_finite()
                || query.previous_dt < 0.
            {
                return Err("invalid new impact query");
            }
            if let std::collections::btree_map::Entry::Vacant(entry) =
                geometry.entry(query.interface_id)
            {
                entry.insert(self.contact_geometry_snapshot(query.interface_id)?);
                let interface = self
                    .contact_interfaces
                    .iter()
                    .find(|i| i.id == query.interface_id)
                    .ok_or("unknown broad-phase interface")?;
                let mut entries = Vec::with_capacity(interface.segments.len());
                for segment in &interface.segments {
                    let mut lower = [f64::INFINITY; 3];
                    let mut upper = [f64::NEG_INFINITY; 3];
                    let mut slow = [f64::INFINITY; 3];
                    let mut fast = [f64::NEG_INFINITY; 3];
                    for node in segment.nodes {
                        let position = self
                            .position
                            .get(&node)
                            .ok_or("missing broad-phase position")?;
                        let velocity = self
                            .velocity
                            .get(&node)
                            .ok_or("missing broad-phase velocity")?;
                        for d in 0..3 {
                            if !position[d].is_finite() || !velocity[d].is_finite() {
                                return Err("invalid broad-phase geometry");
                            }
                            lower[d] = lower[d].min(position[d]);
                            upper[d] = upper[d].max(position[d]);
                            slow[d] = slow[d].min(velocity[d]);
                            fast[d] = fast[d].max(velocity[d]);
                        }
                    }
                    let main_gap = match segment.face {
                        ContactFace::SolidSlot(_) => 0.,
                        ContactFace::ShellElement(id) => {
                            self.fixed_shells
                                .faces
                                .iter()
                                .find(|f| f.id == id)
                                .ok_or("missing broad-phase shell")?
                                .half_thickness
                        }
                    };
                    entries.push((lower, upper, slow, fast, main_gap));
                }
                bounds.insert(query.interface_id, entries);
            }
        }
        let mut output = Vec::with_capacity(queries.len());
        for &query in queries {
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == query.interface_id)
                .ok_or("unknown new owner interface")?;
            if !interface.secondary.contains_key(&query.secondary_node)
                || !self.position.contains_key(&query.secondary_node)
                || !self.velocity.contains_key(&query.secondary_node)
            {
                return Err("unknown new owner secondary");
            }
            let mut reduction = NewImpactSelection::default();
            let mut selected = None;
            for segment in &interface.segments {
                if segment.stiffness <= 0.
                    || segment.prepared.segment_type < 0
                    || segment.nodes.contains(&query.secondary_node)
                    || !interface.permits(query.secondary_node, segment.face)
                {
                    continue;
                }
                let (lower, upper, slow, fast, main_gap) =
                    bounds[&query.interface_id][segment.global_segment - 1];
                let point = self.position[&query.secondary_node];
                let velocity = self.velocity[&query.secondary_node];
                let gap = interface.secondary_gaps[&query.secondary_node] + main_gap;
                // I25OPTCD: double-precision PREC=1e-8; inflate each axis by
                // 1.01 times its maximum relative speed over the previous step.
                let mut outside = false;
                for d in 0..3 {
                    let speed = (fast[d] - velocity[d]).max(velocity[d] - slow[d]);
                    let margin = gap.max(1.01 * speed * query.previous_dt).max(1e-8);
                    if !margin.is_finite() {
                        return Err("broad-phase margin overflow");
                    }
                    outside |= point[d] < lower[d] - margin || point[d] > upper[d] + margin;
                }
                if outside {
                    continue;
                }
                let candidate = match segment.face {
                    ContactFace::SolidSlot(_) => self.new_solid_impact_with_geometry(
                        query,
                        segment.global_segment,
                        &geometry[&query.interface_id],
                    )?,
                    ContactFace::ShellElement(_) => self.new_shell_impact_with_geometry(
                        query,
                        segment.global_segment,
                        &geometry[&query.interface_id],
                    )?,
                };
                if let Some(candidate) = candidate {
                    let index = candidate.local_segment - 1;
                    if reduction.consider(NewImpactCandidate {
                        global_segment: interface.segments[index].global_segment,
                        local_segment: candidate.local_segment,
                        subtriangle: candidate.subtriangle,
                        penetration: candidate.penetration,
                    })? {
                        selected = Some(candidate);
                    }
                }
            }
            output.push(selected);
        }
        Ok(output)
    }

    /// Searches marked-vertex sliding replacements using one snapshot per interface.
    /// The caller supplies the current retained distance and frozen contact vertices.
    /// Deleted owners must be handled before this search. No history is advanced.
    pub fn sliding_owners(
        &self,
        queries: &[RetainedQuery],
    ) -> Result<Vec<RetainedOwner>, &'static str> {
        let mut snapshots = BTreeMap::new();
        for query in queries {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                snapshots.entry(query.interface_id)
            {
                entry.insert(self.contact_geometry_snapshot(query.interface_id)?);
            }
        }
        self.sliding_owners_with_snapshots(queries, &snapshots)
    }

    fn sliding_owners_with_snapshots(
        &self,
        queries: &[RetainedQuery],
        snapshots: &BTreeMap<usize, ContactGeometrySnapshot>,
    ) -> Result<Vec<RetainedOwner>, &'static str> {
        use sonium_fem::physics::solid::contact::type25_selection::{
            SlidingCandidate, SlidingSelection,
        };
        let mut output = Vec::with_capacity(queries.len());
        for &query in queries {
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == query.interface_id)
                .ok_or("unknown retained interface")?;
            let mut reduction = SlidingSelection::new(query.retained)?;
            if !query.maximum_gap.is_finite()
                || query.maximum_gap < 0.
                || !interface.secondary.contains_key(&query.secondary_node)
                || query
                    .previous_vertices
                    .iter()
                    .flatten()
                    .any(|&v| v >= interface.contact_vertices.count)
            {
                return Err("invalid retained search query");
            }
            let owner = interface
                .segments
                .get(query.retained.local_segment - 1)
                .ok_or("unknown retained owner")?;
            if owner.global_segment != query.retained.global_segment
                || owner.stiffness <= 0.
                || owner.nodes.contains(&query.secondary_node)
                || !interface.permits(query.secondary_node, owner.face)
            {
                return Err("invalid or deleted retained owner");
            }
            let mut replacement = None;
            let faces: Vec<_> = interface
                .segments
                .iter()
                .enumerate()
                .map(|(i, segment)| {
                    let encoded = segment.prepared.segment_type.unsigned_abs() as usize;
                    let opposite = if encoded == 0 {
                        None
                    } else {
                        Some(if encoded > interface.segments.len() {
                            encoded - interface.segments.len() - 1
                        } else {
                            encoded - 1
                        })
                    };
                    sonium_fem::physics::solid::contact::type25_selection::SlidingFace {
                        global_segment: segment.global_segment,
                        nodes: segment.nodes,
                        vertices: snapshots[&query.interface_id].vertices[i],
                        stiffness: segment.stiffness,
                        opposite,
                        excluded: !interface.permits(query.secondary_node, segment.face),
                    }
                })
                .collect();
            let candidates =
                sonium_fem::physics::solid::contact::type25_selection::sliding_candidates(
                    &faces,
                    interface.contact_vertices.count,
                    query.previous_vertices,
                    query.retained.local_segment - 1,
                    query.secondary_node,
                )?;
            for index in candidates {
                let segment = &interface.segments[index];
                let candidate =
                    sonium_fem::physics::solid::contact::type25_retained::retained_candidate(
                        self.retained_input_with_snapshot(
                            query,
                            segment.global_segment,
                            &snapshots[&query.interface_id],
                        )?,
                    )?;
                let Some(candidate) = candidate.filter(|c| c.penetration > 0.) else {
                    continue;
                };
                if reduction.consider(SlidingCandidate {
                    global_segment: segment.global_segment,
                    local_segment: segment.global_segment,
                    subtriangle: (candidate.subtriangle + 1) as u8,
                    distance_squared: candidate.projection.squared_distance,
                })? {
                    replacement = Some(candidate);
                }
            }
            output.push(RetainedOwner {
                selected: reduction.selected(),
                replacement,
            });
        }
        Ok(output)
    }

    /// Rechecks a surviving previous owner and supplies its current sliding distance.
    /// This must precede sliding_owners; the supplied previous distance is not used.
    /// Deletion cleanup must precede this call. Boundary/history slots are unchanged.
    pub fn previous_owner(
        &self,
        query: RetainedQuery,
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_retained::PreviousOwnerGeometry,
        &'static str,
    > {
        let geometry = self.contact_geometry_snapshot(query.interface_id)?;
        self.previous_owner_with_snapshot(query, &geometry)
    }

    fn previous_owner_with_snapshot(
        &self,
        query: RetainedQuery,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_retained::PreviousOwnerGeometry,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_retained::previous_owner_geometry;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == query.interface_id)
            .ok_or("unknown previous-owner interface")?;
        let index = query
            .retained
            .local_segment
            .checked_sub(1)
            .ok_or("invalid previous owner")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown previous owner")?;
        if segment.global_segment != query.retained.global_segment
            || segment.stiffness <= 0.
            || segment.nodes.contains(&query.secondary_node)
            || !interface.permits(query.secondary_node, segment.face)
        {
            return Err("invalid or deleted previous owner");
        }
        let subtriangle = query
            .retained
            .subtriangle
            .checked_sub(1)
            .ok_or("invalid previous subtriangle")?;
        previous_owner_geometry(
            self.retained_input_with_snapshot(query, segment.global_segment, geometry)?,
            usize::from(subtriangle),
        )
    }

    /// Produces source sparse sliding slots and the current replacement-distance limit.
    pub fn prepare_previous_owner(
        &self,
        query: RetainedQuery,
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_retained::SlidingPreparation,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_retained::prepare_sliding_vertices;
        let state = self.previous_owner(query)?;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == query.interface_id)
            .ok_or("unknown sliding preparation interface")?;
        let index = query.retained.local_segment - 1;
        let segment = &interface.segments[index];
        prepare_sliding_vertices(
            state,
            segment.nodes[2] == segment.nodes[3],
            usize::from(query.retained.subtriangle - 1),
            interface.contact_vertex_ids(index)?,
        )
    }

    fn retained_input_with_snapshot(
        &self,
        query: RetainedQuery,
        global_segment: usize,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<sonium_fem::physics::solid::contact::type25_retained::RetainedInput, &'static str>
    {
        use sonium_fem::physics::solid::contact::{
            type25_quad_impact::ImpactBoundary, type25_retained::RetainedInput,
        };
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == query.interface_id)
            .ok_or("unknown retained geometry interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid retained geometry segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown retained geometry segment")?;
        let mut vertices = [[0.; 3]; 4];
        for (k, vertex) in vertices.iter_mut().enumerate() {
            *vertex = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing retained main position")?;
        }
        let mut gaps = [0.; 4];
        let shell = matches!(segment.face, ContactFace::ShellElement(_));
        let mut normals = [[0.; 3]; 4];
        match segment.face {
            ContactFace::SolidSlot(_) => {
                let solid = geometry.solid[index].ok_or("missing retained solid normals")?;
                for (edge, column) in [0, 1, 3].into_iter().enumerate() {
                    normals[column] = solid.edges[edge].map(f64::from);
                }
            }
            ContactFace::ShellElement(id) => {
                let face = self
                    .fixed_shells
                    .faces
                    .iter()
                    .find(|f| f.id == id)
                    .ok_or("missing retained shell")?;
                for k in 0..4 {
                    let original = face
                        .nodes
                        .iter()
                        .position(|&n| n == segment.nodes[k])
                        .ok_or("retained shell connectivity mismatch")?;
                    gaps[k] = face.main_nodal_gaps[original];
                    normals[k] = geometry.shell[index][k].map(f64::from);
                }
            }
        }
        let state = &geometry.boundaries;
        Ok(RetainedInput {
            vertices,
            point: *self
                .position
                .get(&query.secondary_node)
                .ok_or("missing retained secondary position")?,
            triangle: segment.nodes[2] == segment.nodes[3],
            nodal_gaps: gaps,
            secondary_gap: *interface
                .secondary_gaps
                .get(&query.secondary_node)
                .ok_or("missing retained secondary gap")?,
            maximum_gap: query.maximum_gap,
            minimum_radius: 0.,
            gap_increment: 0.,
            shell_contact: shell,
            positive_stiffness: segment.stiffness > 0.,
            sliding_vertices: geometry.vertices[index]
                .map(|v| query.previous_vertices.contains(&Some(v))),
            // Original BCS constrain only master 170 and part-5 shell nodes.
            // Solid main nodes have no direct ICODT; shell mains bypass the source filter.
            blocked_axes: [false; 3],
            boundary: ImpactBoundary {
                neighbors: interface.segment_neighbors[index].map(|n| n.is_some()),
                normals,
                corners: geometry.vertices[index].map(|v| {
                    if state.counts[v] != 0 {
                        Some(state.corners[v])
                    } else {
                        None
                    }
                }),
            },
        })
    }

    /// Evaluates selected pairs and commits their histories only after successful assembly.
    /// Each interface/secondary may appear once. Histories must already be prepared
    /// for the cycle, including impacted-face deletion exclusion. Forces include
    /// fixed and rigid nodes; constraint reactions and motion remain separate.
    pub fn contact_forces(
        &self,
        selected: &[SelectedContact],
        step: ContactStep,
        histories: &mut BTreeMap<
            (usize, usize),
            sonium_fem::physics::solid::contact::type25_pair::SecondaryHistory,
        >,
    ) -> Result<ContactForces, &'static str> {
        use sonium_fem::physics::solid::contact::{
            type25_pair::PairInput, type25_stiffness::harmonic_candidate_stiffness,
        };
        if !step.dt.is_finite()
            || step.dt <= 0.
            || !step.velocity_dt.is_finite()
            || step.velocity_dt < 0.
        {
            return Err("invalid original contact timestep");
        }
        let mut next = histories.clone();
        let mut seen = BTreeSet::new();
        let mut output = ContactForces::default();
        let mut geometry = BTreeMap::new();
        let mass = |node: usize| -> Result<f64, &'static str> {
            self.fixed_shells
                .nodal_mass
                .get(&node)
                .or_else(|| self.mass.get(&node))
                .copied()
                .ok_or("missing original contact mass")
        };
        for selected in selected {
            let sample = selected.sample;
            let key = (sample.interface_id, sample.secondary_node);
            if !seen.insert(key) {
                return Err("duplicate selected TYPE25 secondary");
            }
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == sample.interface_id)
                .ok_or("unknown force interface")?;
            let index = sample
                .global_segment
                .checked_sub(1)
                .ok_or("invalid force segment")?;
            let segment = interface
                .segments
                .get(index)
                .ok_or("unknown force segment")?;
            if segment.stiffness <= 0.
                || !interface.permits(sample.secondary_node, segment.face)
                || segment.nodes.contains(&sample.secondary_node)
            {
                return Err("invalid selected force owner");
            }
            // Positions and topology remain immutable throughout this batch.
            if let std::collections::btree_map::Entry::Vacant(entry) =
                geometry.entry(sample.interface_id)
            {
                entry.insert(self.contact_geometry_snapshot(sample.interface_id)?);
            }
            let snapshot = &geometry[&sample.interface_id];
            let contact = match segment.face {
                ContactFace::SolidSlot(_) => {
                    if sample.subtriangle != 0 {
                        return Err("invalid solid force subtriangle");
                    }
                    self.sample_solid_with_geometry(
                        sample.interface_id,
                        sample.global_segment,
                        sample.secondary_node,
                        sample.projected_coordinates,
                        sample.maximum_gap,
                        snapshot,
                    )?
                }
                ContactFace::ShellElement(_) => {
                    self.sample_shell_with_geometry(sample, snapshot)?.contact
                }
            };
            let secondary_stiffness = self
                .solid_contact_stiffness
                .get(&sample.secondary_node)
                .or_else(|| {
                    self.fixed_shells
                        .nodal_stiffness
                        .get(&sample.secondary_node)
                })
                .copied()
                .ok_or("missing original secondary stiffness")?;
            let mut main_mass = [0.; 4];
            let mut main_velocity = [[0.; 3]; 4];
            for k in 0..4 {
                main_mass[k] = mass(segment.nodes[k])?;
                main_velocity[k] = *self
                    .velocity
                    .get(&segment.nodes[k])
                    .ok_or("missing contact main velocity")?;
            }
            let response = next.entry(key).or_default().evaluate(PairInput {
                geometric_penetration: contact.penetration,
                normal: contact.normal,
                weights: contact.weights,
                main_mass,
                main_velocity,
                secondary_mass: mass(sample.secondary_node)?,
                secondary_velocity: *self
                    .velocity
                    .get(&sample.secondary_node)
                    .ok_or("missing contact secondary velocity")?,
                candidate_stiffness: harmonic_candidate_stiffness(
                    segment.stiffness,
                    secondary_stiffness,
                )?,
                normal_damping: 0.05,
                friction_coefficient: 0.2,
                dt: step.dt,
                velocity_dt: step.velocity_dt,
                startup: step.startup,
                penetration_tolerance: 1e-10,
                impact: selected.impact,
            })?;
            for (node, force) in std::iter::once((sample.secondary_node, response.secondary_force))
                .chain(segment.nodes.into_iter().zip(response.main_force))
            {
                let sum = output.nodal.entry(node).or_insert([0.; 3]);
                for k in 0..3 {
                    sum[k] += force[k];
                    if !sum[k].is_finite() {
                        return Err("contact force scatter overflow");
                    }
                }
            }
            output.elastic_energy += response.elastic_energy;
            output.normal_dissipation_rate += response.normal_dissipation_rate;
            output.normal_source_work += response.normal_source_work;
            output.friction_source_work += response.friction_source_work;
            if [
                output.elastic_energy,
                output.normal_dissipation_rate,
                output.normal_source_work,
                output.friction_source_work,
            ]
            .iter()
            .any(|x| !x.is_finite())
            {
                return Err("contact diagnostic sum overflow");
            }
            output.pairs.push(response);
        }
        *histories = next;
        Ok(output)
    }

    /// Initializes the unchanged original tetra deck's externally verified empty contact state.
    ///
    /// Actual IPRI=5 starter output reports no initial penetrations; an otherwise
    /// identical thick-shell control reports 220. I25PWR3 therefore clears all
    /// original owners and INACTI=5 leaves every negative ICONT flag unset.
    /// Changed contact geometry/configuration requires a fresh overlap search.
    pub fn initialize_original_contact_state(&self) -> Result<ContactCycleState, &'static str> {
        let reference =
            Self::original().map_err(|_| "cannot validate original contact initialization")?;
        if self.position != reference.position
            || self.velocity != reference.velocity
            || !self.deleted_elements.is_empty()
        {
            return Err("original contact initialization requires unchanged rest geometry");
        }
        for (actual, expected) in self
            .contact_interfaces
            .iter()
            .zip(&reference.contact_interfaces)
        {
            if actual.id != expected.id
                || actual.secondary != expected.secondary
                || actual.main != expected.main
                || actual.secondary_gaps != expected.secondary_gaps
                || actual.cross_only != expected.cross_only
                || actual.segment_neighbors != expected.segment_neighbors
                || actual.contact_vertices != expected.contact_vertices
                || actual.segments.len() != expected.segments.len()
                || actual
                    .segments
                    .iter()
                    .zip(&expected.segments)
                    .any(|(a, b)| {
                        a.global_segment != b.global_segment
                            || a.face != b.face
                            || a.prepared != b.prepared
                            || a.nodes != b.nodes
                            || a.stiffness != b.stiffness
                    })
            {
                return Err("original contact initialization requires unchanged interfaces");
            }
        }
        if self.fixed_shells.faces.len() != reference.fixed_shells.faces.len()
            || self
                .fixed_shells
                .faces
                .iter()
                .zip(&reference.fixed_shells.faces)
                .any(|(a, b)| {
                    a.id != b.id || a.nodes != b.nodes || a.main_nodal_gaps != b.main_nodal_gaps
                })
        {
            return Err("original contact initialization requires unchanged shell gaps");
        }
        Ok(ContactCycleState::default())
    }

    /// Builds original INACTI=5 state from resolved starter owners and offsets.
    ///
    /// I25PWR3 retains true positive overlaps and clears zero-overlap owners.
    /// This mode never sets negative ICONT flags. Geometry discovery and closest
    /// owner selection must already match I25PEN3; this method does not infer them.
    pub fn initialize_contact_state(
        &self,
        contacts: &[StarterContact],
    ) -> Result<ContactCycleState, &'static str> {
        use sonium_fem::physics::solid::contact::{
            type25_normal::CandidateHistory,
            type25_pair::{PairHistory, SecondaryHistory},
        };
        let mut state = ContactCycleState::default();
        let mut seen = BTreeSet::new();
        for contact in contacts {
            let sample = contact.sample;
            let key = (sample.interface_id, sample.secondary_node);
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == sample.interface_id)
                .ok_or("unknown starter contact interface")?;
            let index = sample
                .global_segment
                .checked_sub(1)
                .ok_or("invalid starter owner")?;
            let segment = interface
                .segments
                .get(index)
                .ok_or("unknown starter owner")?;
            if !seen.insert(key)
                || !contact.penetration_offset.is_finite()
                || contact.penetration_offset < 0.
                || !sample.maximum_gap.is_finite()
                || sample.maximum_gap < 0.
                || sample.projected_coordinates.iter().any(|x| !x.is_finite())
                || segment.stiffness <= 0.
                || segment.nodes.contains(&sample.secondary_node)
                || !interface.permits(sample.secondary_node, segment.face)
                || sample.subtriangle
                    >= if segment.nodes[2] == segment.nodes[3] {
                        1
                    } else {
                        4
                    }
            {
                return Err("invalid resolved starter contact");
            }
            if contact.penetration_offset == 0. {
                continue;
            }
            state.owners.insert(key, sample);
            state.histories.insert(
                key,
                SecondaryHistory::new(PairHistory {
                    normal: CandidateHistory {
                        penetration_offset: contact.penetration_offset,
                        ..Default::default()
                    },
                    ..Default::default()
                }),
            );
        }
        Ok(state)
    }

    /// Runs cleanup, retained/new search and forces for requested active local secondaries.
    ///
    /// Geometry and erosion must already be updated. Boundary slots advance once.
    /// Deleted owners exclude re-impact for this cycle; lost retained contacts
    /// clear force history and become new-search candidates on the following cycle.
    /// Histories, ownership and boundary slots commit together only on success.
    /// New element deletion schedules nodal-tag resolution before search;
    /// fading alone does not. Finalized shooting secondaries are skipped.
    /// This does not advance motion or assemble constraint work. Unrequested
    /// state is preserved except for globally scheduled shooting-node retirement.
    pub fn contact_cycle(
        &mut self,
        queries: &[ContactCycleQuery],
        step: ContactStep,
        previous_dt: f64,
        state: &mut ContactCycleState,
    ) -> Result<ContactCycleOutput, &'static str> {
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid contact sweep timestep");
        }
        let mut seen = BTreeSet::new();
        for query in queries {
            let key = (query.interface_id, query.secondary_node);
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == query.interface_id)
                .ok_or("unknown cycle interface")?;
            if !seen.insert(key)
                || !query.maximum_gap.is_finite()
                || query.maximum_gap < 0.
                || !interface.secondary.contains_key(&query.secondary_node)
            {
                return Err("invalid or duplicate cycle secondary");
            }
        }
        let mut next = state.clone();
        if self.pending_nodal_tags {
            self.finalize_original_shooting_nodes(&mut next)?;
        }
        let saved = self
            .contact_interfaces
            .each_ref()
            .map(|i| i.boundary_corners.clone());
        self.refresh_contact_boundaries()?;
        match self.contact_cycle_prepared(queries, step, previous_dt, &mut next) {
            Ok(output) => {
                *state = next;
                self.pending_nodal_tags = false;
                Ok(output)
            }
            Err(error) => {
                for (interface, corners) in self.contact_interfaces.iter_mut().zip(saved) {
                    interface.boundary_corners = corners;
                }
                Err(error)
            }
        }
    }

    fn contact_cycle_prepared(
        &self,
        queries: &[ContactCycleQuery],
        step: ContactStep,
        previous_dt: f64,
        state: &mut ContactCycleState,
    ) -> Result<ContactCycleOutput, &'static str> {
        use sonium_fem::physics::solid::contact::{
            type25_normal::ImpactKind,
            type25_pair::{PreviousImpact, SecondaryHistory},
            type25_retained::prepare_sliding_vertices,
            type25_selection::SlidingCandidate,
        };
        let mut selected = Vec::new();
        let mut deleted = Vec::new();
        let mut released = Vec::new();
        let mut new_queries = Vec::new();
        let mut snapshots = BTreeMap::new();
        for &query in queries {
            let key = (query.interface_id, query.secondary_node);
            if state.shooting_secondaries.contains(&key) {
                continue;
            }
            let Some(old) = state.owners.get(&key).copied() else {
                state
                    .histories
                    .entry(key)
                    .or_default()
                    .prepare_cycle(PreviousImpact::None);
                new_queries.push(NewImpactQuery {
                    interface_id: query.interface_id,
                    secondary_node: query.secondary_node,
                    maximum_gap: query.maximum_gap,
                    previous_dt,
                    negative_contact_status: state.negative_initial_contacts.contains(&key),
                });
                continue;
            };
            if (old.interface_id, old.secondary_node) != key {
                return Err("contact owner key mismatch");
            }
            let interface = self
                .contact_interfaces
                .iter()
                .find(|i| i.id == query.interface_id)
                .ok_or("unknown retained cycle interface")?;
            let index = old
                .global_segment
                .checked_sub(1)
                .ok_or("invalid cycle owner")?;
            let segment = interface.segments.get(index).ok_or("unknown cycle owner")?;
            state.negative_initial_contacts.remove(&key);
            if segment.stiffness == 0. {
                state
                    .histories
                    .entry(key)
                    .or_default()
                    .prepare_cycle(PreviousImpact::Deleted);
                state.owners.remove(&key);
                deleted.push(key);
                continue;
            }
            state
                .histories
                .entry(key)
                .or_default()
                .prepare_cycle(PreviousImpact::Retained);
            let mut retained = RetainedQuery {
                interface_id: query.interface_id,
                secondary_node: query.secondary_node,
                maximum_gap: query.maximum_gap,
                retained: SlidingCandidate {
                    global_segment: old.global_segment,
                    local_segment: old.global_segment,
                    subtriangle: u8::try_from(old.subtriangle)
                        .ok()
                        .and_then(|s| s.checked_add(1))
                        .ok_or("invalid old subtriangle")?,
                    distance_squared: 1e20,
                },
                previous_vertices: [None; 4],
            };
            if let std::collections::btree_map::Entry::Vacant(entry) =
                snapshots.entry(query.interface_id)
            {
                entry.insert(self.contact_geometry_snapshot(query.interface_id)?);
            }
            let previous =
                self.previous_owner_with_snapshot(retained, &snapshots[&query.interface_id])?;
            let mut winner = previous
                .candidate
                .filter(|c| c.penetration > 0.)
                .map(|c| (old.global_segment, c));
            if previous.requires_sliding && previous.candidate.is_some() {
                let prepared = prepare_sliding_vertices(
                    previous,
                    segment.nodes[2] == segment.nodes[3],
                    old.subtriangle,
                    interface.contact_vertex_ids(index)?,
                )?;
                retained.previous_vertices = prepared.vertices;
                retained.retained.distance_squared = prepared.distance_squared;
                let sliding = self.sliding_owners_with_snapshots(&[retained], &snapshots)?[0];
                if let Some(geometry) = sliding.replacement {
                    winner = Some((sliding.selected.global_segment, geometry));
                }
            }
            if let Some((global_segment, geometry)) = winner {
                let sample = ShellSample {
                    interface_id: query.interface_id,
                    secondary_node: query.secondary_node,
                    global_segment,
                    subtriangle: geometry.subtriangle,
                    projected_coordinates: geometry.projection.closest_coordinates,
                    maximum_gap: query.maximum_gap,
                };
                state.owners.insert(key, sample);
                selected.push(SelectedContact {
                    sample,
                    impact: ImpactKind::Existing,
                });
            } else {
                // I25MAINF clears all normal/friction/offset slots when contact is lost.
                state.owners.remove(&key);
                state.histories.insert(key, SecondaryHistory::default());
                released.push(key);
            }
        }
        let new_owners = self.new_impact_owners(&new_queries)?;
        for (query, owner) in new_queries.into_iter().zip(new_owners) {
            if let Some(owner) = owner {
                let sample = ShellSample {
                    interface_id: query.interface_id,
                    secondary_node: query.secondary_node,
                    global_segment: owner.local_segment,
                    subtriangle: usize::from(owner.subtriangle - 1),
                    projected_coordinates: owner.coordinates,
                    maximum_gap: query.maximum_gap,
                };
                state
                    .owners
                    .insert((query.interface_id, query.secondary_node), sample);
                selected.push(SelectedContact {
                    sample,
                    impact: ImpactKind::New,
                });
            }
        }
        let forces = self.contact_forces(&selected, step, &mut state.histories)?;
        Ok(ContactCycleOutput {
            forces,
            selected,
            deleted,
            released,
        })
    }

    /// Advances both interfaces' corner slots atomically after geometry/erosion updates.
    /// Call once per contact cycle before searching impacts; snapshots do not advance history.
    pub fn refresh_contact_boundaries(&mut self) -> Result<(), &'static str> {
        let first = self.contact_interfaces[0].boundary_snapshot(&self.position)?;
        let second = self.contact_interfaces[1].boundary_snapshot(&self.position)?;
        self.contact_interfaces[0].boundary_corners = first.corners;
        self.contact_interfaces[1].boundary_corners = second.corners;
        Ok(())
    }

    /// Evaluates one original solid-main new impact, including shell secondaries.
    /// Call refresh_contact_boundaries once per geometry cycle to retain corner slots.
    pub fn new_solid_impact(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
        previous_dt: f64,
        negative_contact_status: bool,
    ) -> Result<
        Option<sonium_fem::physics::solid::contact::type25_selection::ImpactSide>,
        &'static str,
    > {
        let query = NewImpactQuery {
            interface_id,
            secondary_node,
            maximum_gap,
            previous_dt,
            negative_contact_status,
        };
        let geometry = self.contact_geometry_snapshot(interface_id)?;
        self.new_solid_impact_with_geometry(query, global_segment, &geometry)
    }

    fn new_solid_impact_with_geometry(
        &self,
        query: NewImpactQuery,
        global_segment: usize,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<
        Option<sonium_fem::physics::solid::contact::type25_selection::ImpactSide>,
        &'static str,
    > {
        let NewImpactQuery {
            interface_id,
            secondary_node,
            maximum_gap,
            previous_dt,
            negative_contact_status,
        } = query;
        use sonium_fem::physics::solid::contact::{
            type25_quad_impact::ImpactBoundary,
            type25_selection::ImpactSide,
            type25_triangle_impact::{TriangleImpactInput, new_triangle_impact},
        };
        let intersection = self.sweep_solid(
            interface_id,
            global_segment,
            secondary_node,
            previous_dt,
            negative_contact_status,
        )?;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown solid impact interface")?;
        let index = global_segment - 1;
        let segment = &interface.segments[index];
        let gap = *interface
            .secondary_gaps
            .get(&secondary_node)
            .ok_or("missing solid secondary gap")?;
        if segment.nodes[2] != segment.nodes[3] {
            return Err("original solid impact requires a triangle");
        }
        let normals = geometry.solid[index].ok_or("missing solid impact normals")?;
        let mut boundary = ImpactBoundary {
            neighbors: interface.segment_neighbors[index].map(|n| n.is_some()),
            normals: [[0.; 3]; 4],
            corners: [None; 4],
        };
        for (edge, column) in [0, 1, 3].into_iter().enumerate() {
            boundary.normals[column] = normals.edges[edge].map(f64::from);
        }
        let state = &geometry.boundaries;
        boundary.corners = geometry.vertices[index].map(|v| {
            if state.counts[v] != 0 {
                Some(state.corners[v])
            } else {
                None
            }
        });
        let mut vertices = [[0.; 3]; 3];
        for k in 0..3 {
            vertices[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing solid impact vertex")?;
        }
        let impact = new_triangle_impact(
            TriangleImpactInput {
                vertices,
                point: *self
                    .position
                    .get(&secondary_node)
                    .ok_or("missing solid impact secondary")?,
                // I25INI_GAP_N clears main nodal gaps incident to original solids.
                nodal_gaps: [0.; 3],
                secondary_gap: gap,
                maximum_gap,
                minimum_radius: 0.,
                gap_increment: 0.,
                shell: false,
                positive_stiffness: segment.stiffness > 0.,
                negative_contact_status,
                intersections: [intersection.intersects, false],
            },
            [boundary; 2],
            intersection.repeated,
        )?;
        if !impact.admitted[0] || impact.penetration[0] <= 0. {
            return Ok(None);
        }
        Ok(Some(ImpactSide {
            local_segment: global_segment,
            subtriangle: 1,
            penetration: impact.penetration[0],
            coordinates: impact.projection.closest_coordinates,
            far: impact.far[0],
        }))
    }

    /// Samples original solid force geometry after impact projection/owner selection.
    pub fn sample_solid(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        projected_coordinates: [f64; 2],
        maximum_gap: f64,
    ) -> Result<sonium_fem::physics::solid::contact::type25_geometry::TriangleGeometry, &'static str>
    {
        let geometry = self.contact_geometry_snapshot(interface_id)?;
        self.sample_solid_with_geometry(
            interface_id,
            global_segment,
            secondary_node,
            projected_coordinates,
            maximum_gap,
            &geometry,
        )
    }

    fn sample_solid_with_geometry(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        projected_coordinates: [f64; 2],
        maximum_gap: f64,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<sonium_fem::physics::solid::contact::type25_geometry::TriangleGeometry, &'static str>
    {
        use sonium_fem::physics::solid::contact::{
            type25_geometry::SolidTriangleInput,
            type25_normals::triangle_geometry_bisectors,
            type25_triangle_boundary::{TriangleBoundaryInput, triangular_contact},
        };
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown solid sample interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid solid sample segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown solid sample segment")?;
        if !matches!(segment.face, ContactFace::SolidSlot(_))
            || segment.stiffness <= 0.
            || !interface.permits(secondary_node, segment.face)
            || segment.nodes.contains(&secondary_node)
        {
            return Err("solid sample requires an active permitted nonincident face");
        }
        let normals = geometry.solid[index].ok_or("missing solid sample normals")?;
        let boundary = &geometry.boundaries;
        let ids = geometry.vertices[index];
        let corners = std::array::from_fn(|i| {
            let v = ids[i];
            if boundary.counts[v] != 0 {
                Some(boundary.corners[v])
            } else {
                None
            }
        });
        let mut vertices = [[0.; 3]; 3];
        for k in 0..3 {
            vertices[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing solid sample vertex")?;
        }
        triangular_contact(TriangleBoundaryInput {
            geometry: SolidTriangleInput {
                vertices,
                secondary: *self
                    .position
                    .get(&secondary_node)
                    .ok_or("missing solid sample secondary")?,
                projected_coordinates,
                nodal_gaps: [0.; 3],
                maximum_gap,
                edge_bisectors: triangle_geometry_bisectors(normals.edges)?,
            },
            secondary_gap: *interface
                .secondary_gaps
                .get(&secondary_node)
                .ok_or("missing solid sample secondary gap")?,
            shell: false,
            neighbors: [0, 1, 3].map(|e| interface.segment_neighbors[index][e].is_some()),
            corners,
            shape: 1,
        })
    }

    /// Computes source solid intersections for an active original tetrahedron face.
    /// This is a candidate check, not full solid contact admission or force assembly.
    pub fn sweep_solid(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        previous_dt: f64,
        negative_contact_status: bool,
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_intersection::SolidIntersection,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_intersection::{
            ShellSweep, solid_intersection,
        };
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid solid sweep timestep");
        }
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown solid sweep interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid solid sweep segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown solid sweep segment")?;
        if !matches!(segment.face, ContactFace::SolidSlot(_))
            || segment.stiffness <= 0.
            || !interface.permits(secondary_node, segment.face)
            || segment.nodes.contains(&secondary_node)
        {
            return Err("solid sweep requires an active permitted nonincident face");
        }
        let mut current = [[0.; 3]; 4];
        let mut previous = [[0.; 3]; 4];
        for k in 0..4 {
            current[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing solid sweep node")?;
            let velocity = self
                .velocity
                .get(&segment.nodes[k])
                .ok_or("missing solid sweep velocity")?;
            previous[k] = std::array::from_fn(|d| current[k][d] - previous_dt * velocity[d]);
        }
        let current_point = *self
            .position
            .get(&secondary_node)
            .ok_or("missing solid sweep secondary")?;
        let velocity = self
            .velocity
            .get(&secondary_node)
            .ok_or("missing solid secondary velocity")?;
        let previous_point = std::array::from_fn(|d| current_point[d] - previous_dt * velocity[d]);
        solid_intersection(
            ShellSweep {
                current,
                previous,
                current_point,
                previous_point,
                triangle: segment.nodes[2] == segment.nodes[3],
            },
            negative_contact_status,
        )
    }

    /// Evaluates and chooses one original shell's newly detected impact side.
    /// Global owner reduction and history/force updates remain separate.
    pub fn new_shell_impact(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
        previous_dt: f64,
        negative_contact_status: bool,
    ) -> Result<
        Option<sonium_fem::physics::solid::contact::type25_selection::ImpactSide>,
        &'static str,
    > {
        let query = NewImpactQuery {
            interface_id,
            secondary_node,
            maximum_gap,
            previous_dt,
            negative_contact_status,
        };
        let geometry = self.contact_geometry_snapshot(interface_id)?;
        self.new_shell_impact_with_geometry(query, global_segment, &geometry)
    }

    fn new_shell_impact_with_geometry(
        &self,
        query: NewImpactQuery,
        global_segment: usize,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<
        Option<sonium_fem::physics::solid::contact::type25_selection::ImpactSide>,
        &'static str,
    > {
        let NewImpactQuery {
            interface_id,
            secondary_node,
            maximum_gap,
            previous_dt,
            negative_contact_status,
        } = query;
        use sonium_fem::physics::solid::contact::{
            type25_quad_impact::{ImpactBoundary, new_quadrilateral_impact},
            type25_selection::{ImpactSide, select_impact_side},
        };
        let (intersections, _) = self.sweep_and_admit_shell(
            interface_id,
            global_segment,
            secondary_node,
            maximum_gap,
            previous_dt,
            negative_contact_status,
        )?;
        let input = self.shell_admission_input(
            interface_id,
            global_segment,
            secondary_node,
            maximum_gap,
            negative_contact_status,
            intersections,
        )?;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown new shell impact interface")?;
        let front = global_segment - 1; // Validated by sweep_and_admit_shell.
        let reverse = interface.segments[front].prepared.segment_type as usize - 1;
        let indices = [front, reverse];
        let normals = &geometry.shell;
        let blank = ImpactBoundary {
            neighbors: [false; 4],
            normals: [[0.; 3]; 4],
            corners: [None; 4],
        };
        let mut boundaries = [blank; 2];
        for side in 0..2 {
            let index = indices[side];
            let edges = if side == 0 {
                [0, 1, 2, 3]
            } else {
                [0, 3, 2, 1]
            };
            let nodes = if side == 0 {
                [0, 1, 2, 3]
            } else {
                [1, 0, 3, 2]
            };
            for k in 0..4 {
                boundaries[side].neighbors[k] =
                    interface.segment_neighbors[index][edges[k]].is_some();
                boundaries[side].normals[k] = normals[index][edges[k]].map(f64::from);
                let vertex = geometry.vertices[index][nodes[k]];
                if geometry.boundaries.counts[vertex] != 0 {
                    boundaries[side].corners[k] = Some(geometry.boundaries.corners[vertex]);
                }
            }
        }
        let impact = new_quadrilateral_impact(input, boundaries, false)?;
        let sides: [Option<ImpactSide>; 2] = std::array::from_fn(|side| {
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

    /// Computes original INACTI=5 swept shell intersections and gap admission.
    /// Previous coordinates use source current-minus-DT1-times-velocity arithmetic.
    pub fn sweep_and_admit_shell(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
        previous_dt: f64,
        negative_contact_status: bool,
    ) -> Result<
        (
            [bool; 2],
            sonium_fem::physics::solid::contact::type25_quad_projection::QuadAdmission,
        ),
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_intersection::{
            ShellSweep, shell_intersections,
        };
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid TYPE25 sweep previous timestep");
        }
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown TYPE25 sweep interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid TYPE25 sweep segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown TYPE25 sweep segment")?;
        if !matches!(segment.face, ContactFace::ShellElement(_))
            || segment.prepared.segment_type <= 0
            || !interface.permits(secondary_node, segment.face)
        {
            return Err("TYPE25 sweep requires a permitted front shell");
        }
        let mut current = [[0.; 3]; 4];
        let mut previous = [[0.; 3]; 4];
        for k in 0..4 {
            current[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing sweep shell node")?;
            let velocity = self
                .velocity
                .get(&segment.nodes[k])
                .ok_or("missing sweep shell velocity")?;
            previous[k] = std::array::from_fn(|d| current[k][d] - previous_dt * velocity[d]);
        }
        let current_point = *self
            .position
            .get(&secondary_node)
            .ok_or("missing sweep secondary")?;
        let velocity = self
            .velocity
            .get(&secondary_node)
            .ok_or("missing sweep secondary velocity")?;
        let previous_point = std::array::from_fn(|d| current_point[d] - previous_dt * velocity[d]);
        let intersections = shell_intersections(ShellSweep {
            current,
            previous,
            current_point,
            previous_point,
            triangle: false,
        })?;
        let admission = self.admit_shell(
            interface_id,
            global_segment,
            secondary_node,
            maximum_gap,
            negative_contact_status,
            intersections,
        )?;
        Ok((intersections, admission))
    }

    /// Admits an original front-shell candidate using supplied swept-intersection results.
    /// Penetration correction, side arbitration and force/history updates remain separate.
    pub fn admit_shell(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
        negative_contact_status: bool,
        intersections: [bool; 2],
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_quad_projection::QuadAdmission,
        &'static str,
    > {
        sonium_fem::physics::solid::contact::type25_quad_projection::admit_quadrilateral(
            self.shell_admission_input(
                interface_id,
                global_segment,
                secondary_node,
                maximum_gap,
                negative_contact_status,
                intersections,
            )?,
        )
    }

    fn shell_admission_input(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
        negative_contact_status: bool,
        intersections: [bool; 2],
    ) -> Result<
        sonium_fem::physics::solid::contact::type25_quad_projection::QuadAdmissionInput,
        &'static str,
    > {
        use sonium_fem::physics::solid::contact::type25_quad_projection::QuadAdmissionInput;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown TYPE25 admission interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid TYPE25 admission segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown TYPE25 admission segment")?;
        let ContactFace::ShellElement(id) = segment.face else {
            return Err("TYPE25 shell admission requires a shell");
        };
        if segment.prepared.segment_type <= 0 || !interface.permits(secondary_node, segment.face) {
            return Err("TYPE25 admission requires a permitted front-shell candidate");
        }
        let shell = self
            .fixed_shells
            .faces
            .iter()
            .find(|f| f.id == id)
            .ok_or("missing TYPE25 admission shell gaps")?;
        let mut vertices = [[0.; 3]; 4];
        let mut gaps = [0.; 4];
        for k in 0..4 {
            vertices[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing admission shell node")?;
            let original = shell
                .nodes
                .iter()
                .position(|&n| n == segment.nodes[k])
                .ok_or("admission shell connectivity mismatch")?;
            gaps[k] = shell.main_nodal_gaps[original];
        }
        Ok(QuadAdmissionInput {
            vertices,
            point: *self
                .position
                .get(&secondary_node)
                .ok_or("missing admission secondary")?,
            nodal_gaps: gaps,
            secondary_gap: *interface
                .secondary_gaps
                .get(&secondary_node)
                .ok_or("missing admission secondary gap")?,
            maximum_gap,
            minimum_radius: 0.,
            gap_increment: 0.,
            shell: true,
            positive_stiffness: segment.stiffness > 0.,
            negative_contact_status,
            intersections,
        })
    }

    /// Projects and samples one original shell using retained-path subtriangle rules.
    /// Does not perform inter-face admission, new-impact detection or history updates.
    pub fn project_and_sample_shell(
        &self,
        interface_id: usize,
        global_segment: usize,
        secondary_node: usize,
        maximum_gap: f64,
    ) -> Result<Option<ProjectedShellGeometry>, &'static str> {
        use sonium_fem::physics::solid::contact::type25_quad_projection::project_quadrilateral;
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == interface_id)
            .ok_or("unknown TYPE25 projected sample interface")?;
        let index = global_segment
            .checked_sub(1)
            .ok_or("invalid TYPE25 projected sample segment")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown TYPE25 projected sample segment")?;
        if !matches!(segment.face, ContactFace::ShellElement(_)) {
            return Err("projected sample requires a shell");
        }
        let mut vertices = [[0.; 3]; 4];
        for k in 0..4 {
            vertices[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing projected shell node")?;
        }
        let point = *self
            .position
            .get(&secondary_node)
            .ok_or("missing projected shell secondary")?;
        let projections = project_quadrilateral(vertices, point)?;
        let Some(subtriangle) = projections.retained_subtriangle else {
            return Ok(None);
        };
        let projection = projections.triangles[subtriangle];
        let geometry = self.sample_shell(ShellSample {
            interface_id,
            global_segment,
            secondary_node,
            subtriangle,
            projected_coordinates: projection.closest_coordinates,
            maximum_gap,
        })?;
        Ok(Some(ProjectedShellGeometry {
            subtriangle,
            projection,
            geometry,
        }))
    }

    /// Evaluates original fixed-shell geometry after subtriangle/projection selection.
    /// This does not admit impacts, choose the shell side, or apply force/history.
    pub fn sample_shell(
        &self,
        sample: ShellSample,
    ) -> Result<sonium_fem::physics::solid::contact::type25_quad_geometry::QuadGeometry, &'static str>
    {
        let geometry = self.contact_geometry_snapshot(sample.interface_id)?;
        self.sample_shell_with_geometry(sample, &geometry)
    }

    fn sample_shell_with_geometry(
        &self,
        sample: ShellSample,
        geometry: &ContactGeometrySnapshot,
    ) -> Result<sonium_fem::physics::solid::contact::type25_quad_geometry::QuadGeometry, &'static str>
    {
        use sonium_fem::physics::solid::contact::{
            type25_quad_boundary::{QuadBoundaryInput, quadrilateral_contact},
            type25_quad_geometry::QuadGeometryInput,
        };
        let interface = self
            .contact_interfaces
            .iter()
            .find(|i| i.id == sample.interface_id)
            .ok_or("unknown TYPE25 sample interface")?;
        let index = sample
            .global_segment
            .checked_sub(1)
            .ok_or("invalid TYPE25 segment ID")?;
        let segment = interface
            .segments
            .get(index)
            .ok_or("unknown TYPE25 sample segment")?;
        let ContactFace::ShellElement(id) = segment.face else {
            return Err("TYPE25 shell sample requires a shell");
        };
        if segment.stiffness <= 0. || !interface.permits(sample.secondary_node, segment.face) {
            return Err("inactive or excluded TYPE25 shell sample");
        }
        let shell = self
            .fixed_shells
            .faces
            .iter()
            .find(|f| f.id == id)
            .ok_or("missing original shell gaps")?;
        let mut vertices = [[0.; 3]; 4];
        let mut gaps = [0.; 4];
        for k in 0..4 {
            vertices[k] = *self
                .position
                .get(&segment.nodes[k])
                .ok_or("missing shell sample node")?;
            let original = shell
                .nodes
                .iter()
                .position(|&n| n == segment.nodes[k])
                .ok_or("shell sample connectivity mismatch")?;
            gaps[k] = shell.main_nodal_gaps[original];
        }
        if sample.subtriangle >= 4 {
            return Err("invalid shell sample subtriangle");
        }
        let edge_normals = &geometry.shell;
        let boundary = &geometry.boundaries;
        let corners = geometry.vertices[index].map(|v| {
            if boundary.counts[v] == 0 {
                None
            } else {
                Some(boundary.corners[v])
            }
        });
        quadrilateral_contact(QuadBoundaryInput {
            geometry: QuadGeometryInput {
                vertices,
                secondary: *self
                    .position
                    .get(&sample.secondary_node)
                    .ok_or("missing shell sample secondary")?,
                subtriangle: sample.subtriangle,
                projected_coordinates: sample.projected_coordinates,
                nodal_gaps: gaps,
                secondary_gap: *interface
                    .secondary_gaps
                    .get(&sample.secondary_node)
                    .ok_or("missing shell sample secondary gap")?,
                maximum_gap: sample.maximum_gap,
                shell: true,
                has_neighbor: interface.segment_neighbors[index][sample.subtriangle].is_some(),
                edge_bisector: edge_normals[index][sample.subtriangle].map(f64::from),
            },
            corners,
            shape: 1, // Original IGAP1 deck: DEFINTER defaults ISHARP to1.
        })
    }

    pub fn original() -> Result<Self, String> {
        let mut model: Model = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
        ))
        .map_err(|e| e.to_string())?;
        let fixed_shells = FixedShellObstacles::original(&model)?;
        let mut connectivity = Vec::new();
        let mut ids = Vec::new();
        let mut reference_volume = Vec::new();
        let mut mass: BTreeMap<_, _> = model.nodes.keys().map(|&n| (n, 0.)).collect();
        let mut faces = Vec::new();
        let mut source_surface_records = Vec::new();
        let mut face_elements: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
        let mut face_owners: BTreeMap<[usize; 3], (f64, Vec<SolidOwner>)> = BTreeMap::new();
        let mut nodal_stiffness: BTreeMap<usize, NodalContributions> = BTreeMap::new();
        for e in model.elements.into_iter().filter(|e| e.kind == "TETRA4") {
            let nodes = e
                .positive_orientation_nodes
                .ok_or("missing oriented original tetrahedron")?;
            let g = Tet4Geom::new(nodes.map(|n| model.nodes[&n])).map_err(|e| e.to_string())?;
            for n in nodes {
                *mass.get_mut(&n).unwrap() += 2.7e-6 * g.volume / 4.;
                let contribution = nodal_stiffness.entry(n).or_default();
                let nodal_volume = g.volume * 0.25;
                contribution.solid_volume += nodal_volume;
                contribution.bulk_volume += (70. / 3.) * nodal_volume;
            }
            let deck_nodes: [usize; 4] = e
                .nodes
                .clone()
                .try_into()
                .map_err(|_| "original T4 node count changed")?;
            for source_face in
                tetrahedron_surface_faces(deck_nodes, deck_nodes.map(|n| model.nodes[&n]))?
            {
                source_surface_records.push((source_face, e.id));
                let face = [source_face[0], source_face[1], source_face[2]];
                let p = face.map(|n| model.nodes[&n]);
                let a: [f64; 3] = std::array::from_fn(|d| p[1][d] - p[0][d]);
                let b: [f64; 3] = std::array::from_fn(|d| p[2][d] - p[0][d]);
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let area = cross.iter().map(|v| v * v).sum::<f64>().sqrt() * 0.5;
                let mut key = face;
                key.sort_unstable();
                face_elements.entry(key).or_default().push(e.id);
                face_owners
                    .entry(key)
                    .or_insert_with(|| (area, Vec::new()))
                    .1
                    .push(SolidOwner {
                        // I25GAPM calls VOLINT on HM_READ_SOLID's collapsed
                        // brick [a,a,b,b,d,c,c,d]. Its center Jacobian gives
                        // 3/2 of physical T4 volume; mass/material keep g.volume.
                        volume: 1.5 * g.volume,
                        bulk_modulus: 70. / 3.,
                        fill_fraction: 1.,
                    });
                faces.push(ElementFace {
                    element: e.id,
                    nodes: face.to_vec(),
                });
            }
            ids.push(e.id);
            connectivity.push(nodes);
            reference_volume.push(g.volume);
        }
        if model.nodes.len() != 409
            || connectivity.len() != 720
            || (mass.values().sum::<f64>() - 0.0405).abs() > 1e-12
        {
            return Err("original TYPE25 tetrahedral scope or mass changed".into());
        }
        if model.prescribed_master != 170
            || model.rigid_slave_nodes.len() != 40
            || mass[&model.prescribed_master] != 0.
        {
            return Err("original TYPE25 prescribed body changed".into());
        }
        let mut body_mass = 0.;
        let mut center = [0.; 3];
        for &node in &model.rigid_slave_nodes {
            let node_mass = *mass.get(&node).ok_or("missing original rigid slave")?;
            if node_mass <= 0. {
                return Err("original rigid slave has no solid mass".into());
            }
            body_mass += node_mass;
            for (d, value) in center.iter_mut().enumerate() {
                *value += model.nodes[&node][d] * node_mass;
            }
        }
        center.iter_mut().for_each(|value| *value /= body_mass);
        // HM_READ_RBODY maps ICoG=0 to 1. INIRBY moves the massless master
        // to the slave mass center; physical slave masses are not duplicated.
        model.nodes.insert(model.prescribed_master, center);
        let constrained_reference = model
            .rigid_slave_nodes
            .iter()
            .copied()
            .chain(std::iter::once(model.prescribed_master))
            .chain(fixed_shells.nodal_mass.keys().copied())
            .map(|node| (node, model.nodes[&node]))
            .collect::<BTreeMap<_, _>>();
        if constrained_reference.len() != 229 {
            return Err("original TYPE25 constraint sets overlap or changed".into());
        }
        let prescribed_translation = PrescribedTranslation {
            master: model.prescribed_master,
            slaves: model.rigid_slave_nodes,
            center,
            mass: body_mass,
        };
        // S4LAGSFEM and the solid force loop skip rigid element groups
        // (IPARG(8)=1). Their mass and contact faces remain in the model.
        let rigid_elements = connectivity
            .iter()
            .map(|nodes| {
                nodes
                    .iter()
                    .all(|node| prescribed_translation.slaves.contains(node))
            })
            .collect();
        let smoothing = TetVolumeSmoothing::new(
            model.nodes.keys().max().unwrap() + 1,
            connectivity.clone(),
            reference_volume.clone(),
        )?;
        let mut solid_face_slots = BTreeMap::new();
        for (slot, (key, (area, owners))) in face_owners.into_iter().enumerate() {
            if owners.len() > 2 {
                return Err("original TYPE25 face has more than two solid owners".into());
            }
            let stiffness = solid_face_stiffness(area, 1., owners[0], owners.get(1).copied())?;
            solid_face_slots.insert(key, (slot, stiffness));
        }
        let solid_face_elements: Vec<_> = solid_face_slots
            .keys()
            .map(|key| {
                let mut owners = face_elements.remove(key).expect("original face owners");
                owners.sort_unstable();
                owners
            })
            .collect();
        let first_nodes: BTreeMap<_, _> = nodal_stiffness
            .keys()
            .map(|&node| (node, SurfaceMembership::First))
            .collect();
        let first_faces: BTreeMap<_, _> = solid_face_slots
            .values()
            .map(|&(slot, _)| (ContactFace::SolidSlot(slot), SurfaceMembership::First))
            .collect();
        // CREATE_SURFACE_FROM_ELEMENT sorts oriented nodes/element first;
        // SORT_SURF then stably orders by type and external element ID.
        // All records here are solids, so the combined key is element/nodes.
        source_surface_records.sort_by_key(|&(nodes, element)| (element, nodes));
        let mut gap_inputs: Vec<_> = source_surface_records
            .into_iter()
            .map(|(nodes, _)| SurfaceSegment {
                nodes,
                source_type: 1,
                membership: SurfaceMembership::First,
            })
            .collect();
        let shell_half_thickness = fixed_shells
            .faces
            .iter()
            .flat_map(|f| f.nodes.map(|n| (n, f.half_thickness)))
            .collect();
        let prepare = |input: &[SurfaceSegment]| -> Result<Vec<ContactSegment>, String> {
            prepare_segments(input)?
                .into_iter()
                .enumerate()
                .map(|(index, prepared)| {
                    let face = if prepared.segment_type == 0 {
                        let mut key = [prepared.nodes[0], prepared.nodes[1], prepared.nodes[2]];
                        key.sort_unstable();
                        ContactFace::SolidSlot(
                            solid_face_slots
                                .get(&key)
                                .ok_or("missing original solid face")?
                                .0,
                        )
                    } else {
                        let nodes = input[prepared.input_index].nodes;
                        ContactFace::ShellElement(
                            fixed_shells
                                .faces
                                .iter()
                                .find(|face| face.nodes == nodes)
                                .ok_or("missing original shell face")?
                                .id,
                        )
                    };
                    let stiffness = match face {
                        ContactFace::SolidSlot(slot) => {
                            let mut key = [prepared.nodes[0], prepared.nodes[1], prepared.nodes[2]];
                            key.sort_unstable();
                            debug_assert_eq!(solid_face_slots[&key].0, slot);
                            solid_face_slots[&key].1
                        }
                        ContactFace::ShellElement(id) => {
                            fixed_shells
                                .faces
                                .iter()
                                .find(|face| face.id == id)
                                .unwrap()
                                .stiffness
                        }
                    };
                    Ok(ContactSegment {
                        global_segment: index + 1,
                        face,
                        nodes: prepared.nodes,
                        stiffness,
                        prepared,
                    })
                })
                .collect()
        };
        let self_segments = prepare(&gap_inputs)?;
        let gap_segments: Vec<_> = self_segments
            .iter()
            .map(|s| MainGapSegment {
                nodes: s.prepared.nodes,
                solid: s.prepared.segment_type == 0,
            })
            .collect();
        let self_gaps = initial_shell_solid_secondary_gaps(
            &shell_half_thickness,
            &gap_segments,
            &first_nodes.keys().copied().collect::<Vec<_>>(),
            1.,
            1e30,
            true,
        )?;
        let mut self_contact = ContactMembership {
            id: 1,
            secondary: first_nodes.clone(),
            main: first_faces.clone(),
            secondary_gaps: self_gaps,
            segment_neighbors: ContactMembership::initialize_segment_neighbors(
                &self_segments,
                &model.nodes,
            )?,
            segments: self_segments,
            contact_vertices:
                sonium_fem::physics::solid::contact::type25_vertices::ContactVertices {
                    count: 0,
                    segments: Vec::new(),
                },
            contact_vertex_nodes: Vec::new(),
            boundary_corners: Vec::new(),
            cross_only: false,
        };
        self_contact.initialize_contact_vertices(&model.nodes)?;
        let mut two_surfaces = ContactMembership {
            id: 2,
            secondary: first_nodes,
            main: first_faces,
            secondary_gaps: BTreeMap::new(),
            segments: Vec::new(),
            segment_neighbors: Vec::new(),
            contact_vertices:
                sonium_fem::physics::solid::contact::type25_vertices::ContactVertices {
                    count: 0,
                    segments: Vec::new(),
                },
            contact_vertex_nodes: Vec::new(),
            boundary_corners: Vec::new(),
            cross_only: true,
        };
        for &node in fixed_shells.nodal_mass.keys() {
            two_surfaces
                .secondary
                .insert(node, SurfaceMembership::Second);
        }
        for face in &fixed_shells.faces {
            two_surfaces.main.insert(
                ContactFace::ShellElement(face.id),
                SurfaceMembership::Second,
            );
        }
        // SH2SURF25 adds the reverse side [2,1,4,3] before I25STI3.
        // Solid orientation affects its tags but not these zero solid gaps.
        for face in &fixed_shells.faces {
            gap_inputs.push(SurfaceSegment {
                nodes: face.nodes,
                source_type: 3,
                membership: SurfaceMembership::Second,
            });
        }
        two_surfaces.segments = prepare(&gap_inputs)?;
        two_surfaces.segment_neighbors =
            ContactMembership::initialize_segment_neighbors(&two_surfaces.segments, &model.nodes)?;
        two_surfaces.initialize_contact_vertices(&model.nodes)?;
        let gap_segments: Vec<_> = two_surfaces
            .segments
            .iter()
            .map(|s| MainGapSegment {
                nodes: s.prepared.nodes,
                solid: s.prepared.segment_type == 0,
            })
            .collect();
        two_surfaces.secondary_gaps = initial_shell_solid_secondary_gaps(
            &shell_half_thickness,
            &gap_segments,
            &two_surfaces.secondary.keys().copied().collect::<Vec<_>>(),
            1.,
            1e30,
            true,
        )?;
        let states = reference_volume
            .iter()
            .map(|&v| PointState {
                previous_volume: v,
                ..Default::default()
            })
            .collect();
        let mut assembly = Self {
            velocity: model.nodes.keys().map(|&n| (n, [0.; 3])).collect(),
            position: model.nodes,
            mass,
            solid_face_slots,
            contact_interfaces: [self_contact, two_surfaces],
            last_contact_erosion: ContactErosionUpdate::default(),
            fixed_shells,
            prescribed_translation,
            constrained_reference,
            solid_face_elements,
            deleted_elements: BTreeSet::new(),
            pending_nodal_tags: false,
            solid_contact_stiffness: nodal_stiffness
                .into_iter()
                .map(|(node, contribution)| contribution.stiffness().map(|k| (node, k)))
                .collect::<Result<_, _>>()?,
            states,
            surface: ErodingSurface::new(faces)?,
            connectivity,
            rigid_elements,
            ids,
            reference_volume,
            smoothing,
            failure: JohnsonExplicitFailure::new(
                JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 1e-20),
                0.,
            )?,
        };
        assembly.refresh_contact_boundaries()?;
        Ok(assembly)
    }

    /// Updates original solid contact activity after irreversible element deletion.
    ///
    /// Computes all changes before committing. Associated owners follow INSOL3D's
    /// greatest external element ID rule. New internal faces receive the stored
    /// stiffness magnitude and source orientation exactly once. Returned events
    /// still require impact cleanup and refreshed geometric bisectors before search.
    /// Call this entry point, not surface.erode, when advancing contact state.
    pub fn erode_elements(&mut self, elements: &[usize]) -> Result<ContactErosionUpdate, String> {
        let indices: BTreeMap<_, _> = self
            .ids
            .iter()
            .copied()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        if elements.iter().any(|id| !indices.contains_key(id)) {
            return Err("unknown original TYPE25 eroding element".into());
        }
        let mut deleted = self.deleted_elements.clone();
        deleted.extend(elements.iter().copied());
        let removed = deleted.len() - self.deleted_elements.len();
        if removed == 0 {
            return Ok(ContactErosionUpdate::default());
        }
        let mut events = ContactErosionUpdate {
            removed_elements: removed,
            ..Default::default()
        };
        let mut updates = Vec::new();
        for (interface_index, interface) in self.contact_interfaces.iter().enumerate() {
            for (segment_index, segment) in interface.segments.iter().enumerate() {
                let ContactFace::SolidSlot(slot) = segment.face else {
                    continue;
                };
                if segment.stiffness == 0. {
                    continue;
                }
                let owners = &self.solid_face_elements[slot];
                let remaining = owners.iter().filter(|id| !deleted.contains(id)).count();
                if remaining == 0 {
                    updates.push((interface_index, segment_index, segment.nodes, 0.));
                    events
                        .deactivated
                        .push((interface.id, segment.global_segment));
                } else if remaining == 1 && segment.stiffness < 0. {
                    let owner = *owners.last().ok_or("missing original TYPE25 owner")?;
                    let nodes = orient_activated_solid_segment(
                        segment.nodes,
                        &self.connectivity[indices[&owner]],
                        !deleted.contains(&owner),
                        &self.position,
                    )?;
                    updates.push((
                        interface_index,
                        segment_index,
                        nodes,
                        segment.stiffness.abs(),
                    ));
                    events
                        .activated
                        .push((interface.id, segment.global_segment));
                }
            }
        }
        // Repair against a proposed post-deletion snapshot before committing any
        // segment, adjacency, or topology state.
        let mut repaired = Vec::new();
        for (interface_index, interface) in self.contact_interfaces.iter().enumerate() {
            let mut proposed: Vec<_> = interface
                .segments
                .iter()
                .map(|s| RepairSegment {
                    global_segment: s.global_segment,
                    nodes: s.nodes,
                    active: s.stiffness > 0.,
                    solid: matches!(s.face, ContactFace::SolidSlot(_)),
                })
                .collect();
            for &(which, index, nodes, stiffness) in &updates {
                if which == interface_index {
                    proposed[index].nodes = nodes;
                    proposed[index].active = stiffness > 0.;
                }
            }
            let activated: Vec<_> = events
                .activated
                .iter()
                .filter(|&&(which, _)| which == interface.id)
                .map(|&(_, id)| id - 1)
                .collect();
            repaired.push(repair_solid_neighbors(
                &proposed,
                &self.position,
                &interface.segment_neighbors,
                &activated,
            )?);
        }
        let mut surface = self.surface.clone();
        surface.erode(elements)?;
        for (interface, segment, nodes, stiffness) in updates {
            let segment = &mut self.contact_interfaces[interface].segments[segment];
            segment.nodes = nodes;
            segment.stiffness = stiffness;
        }
        for (interface, neighbors) in self.contact_interfaces.iter_mut().zip(repaired) {
            interface.segment_neighbors = neighbors;
        }
        self.surface = surface;
        self.deleted_elements = deleted;
        self.pending_nodal_tags = true;
        Ok(events)
    }

    /// Returns exposed faces without renumbering slots after material erosion.
    ///
    /// The existing erosion topology supplies the surviving owner's winding.
    /// The source's stored reference stiffness is activated by absolute value;
    /// it is not recalculated from the surviving owner's deformed volume.
    pub fn solid_contact_faces(&self) -> Vec<SolidContactFace> {
        self.surface
            .exposed_faces()
            .map(|face| {
                let nodes: [usize; 3] = face.nodes.as_slice().try_into().expect("tetrahedral face");
                let mut key = nodes;
                key.sort_unstable();
                let (slot, stiffness) = self.solid_face_slots[&key];
                SolidContactFace {
                    slot,
                    element: face.element,
                    nodes,
                    stiffness: stiffness.abs(),
                }
            })
            .collect()
    }

    /// Sets prescribed positions and velocities at a caller-selected integration phase.
    ///
    /// IMPDISP/2 scales the unit linear curve by time 10 and displacement -25,
    /// hence x displacement -2.5*time throughout the original interval [0,5].
    /// The rigid body's other translations and all rotations are fixed, as
    /// are all shell obstacle DOFs. Free solid nodes are untouched. This does
    /// not advance free motion, assemble reactions, or account for drive work.
    /// Startup remains explicit: initialization has zero velocities; callers
    /// invoke this when their imposed-motion integration phase begins.
    ///
    /// # Errors
    /// Rejects times outside the original interval and missing constrained state.
    /// Errors leave all positions and velocities unchanged.
    pub fn enforce_original_motion(&mut self, time: f64) -> Result<(), String> {
        if !time.is_finite() || !(0. ..=5.).contains(&time) {
            return Err("TYPE25 motion time outside original interval".into());
        }
        if self
            .constrained_reference
            .keys()
            .any(|node| !self.position.contains_key(node) || !self.velocity.contains_key(node))
        {
            return Err("missing TYPE25 constrained nodal state".into());
        }
        for (&node, &reference) in &self.constrained_reference {
            let fixed = self.fixed_shells.nodal_mass.contains_key(&node);
            let velocity = if fixed { [0.; 3] } else { [-2.5, 0., 0.] };
            let mut position = reference;
            position[0] += velocity[0] * time;
            self.position.insert(node, position);
            self.velocity.insert(node, velocity);
        }
        Ok(())
    }

    /// Advances free motion and imposes original constraints with a discrete work balance.
    ///
    /// Forces are physical nodal forces, including contact reactions on shells
    /// and rigid slaves. `velocity_dt` is DT12; `dt` is the displacement DT2.
    /// `next_time` selects the prescribed displacement at the end of the step.
    /// Mass is retained after erosion. The massless rigid master is constrained
    /// but contributes no physical inertia. No material or contact state advances.
    ///
    /// # Errors
    /// Invalid intervals, incomplete nodal data, nonfinite inputs or overflow
    /// fail without changing positions or velocities.
    pub fn advance_original_motion(
        &mut self,
        forces: &BTreeMap<usize, [f64; 3]>,
        dt: f64,
        velocity_dt: f64,
        next_time: f64,
    ) -> Result<MotionBalance, &'static str> {
        if !dt.is_finite()
            || dt <= 0.
            || !velocity_dt.is_finite()
            || velocity_dt <= 0.
            || !next_time.is_finite()
            || !(0. ..=5.).contains(&next_time)
            || forces.keys().any(|node| !self.position.contains_key(node))
            || self
                .constrained_reference
                .keys()
                .any(|node| !self.position.contains_key(node))
        {
            return Err("invalid original motion step");
        }
        let mut balance = MotionBalance::default();
        let mut updates = Vec::with_capacity(self.position.len());
        for (&node, &position) in &self.position {
            let old = *self.velocity.get(&node).ok_or("missing motion velocity")?;
            let force = forces.get(&node).copied().unwrap_or([0.; 3]);
            let mass = *self
                .fixed_shells
                .nodal_mass
                .get(&node)
                .or_else(|| self.mass.get(&node))
                .ok_or("missing motion mass")?;
            if !mass.is_finite()
                || mass < 0.
                || position
                    .into_iter()
                    .chain(old)
                    .chain(force)
                    .any(|v| !v.is_finite())
            {
                return Err("invalid motion nodal data");
            }
            let constrained = self.constrained_reference.get(&node);
            if mass == 0. && constrained.is_none() {
                return Err("unconstrained massless original node");
            }
            let (new_position, velocity) = if let Some(&reference) = constrained {
                let fixed = self.fixed_shells.nodal_mass.contains_key(&node);
                let velocity = if fixed { [0.; 3] } else { [-2.5, 0., 0.] };
                let mut target = reference;
                target[0] += velocity[0] * next_time;
                (target, velocity)
            } else {
                // ACCELE multiplies force by reciprocal mass before VELOCITY.
                let velocity =
                    std::array::from_fn(|d| old[d] + velocity_dt * (force[d] * (1. / mass)));
                (
                    std::array::from_fn(|d| position[d] + dt * velocity[d]),
                    velocity,
                )
            };
            let impulse = std::array::from_fn::<_, 3, _>(|d| {
                mass * (velocity[d] - old[d]) - velocity_dt * force[d]
            });
            for d in 0..3 {
                let mean_velocity = 0.5 * (old[d] + velocity[d]);
                balance.kinetic_before += 0.5 * mass * old[d] * old[d];
                balance.kinetic_after += 0.5 * mass * velocity[d] * velocity[d];
                balance.force_work += velocity_dt * force[d] * mean_velocity;
                if constrained.is_some() {
                    balance.constraint_work += impulse[d] * mean_velocity;
                }
            }
            if constrained.is_some() {
                balance.constraint_impulses.insert(node, impulse);
            }
            if new_position
                .into_iter()
                .chain(velocity)
                .chain(impulse)
                .any(|v| !v.is_finite())
            {
                return Err("motion update overflow");
            }
            updates.push((node, new_position, velocity));
        }
        if [
            balance.kinetic_before,
            balance.kinetic_after,
            balance.force_work,
            balance.constraint_work,
        ]
        .into_iter()
        .any(|v| !v.is_finite())
        {
            return Err("motion balance overflow");
        }
        for (node, position, velocity) in updates {
            self.position.insert(node, position);
            self.velocity.insert(node, velocity);
        }
        Ok(balance)
    }

    /// Advances original material histories and assembles restoring forces.
    ///
    /// No contact, constraints or position update is performed here.
    /// Errors abort this mutated evolution; callers must not retry a failed step.
    pub fn assemble(&mut self, dt: f64, time: f64) -> Result<BTreeMap<usize, [f64; 3]>, String> {
        if !dt.is_finite() || dt <= 0. || !time.is_finite() {
            return Err("invalid TYPE25 material interval".into());
        }
        let mut geometries = Vec::new();
        let mut current = Vec::new();
        let activity: Vec<_> = self
            .states
            .iter()
            .zip(&self.rigid_elements)
            .map(|(s, rigid)| if *rigid { 0. } else { s.failure.activity() })
            .collect();
        for (i, nodes) in self.connectivity.iter().enumerate() {
            if activity[i] == 0. {
                // M2LAW multiplies stored stresses by the incoming OFF value.
                // Clear them on the first inactive cycle, after the final
                // fading-cycle forces/work have already been integrated.
                self.states[i].stress = [0.; 6];
                self.states[i].bulk_pressure = 0.;
                geometries.push(None);
                current.push(f64::NAN);
                continue;
            }
            let g = Tet4Geom::new(nodes.map(|n| self.position[&n])).map_err(|e| e.to_string())?;
            current.push(g.volume);
            geometries.push(Some(g));
        }
        let volume = self.smoothing.project(&current, &activity)?;
        let mut forces: BTreeMap<_, _> = self.position.keys().map(|&n| (n, [0.; 3])).collect();
        let mut eroded = Vec::new();
        for (i, geometry) in geometries.iter().enumerate() {
            let Some(g) = geometry else {
                continue;
            };
            let nodes = self.connectivity[i];
            let mut k = tet4_large_strain_kinematics(g, &nodes.map(|n| self.velocity[&n]), dt)?;
            let v = volume[i].unwrap();
            let s = &mut self.states[i];
            let compression = self.reference_volume[i] / v - 1.;
            // S4VOLN_M replaces the rate trace for incremental strain models.
            if time != 0. {
                let correction = (-(compression - s.compression) / dt
                    - k.strain_rate[..3].iter().sum::<f64>())
                    / 3.;
                for rate in &mut k.strain_rate[..3] {
                    *rate += correction;
                }
            }
            let old = s.stress;
            let law = ExplicitLaw2Solid::new(35. * activity[i], 0.15, 0.2, 0.6, 1e30)?;
            let update = law.update(
                k.rotate_stress(old)?,
                s.plastic_strain,
                k.strain_rate.map(|r| r * dt),
            )?;
            let pressure = (70. / 3.) * compression;
            // MQVISCB: volume-based length, QA squared, and no artificial
            // bulk viscosity once failure fading starts (OFF must equal one).
            let compression_rate = (-k.strain_rate[..3].iter().sum::<f64>()).max(0.);
            let length = v.powf(1. / 3.);
            let density = 2.7e-6 * self.reference_volume[i] / v;
            // M2LAW uses ONEP333 (=1.333), not exact 4/3, in the
            // sound speed supplied to MQVISCB. Preserve that source constant.
            let sound_speed = ((1.333 * 35. + 70. / 3.) / 2.7e-6_f64).sqrt();
            let bulk_pressure = if activity[i] == 1. {
                density
                    * compression_rate
                    * length
                    * (1.1_f64.powi(2) * compression_rate * length + 0.05 * sound_speed)
            } else {
                0.
            };
            s.stress = std::array::from_fn(|j| {
                (update.deviator[j] - if j < 3 { pressure } else { 0. }) * activity[i]
            });
            let average_volume = 0.5 * (v + s.previous_volume);
            // M2LAW adds this pressure work once to internal energy; the
            // separate viscous column below is a diagnostic, not extra energy.
            let viscous_work =
                -0.5 * (v - s.previous_volume) * (s.bulk_pressure + bulk_pressure) * activity[i];
            s.viscous_work += viscous_work;
            s.internal_work += viscous_work;
            s.bulk_pressure = bulk_pressure;
            s.internal_work += 0.5
                * dt
                * average_volume
                * activity[i]
                * (0..6)
                    .map(|j| (old[j] + s.stress[j]) * k.strain_rate[j])
                    .sum::<f64>();
            s.plastic_strain += update.plastic_increment;
            self.failure.advance(
                &mut s.failure,
                s.stress,
                update.plastic_increment,
                0.,
                0.,
                time,
            )?;
            s.compression = compression;
            s.previous_volume = v;
            // The current constitutive force uses the pre-failure-update activity.
            // A newly zero activity removes this element from the following cycle.
            for (slot, n) in nodes.into_iter().enumerate() {
                for d in 0..3 {
                    forces.get_mut(&n).unwrap()[d] -= v
                        * (0..6)
                            .map(|j| {
                                g.b_matrix[j * 12 + slot * 3 + d]
                                    * (s.stress[j] - if j < 3 { bulk_pressure } else { 0. })
                            })
                            .sum::<f64>();
                }
            }
            if s.failure.activity() == 0. {
                eroded.push(self.ids[i]);
            }
        }
        // MMAIN schedules TAGOFF3N only on a positive-to-zero transition.
        // That pass also marks all currently fading solids inactive; its
        // GLOBAL_ELEM_INDEX then drives FIND_SURFACE_INTER main-face removal.
        // Material fading continues independently of contact-surface activity.
        if !eroded.is_empty() {
            let contact_inactive: Vec<_> = self
                .ids
                .iter()
                .zip(&self.states)
                .filter(|(_, state)| state.failure.activity() < 1.)
                .map(|(&id, _)| id)
                .collect();
            self.last_contact_erosion = self.erode_elements(&contact_inactive)?;
            // A fading solid may already have lost contact faces during an
            // earlier pass. Its later zero transition still schedules tags.
            self.pending_nodal_tags = true;
        } else {
            self.last_contact_erosion = ContactErosionUpdate::default();
        }
        if forces.values().flatten().any(|x| !x.is_finite()) {
            return Err("nonfinite TYPE25 material force".into());
        }
        Ok(forces)
    }
}
