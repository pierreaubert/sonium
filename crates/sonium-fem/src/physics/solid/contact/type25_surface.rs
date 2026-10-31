//! Retained topology and current geometry of a closed TYPE25 solid surface.
//!
//! Connects source-validated initial adjacency, f32 bisectors, projection,
//! cone tests and force geometry. Face order is explicit. This object does
//! not select impacts, assign gaps/stiffness, or update topology after erosion.

// Rust guideline compliant 2026-02-21
use super::{
    type25_geometry::{SolidTriangleInput, TriangleGeometry, solid_triangle},
    type25_neighbors::{TriangleNeighbor, initial_solid_triangle_neighbors},
    type25_normals::{shared_edge_bisector, triangle_geometry_bisectors, triangle_normal},
    type25_projection::{SolidCandidateProjection, project_solid_candidate},
};
use std::collections::BTreeMap;

/// Geometric evaluation of one selected face and secondary point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedSolidCandidate {
    pub nodes: [usize; 3],
    pub projection: SolidCandidateProjection,
    pub geometry: TriangleGeometry,
}
impl SelectedSolidCandidate {
    /// Returns geometric penetration after the solid edge-cone rejection test.
    ///
    /// This precedes INACTI=5 history adjustment and impact-owner selection.
    pub fn penetration_after_cone(&self) -> f64 {
        if self.projection.cone_allows_contact() {
            self.geometry.penetration
        } else {
            0.
        }
    }
}

/// Closed, ordered triangle topology with current source-precision geometry.
#[derive(Debug, Clone)]
pub struct ClosedSolidSurface {
    faces: Vec<[usize; 3]>,
    neighbors: Vec<[TriangleNeighbor; 3]>,
    vertices: Vec<[[f64; 3]; 3]>,
    bisectors: Vec<[[f32; 3]; 3]>,
}

impl ClosedSolidSurface {
    /// Initializes adjacency once, preserving the supplied face order.
    ///
    /// # Errors
    /// Rejects invalid geometry/connectivity and free edges. Free-edge geometry
    /// and erosion-time neighbor changes require separate source rules.
    pub fn new(
        faces: Vec<[usize; 3]>,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<Self, &'static str> {
        let neighbors = initial_solid_triangle_neighbors(&faces, positions)?;
        if neighbors.iter().flatten().any(Option::is_none) {
            return Err("TYPE25 surface requires closed selected adjacency");
        }
        let mut result = Self {
            faces,
            neighbors,
            vertices: Vec::new(),
            bisectors: Vec::new(),
        };
        result.update_positions(positions)?;
        Ok(result)
    }

    /// Returns face connectivity in the preserved input order.
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    /// Returns initial selected neighbors; deformation does not re-pair edges.
    pub fn neighbors(&self) -> &[[TriangleNeighbor; 3]] {
        &self.neighbors
    }

    /// Recomputes current normals and bisectors without changing adjacency.
    ///
    /// # Errors
    /// Rejects missing/invalid nodes, degenerate source-precision faces and
    /// arithmetic overflow. Failure leaves the prior geometry intact.
    pub fn update_positions(
        &mut self,
        positions: &BTreeMap<usize, [f64; 3]>,
    ) -> Result<(), &'static str> {
        let mut vertices = Vec::with_capacity(self.faces.len());
        let mut normals = Vec::with_capacity(self.faces.len());
        for face in &self.faces {
            let mut points = [[0.; 3]; 3];
            for i in 0..3 {
                points[i] = *positions
                    .get(&face[i])
                    .ok_or("missing TYPE25 surface node")?;
            }
            normals.push(triangle_normal(points)?);
            vertices.push(points);
        }
        let mut bisectors = Vec::with_capacity(self.faces.len());
        for (face, neighbors) in self.neighbors.iter().enumerate() {
            let mut edges = [[0.; 3]; 3];
            for (edge, neighbor) in neighbors.iter().enumerate() {
                let (other, _) = neighbor.ok_or("missing TYPE25 retained neighbor")?;
                edges[edge] = shared_edge_bisector(normals[face], normals[other])?;
            }
            bisectors.push(edges);
        }
        self.vertices = vertices;
        self.bisectors = bisectors;
        Ok(())
    }

    /// Evaluates one selected face with original zero-secondary-gap solid rules.
    ///
    /// Nodal gaps and maximum gap come from interface setup. This function does
    /// not infer material stiffness, exclude adjacent secondary nodes, choose
    /// the winning face, or establish impact history. Radius/load gap offsets
    /// are zero, as in the original TYPE25 solid miniqa branch.
    ///
    /// # Errors
    /// Rejects an invalid face index and invalid projection/geometry inputs.
    pub fn sample(
        &self,
        face: usize,
        secondary: [f64; 3],
        nodal_gaps: [f64; 3],
        maximum_gap: f64,
    ) -> Result<SelectedSolidCandidate, &'static str> {
        let nodes = *self.faces.get(face).ok_or("unknown TYPE25 surface face")?;
        let vertices = self.vertices[face];
        let edges = self.bisectors[face];
        let projection = project_solid_candidate(
            vertices,
            secondary,
            edges.map(|e| e.map(f64::from)),
            [true; 3],
        )?;
        let geometry = solid_triangle(SolidTriangleInput {
            vertices,
            secondary,
            projected_coordinates: projection.projection.closest_coordinates,
            nodal_gaps,
            maximum_gap,
            edge_bisectors: triangle_geometry_bisectors(edges)?,
        })?;
        Ok(SelectedSolidCandidate {
            nodes,
            projection,
            geometry,
        })
    }
}
