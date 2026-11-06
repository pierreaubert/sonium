//! Portable resolved rear-fluid study settings, meshes and pressure fields.

// Rust guideline compliant 2026-02-21

use crate::{geometry_preview::GeometryPreview, passive_result::PassiveSystemSweep};
use serde::{Deserialize, Serialize};

/// Largest admitted sparse pressure space per connected chamber.
/// This input bound admits two uniform refinements of the canonical LF mesh.
pub const MAX_INTERIOR_PRESSURE_NODES: usize = 50_000;
/// Largest admitted tetrahedron count per connected chamber.
pub const MAX_INTERIOR_TETRAHEDRA: usize = 250_000;

fn linear_pressure_degree() -> u8 {
    1
}
fn is_linear_pressure_degree(degree: &u8) -> bool {
    *degree == 1
}
fn is_false(value: &bool) -> bool {
    !*value
}

/// Geometry-graded edge lengths for conforming midpoint bisection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradedInteriorMeshConfig {
    /// Largest tetrahedron edge anywhere in the fluid, in meters.
    pub max_edge_m: f64,
    /// Target edge at source rims and sharp solid/tube edges, in meters.
    pub min_interface_edge_m: f64,
    /// Linear increase of target size per meter from the original feature edges.
    pub growth_rate: f64,
    /// Hard number of global edge-star bisections per chamber.
    pub max_bisections: usize,
}

impl GradedInteriorMeshConfig {
    /// Check finite positive sizes, bounded grading, and the work limit.
    pub fn is_valid(self) -> bool {
        self.max_edge_m.is_finite()
            && self.min_interface_edge_m.is_finite()
            && self.min_interface_edge_m > 0.0
            && self.min_interface_edge_m <= self.max_edge_m
            && self.growth_rate.is_finite()
            && self.growth_rate > 0.0
            && self.growth_rate <= 1.0
            && (1..=100_000).contains(&self.max_bisections)
    }
}

/// Feature-resolution and resource limits for the layered reference family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalInteriorMeshConfig {
    /// Use finite reference-effort coupling instead of inverting the bare cavity.
    #[serde(default, skip_serializing_if = "is_false")]
    pub reference_mobility: bool,
    /// Pressure polynomial degree: linear (1) or affine quadratic (2).
    #[serde(
        default = "linear_pressure_degree",
        skip_serializing_if = "is_linear_pressure_degree"
    )]
    pub pressure_degree: u8,
    /// Uniform planar and axial refinement, preserving the original polygons.
    #[serde(default)]
    pub uniform_refinement_levels: u8,
    /// Optional conforming local refinement of the fixed polygonal domain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_refinement: Option<GradedInteriorMeshConfig>,
    /// Regular polygon sides for every circular aperture and tube boundary.
    pub circle_segments: usize,
    /// Largest axial layer spacing, in meters; physical depth planes are exact.
    pub max_axial_step_m: f64,
    /// Largest edge spacing along rectangular boundaries, in meters.
    /// Interior planar edges can be longer and are reported separately.
    pub rectangle_edge_step_m: f64,
    /// Hard per-chamber allocation bound, including provisional unused nodes.
    pub max_nodes_per_chamber: usize,
    /// Hard per-chamber tetrahedron allocation bound.
    pub max_tetrahedra_per_chamber: usize,
}

impl Default for CanonicalInteriorMeshConfig {
    fn default() -> Self {
        Self {
            reference_mobility: false,
            pressure_degree: 1,
            uniform_refinement_levels: 0,
            local_refinement: None,
            circle_segments: 24,
            max_axial_step_m: 0.15,
            rectangle_edge_step_m: 0.15,
            max_nodes_per_chamber: 4096,
            max_tetrahedra_per_chamber: 30000,
        }
    }
}

/// One chamber's actual volume connectivity in the retained geometry node order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorChamberMesh {
    /// Canonical chamber identity.
    pub chamber_id: String,
    /// Prepared mesh fingerprint, matching the network load.
    pub geometry_fingerprint: String,
    /// First node in the combined geometry.
    pub node_start: usize,
    /// Number of contiguous chamber nodes.
    pub node_count: usize,
    /// Positive tetrahedra using combined geometry node indices.
    pub tetrahedra: Vec<[usize; 4]>,
    /// Optional P2 connectivity, one ten-node cell per corner tetrahedron.
    /// Vertices are followed by edges 01, 02, 03, 12, 13, 23.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadratic_tetrahedra: Option<Vec<[usize; 10]>>,
}

/// Canonical edge ordering after the four vertices of an affine P2 tetrahedron.
pub const QUADRATIC_TETRAHEDRON_EDGES: [(usize, usize); 6] =
    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// Subdivide the four straight P2 traces into display triangles.
pub fn quadratic_boundary_triangles(tet: [usize; 10]) -> [[usize; 3]; 16] {
    let faces = [
        [0, 2, 1, 5, 7, 4],
        [0, 1, 3, 4, 8, 6],
        [0, 3, 2, 6, 9, 5],
        [1, 2, 3, 7, 9, 8],
    ];
    std::array::from_fn(|i| {
        let triangle = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]][i % 4];
        triangle.map(|j| tet[faces[i / 4][j]])
    })
}

impl InteriorChamberMesh {
    /// Evaluate the retained P1 or P2 complex pressure at a physical point.
    ///
    /// Uses the original affine tetrahedron, preserving the quadratic field
    /// between edge nodes instead of interpolating a linear display subdivision.
    ///
    /// # Errors
    /// Rejects unknown cells, invalid arrays, degenerate cells, outside points,
    /// or nonfinite values. Coordinates and pressures use combined node order.
    pub fn pressure_at(
        &self,
        cell: usize,
        point: [f64; 3],
        nodes: &[[f64; 3]],
        pressure: &[[f64; 2]],
    ) -> Result<[f64; 2], String> {
        let tet = self.tetrahedra.get(cell).ok_or("unknown pressure cell")?;
        if point.iter().any(|v| !v.is_finite()) || tet.iter().any(|&i| i >= nodes.len()) {
            return Err("invalid pressure interpolation point/nodes".into());
        }
        let [a, b, c, d] = tet.map(|i| nodes[i]);
        let difference = |x: [f64; 3], y: [f64; 3]| std::array::from_fn::<_, 3, _>(|i| x[i] - y[i]);
        let determinant = |u: [f64; 3], v: [f64; 3], w: [f64; 3]| {
            u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
                + u[2] * (v[0] * w[1] - v[1] * w[0])
        };
        let (u, v, w, r) = (
            difference(b, a),
            difference(c, a),
            difference(d, a),
            difference(point, a),
        );
        let det = determinant(u, v, w);
        if !det.is_finite() || det <= 0.0 {
            return Err("nonpositive pressure interpolation cell".into());
        }
        let mut lambda = [
            0.0,
            determinant(r, v, w) / det,
            determinant(u, r, w) / det,
            determinant(u, v, r) / det,
        ];
        lambda[0] = 1.0 - lambda[1..].iter().sum::<f64>();
        if lambda
            .iter()
            .any(|x| !x.is_finite() || *x < -1e-8 || *x > 1.0 + 1e-8)
        {
            return Err("pressure point lies outside its tetrahedron".into());
        }
        let mut value = [0.0; 2];
        let mut add = |id: usize, weight: f64| -> Result<(), String> {
            let p = pressure
                .get(id)
                .ok_or("pressure connectivity exceeds field array")?;
            for i in 0..2 {
                value[i] += weight * p[i];
            }
            Ok(())
        };
        if let Some(quadratic) = &self.quadratic_tetrahedra {
            let q = quadratic
                .get(cell)
                .ok_or("missing quadratic pressure cell")?;
            if q[..4] != tet[..] {
                return Err("quadratic pressure corners disagree".into());
            }
            for i in 0..4 {
                add(q[i], lambda[i] * (2.0 * lambda[i] - 1.0))?;
            }
            for (i, &(a, b)) in QUADRATIC_TETRAHEDRON_EDGES.iter().enumerate() {
                add(q[i + 4], 4.0 * lambda[a] * lambda[b])?;
            }
        } else {
            for i in 0..4 {
                add(tet[i], lambda[i])?;
            }
        }
        if value.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite interpolated pressure".into());
        }
        Ok(value)
    }
}

/// One frequency's coherent RMS nodal pressure and basis checks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorPressurePoint {
    /// Frequency in hertz, matching the network.
    pub frequency_hz: f64,
    /// Pressure in RMS pascals in combined geometry node order, exp(+i omega t).
    pub nodal_pressure_rms_pa: Vec<[f64; 2]>,
    /// Maximum true unit-flow FEM equation residual over every chamber.
    pub maximum_basis_relative_residual: f64,
    /// Maximum integrated unit-flow continuity error over every chamber.
    pub maximum_basis_continuity_error: f64,
    /// Maximum raw unit-flow reciprocity defect over every chamber.
    pub maximum_basis_reciprocity_defect: f64,
}

/// A reopenable coupled passive-circuit and resolved rear-fluid study result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorSystemResult {
    /// Result contract version.
    pub schema_version: u32,
    /// Actual implemented physical model.
    pub model: String,
    /// Resolved study identity selected by the user.
    pub study_id: String,
    /// Passive circuit study supplying drive, grid and switch settings.
    pub system_study_id: String,
    /// Exact prepared boundary geometry, names and scientific snapshot hash.
    pub geometry: GeometryPreview,
    /// Actual chamber tetrahedra for interior sections and field validation.
    pub chambers: Vec<InteriorChamberMesh>,
    /// Coupled network, exact rear loads, actual interface pressures and powers.
    pub network: PassiveSystemSweep,
    /// Coherent pressure fields in network frequency order.
    pub points: Vec<InteriorPressurePoint>,
}

impl InteriorSystemResult {
    /// Validate bounded field arrays and exact mesh/load/frequency identities.
    ///
    /// # Errors
    /// Rejects invalid versions, geometry, node/connectivity ranges, nonfinite
    /// fields or numerical gates, and mismatched chamber/load/point identities.
    pub fn validate(&self) -> Result<(), String> {
        self.geometry.inspect()?;
        let n = self.geometry.geometry.nodes_m.len();
        let load = self
            .network
            .interior_load
            .as_ref()
            .ok_or("missing resolved rear load")?;
        if self.schema_version != 1
            || self.model.is_empty()
            || self.study_id.is_empty()
            || self.system_study_id.is_empty()
            || !self.geometry.interior_fluid
            || self.geometry.requested_study_id != self.study_id
            || !(2..=64).contains(&self.points.len())
            || self.points.len() != self.network.points.len()
            || self.points.len() != load.points.len()
            || self.chambers.is_empty()
            || self.chambers.len() != load.chamber_geometry_fingerprints.len()
            || self.chambers.len() > 64
            || n.saturating_mul(self.points.len()) > 4_000_000
        {
            return Err("invalid resolved interior result identities or resource bounds".into());
        }
        let mut offset = 0;
        let mut seen = std::collections::BTreeSet::new();
        for chamber in &self.chambers {
            if !seen.insert(&chamber.chamber_id)
                || chamber.node_start != offset
                || !(4..=MAX_INTERIOR_PRESSURE_NODES).contains(&chamber.node_count)
                || chamber.tetrahedra.is_empty()
                || chamber.tetrahedra.len() > MAX_INTERIOR_TETRAHEDRA
                || load.chamber_geometry_fingerprints.get(&chamber.chamber_id)
                    != Some(&chamber.geometry_fingerprint)
            {
                return Err("invalid interior chamber mesh identity or node range".into());
            }
            offset = offset
                .checked_add(chamber.node_count)
                .ok_or("interior node overflow")?;
            if offset > n {
                return Err("interior node range exceeds retained geometry".into());
            }
            let mut volume = 0.0;
            for tet in &chamber.tetrahedra {
                if tet.iter().any(|i| *i < chamber.node_start || *i >= offset)
                    || tet.iter().collect::<std::collections::BTreeSet<_>>().len() != 4
                {
                    return Err("invalid interior tetrahedron connectivity".into());
                }
                let [a, b, c, d] = tet.map(|i| self.geometry.geometry.nodes_m[i]);
                let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
                let v: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
                let w: [f64; 3] = std::array::from_fn(|i| d[i] - a[i]);
                let determinant = u[0] * (v[1] * w[2] - v[2] * w[1])
                    - u[1] * (v[0] * w[2] - v[2] * w[0])
                    + u[2] * (v[0] * w[1] - v[1] * w[0]);
                if !determinant.is_finite() || determinant <= 0.0 {
                    return Err("nonpositive interior tetrahedron volume".into());
                }
                volume += determinant / 6.0;
            }
            if let Some(quadratic) = &chamber.quadratic_tetrahedra {
                if quadratic.len() != chamber.tetrahedra.len() {
                    return Err("quadratic pressure cell count differs from corner mesh".into());
                }
                let corners: std::collections::BTreeSet<_> =
                    chamber.tetrahedra.iter().flatten().copied().collect();
                let mut edges = std::collections::BTreeMap::new();
                let mut midpoint_edges = std::collections::BTreeMap::new();
                let mut used = corners.clone();
                for (q, tet) in quadratic.iter().zip(&chamber.tetrahedra) {
                    if q[..4] != tet[..]
                        || q.iter().any(|i| *i < chamber.node_start || *i >= offset)
                        || q.iter().collect::<std::collections::BTreeSet<_>>().len() != 10
                    {
                        return Err("invalid quadratic pressure connectivity".into());
                    }
                    for (i, &(a, b)) in QUADRATIC_TETRAHEDRON_EDGES.iter().enumerate() {
                        let mut edge = [q[a], q[b]];
                        edge.sort_unstable();
                        let midpoint = q[4 + i];
                        if corners.contains(&midpoint)
                            || edges
                                .insert(edge, midpoint)
                                .is_some_and(|old| old != midpoint)
                            || midpoint_edges
                                .insert(midpoint, edge)
                                .is_some_and(|old| old != edge)
                            || (0..3).any(|axis| {
                                (self.geometry.geometry.nodes_m[midpoint][axis]
                                    - 0.5
                                        * (self.geometry.geometry.nodes_m[edge[0]][axis]
                                            + self.geometry.geometry.nodes_m[edge[1]][axis]))
                                    .abs()
                                    > 1e-12
                            })
                        {
                            return Err(
                                "quadratic pressure nodes must share affine edge midpoints".into(),
                            );
                        }
                        used.insert(midpoint);
                    }
                }
                if used.len() != chamber.node_count {
                    return Err("unused quadratic pressure nodes".into());
                }
            }
            let expected = *load
                .chamber_fluid_volumes_m3
                .get(&chamber.chamber_id)
                .ok_or("missing interior fluid volume")?;
            if !expected.is_finite()
                || expected <= 0.0
                || !volume.is_finite()
                || (volume - expected).abs() > 1e-8 * expected
            {
                return Err("interior mesh volume disagrees with retained rear load".into());
            }
        }
        if offset != n {
            return Err("interior chamber ranges do not cover geometry nodes".into());
        }
        for ((p, network), rear) in self
            .points
            .iter()
            .zip(&self.network.points)
            .zip(&load.points)
        {
            if let Some(reference) = &rear.reference_mobility {
                reference.validate(&load.source_chamber_ids)?;
                if !rear.impedance_pa_s_per_m3.is_empty()
                    || !rear.chamber_mean_pressure_per_flow.is_empty()
                {
                    return Err("ambiguous reference/impedance pressure result".into());
                }
            }
            if !p.frequency_hz.is_finite()
                || p.frequency_hz <= 0.0
                || p.frequency_hz != network.frequency_hz
                || p.frequency_hz != rear.frequency_hz
                || p.nodal_pressure_rms_pa.len() != n
                || p.nodal_pressure_rms_pa
                    .iter()
                    .flatten()
                    .any(|v| !v.is_finite())
                || [
                    p.maximum_basis_relative_residual,
                    p.maximum_basis_continuity_error,
                    p.maximum_basis_reciprocity_defect,
                ]
                .into_iter()
                .any(|v| !v.is_finite() || !(0.0..=1e-8).contains(&v))
            {
                return Err("invalid interior pressure field or numerical basis gate".into());
            }
        }
        Ok(())
    }
}
