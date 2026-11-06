//! Resolved axisymmetric guide/phase-plug FEM with explicit mouth models.
//!
//! The complete meridional pressure field is solved, including radial variation
//! and scattering around the ring. Mouth options include local matching, a
//! multimode rigid duct, and coupled Rayleigh radiation into an infinitely baffled
//! half-space. Finite-cabinet radiation remains a separate model.
//! This component reference cannot certify cabinet directivity or JBL geometry.

// Rust guideline compliant 2026-10-09

mod duct;
mod radiation;

#[doc(inline)]
pub use radiation::{BaffledRadiationPoint, BaffledRadiationPolicy};

use crate::spline::CubicSpline;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use sonium_fem::{
    assembly::{assemble_axi_boundary_mass, assemble_bilinear},
    basis::PolynomialDegree,
    mesh::{ElementType, Mesh, Point},
    physics::acoustics::pressure::axisymmetric::{AxiLaplacianForm, AxiMassForm},
    spaces::{FunctionSpace, H1Space},
};
use sonium_sim_speaker_modeling::ProductWaveguideDesign;
use sonium_solvers::{
    dense::DenseMatrix,
    direct::{
        Ordering, SparseDirectConfig, SparseDirectMethod, factorize_sparse_configured, lu_factorize,
    },
    sparse::CsrMatrix,
};
use std::f64::consts::TAU;

// Positive markers retained in the exported meridional mesh.
const SOURCE: i32 = 1;
const MOUTH: i32 = 2;
const WALL: i32 = 3;
const RING: i32 = 4;
const CENTRAL: i32 = 5;
const AXIS: i32 = 6;
// A component reference only; no change to any production BEM storage limits.
const MAX_NODES: usize = 900;

/// Explicit linear algebra and capacity policy; legacy studies remain dense.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case", deny_unknown_fields)]
pub enum GuideLinearSolver {
    /// Existing bounded dense LU with at most 900 prepared nodes.
    #[default]
    DenseReference,
    /// Exact sparse LU; reported factor payload is checked after numeric factorization.
    SparseLu {
        /// Preallocation node limit, at most 65536.
        max_prepared_nodes: usize,
        /// Maximum accepted reported factor bytes, at most 512 MiB; not a peak-RSS limit.
        max_factor_bytes: usize,
    },
}
impl GuideLinearSolver {
    fn is_dense(&self) -> bool {
        matches!(self, Self::DenseReference)
    }
    fn node_limit(&self) -> Result<usize, String> {
        match self {
            Self::DenseReference => Ok(MAX_NODES),
            Self::SparseLu {
                max_prepared_nodes,
                max_factor_bytes,
            } => {
                // Explicitly bound this component's sparse reference, independently
                // of all product BEM limits and operating-system process memory.
                if !(1..=65536).contains(max_prepared_nodes)
                    || !(1..=512 * 1024 * 1024).contains(max_factor_bytes)
                {
                    return Err("Invalid sparse guide policy: 1..65536 nodes and 1..512 MiB reported factor bytes required".into());
                }
                Ok(*max_prepared_nodes)
            }
        }
    }
}

/// Explicit mouth model, including infinite rigid-baffle half-space radiation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum GuideMouthTermination {
    /// Legacy local normal-incidence impedance rho*c.
    #[default]
    LocalMatched,
    /// Semi-infinite uniform rigid duct with the mouth's circular/annular cross-section.
    UniformRigidDuct {
        /// Dense transverse eigensystem budget, between 2 and 256 pressure DOFs.
        max_transverse_dofs: usize,
    },
    /// Coupled annular aperture radiating into a half-space behind an infinite rigid baffle.
    InfiniteRigidBaffle {
        /// Explicit aperture cubature, output-angle and resource policy.
        quadrature: BaffledRadiationPolicy,
    },
}
impl GuideMouthTermination {
    fn is_local(&self) -> bool {
        matches!(self, Self::LocalMatched)
    }
}

/// Complete discrete radial basis for the declared uniform rigid continuation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuideDuctModes {
    /// Global mouth pressure indices in basis order.
    pub node_indices: Vec<usize>,
    /// Inner and outer continuation radii, in meters.
    pub radial_bounds_m: [f64; 2],
    /// Sorted transverse eigenvalues; the constant mode is exactly zero.
    pub transverse_wavenumber_squared_per_m2: Vec<f64>,
    /// Real mass-orthonormal pressure vectors, one vector per mode.
    pub pressure_shapes: Vec<Vec<f64>>,
    /// Radial mass matrix times each pressure vector, with no 2*pi factor.
    pub mass_weighted_shapes: Vec<Vec<f64>>,
    /// Maximum normalized K*phi-lambda*M*phi residual.
    pub maximum_eigenpair_residual: f64,
    /// Maximum absolute defect in phi^T*M*phi=I.
    pub maximum_mass_orthogonality_defect: f64,
}

/// Actual linear-algebra storage diagnostics; these are not process memory measurements.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuideSolverDiagnostics {
    /// Backend actually executed, never an automatic fallback.
    pub backend: String,
    /// Prepared source-matrix stored entry count, including explicit zeros if any.
    pub matrix_entries: usize,
    /// Actual source-matrix numeric/index array payload bytes.
    pub matrix_payload_bytes: usize,
    /// Factor entry count reported by the sparse solver, absent for legacy dense LU.
    pub factor_entries: Option<usize>,
    /// Reported sparse factor bytes; excludes temporary workspaces and process/runtime overhead.
    pub reported_factor_bytes: Option<usize>,
    /// Declared acceptance bound checked after numeric factorization, absent for dense LU.
    pub factor_budget_bytes: Option<usize>,
}

fn default_pressure_degree() -> usize {
    1
}
fn is_linear_pressure_degree(degree: &usize) -> bool {
    *degree == 1
}

/// Immutable component study with prescribed planar source velocity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisymmetricGuideStudy {
    /// Explicit mouth termination; omitted local matching preserves old study JSON.
    #[serde(default, skip_serializing_if = "GuideMouthTermination::is_local")]
    pub mouth_termination: GuideMouthTermination,
    /// Product-owned guide and optional phase-plug geometry.
    pub guide: ProductWaveguideDesign,
    /// Uniform axial intervals; feature events are inserted exactly.
    pub axial_cells: usize,
    /// Radial intervals per band; three bands with a ring, one equally resolved band otherwise.
    pub radial_cells_per_band: usize,
    /// Air density in kg/m³.
    pub air_density_kg_per_m3: f64,
    /// Sound speed in m/s.
    pub sound_speed_m_per_s: f64,
    /// True for exact rigid walls; otherwise use the product's real specific resistance.
    pub rigid_walls: bool,
    /// Uniform planar source velocity, complex RMS exp(+iωt), in m/s.
    pub source_velocity_rms_m_per_s: [f64; 2],
    /// Explicit solved frequency grid, in hertz.
    pub frequencies_hz: Vec<f64>,
    /// Explicit linear solver/capacity policy; absent retains the legacy dense path.
    #[serde(default, skip_serializing_if = "GuideLinearSolver::is_dense")]
    pub solver: GuideLinearSolver,
    /// Pressure degree one or two; P2 adds affine edge midpoints without moving the geometry.
    #[serde(
        default = "default_pressure_degree",
        skip_serializing_if = "is_linear_pressure_degree"
    )]
    pub pressure_degree: usize,
}

/// One solved component state; all complex values use RMS exp(+iωt).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisymmetricGuidePoint {
    /// Coupled aperture velocity/load and half-space far field; absent for older mouth models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baffled_radiation: Option<BaffledRadiationPoint>,
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Original meridional nodal pressures, in pascals.
    pub pressure_rms_pa: Vec<[f64; 2]>,
    /// Area-average source pressure divided by inward source volume flow, Pa s/m³.
    pub input_impedance_pa_s_per_m3: [f64; 2],
    /// Area-average mouth pressure divided by source velocity, Pa s/m.
    pub mouth_pressure_per_source_velocity_pa_s_per_m: [f64; 2],
    /// Positive power entering the fluid at the prescribed source, in watts.
    pub source_power_w: f64,
    /// Power leaving through the declared mouth termination, in watts.
    pub mouth_power_w: f64,
    /// Dissipation in the declared resistive walls, in watts.
    pub wall_power_w: f64,
    /// Relative RMS-work closure; numerical identity, not accuracy qualification.
    pub relative_power_closure: f64,
    /// Independently recomputed assembled-equation residual norm.
    pub relative_residual: f64,
    /// Executed backend/storage diagnostics, absent only in older saved results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_solver: Option<GuideSolverDiagnostics>,
}

/// Original inputs, actual body-fitted mesh and resolved pressure states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisymmetricGuideResult {
    /// Actual transverse basis, absent for legacy local matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duct_modes: Option<GuideDuctModes>,
    /// Current result version, one.
    pub schema_version: u32,
    /// Exact declared scientific study.
    pub study: AxisymmetricGuideStudy,
    /// Actual meridional fluid mesh, coordinates [radius, axial position, zero].
    pub mesh: Mesh,
    /// Full revolved fluid volume of the piecewise-linear meridional mesh, in m³.
    pub fluid_volume_m3: f64,
    /// Actual planar source area, in m².
    pub source_area_m2: f64,
    /// Actual matched mouth area, in m².
    pub mouth_area_m2: f64,
    /// Smallest declared radial fluid clearance at prepared mesh stations, in meters.
    pub minimum_sampled_clearance_m: f64,
    /// Solved complex pressure states; partial successful sweeps are not returned.
    pub points: Vec<AxisymmetricGuidePoint>,
    /// Explicit model, termination and qualification limitations.
    pub assumptions: Vec<String>,
}

fn radius(spline: &CubicSpline, z: f64, depth: f64) -> f64 {
    spline.evaluate(1. - z / depth)
}
fn inner(study: &AxisymmetricGuideStudy, z: f64) -> Result<f64, String> {
    study
        .guide
        .phase_plug
        .as_ref()
        .map_or(Ok(0.), |p| p.radius_at(z, study.guide.depth_m))
}

// The general FEM legacy boundary-mass helper is P1-only. This component's
// P2 geometry is affine: three-point Gauss integrates r*N_i*N_j (degree 5)
// exactly on each straight quadratic edge. All source, termination and RMS
// work integrals use the same full edge matrix, including midpoint DOFs.
fn guide_boundary_mass(
    mesh: &Mesh,
    degree: PolynomialDegree,
    marker: i32,
) -> Result<sonium_fem::assembly::MassMatrix, String> {
    if degree == PolynomialDegree::P1 {
        return Ok(assemble_axi_boundary_mass(mesh, degree, marker));
    }
    let mut matrix = sonium_fem::assembly::MassMatrix::new(mesh.nodes.len());
    let offset = (3_f64 / 5.).sqrt();
    let quadrature = [
        ((1. - offset) / 2., 5. / 18.),
        (0.5, 4. / 9.),
        ((1. + offset) / 2., 5. / 18.),
    ];
    for edge in mesh.boundaries.iter().filter(|b| b.marker == marker) {
        if edge.nodes.len() != 3 {
            return Err("Quadratic guide boundary requires two endpoints and a midpoint".into());
        }
        let a = mesh.nodes[edge.nodes[0]];
        let b = mesh.nodes[edge.nodes[1]];
        let mid = mesh.nodes[edge.nodes[2]];
        let length = (b.x - a.x).hypot(b.y - a.y);
        if length <= 0.
            || !length.is_finite()
            || ((mid.x - (a.x + b.x) / 2.).hypot(mid.y - (a.y + b.y) / 2.)) > 1e-12 * length
        {
            return Err("Quadratic guide boundary must remain affine and nondegenerate".into());
        }
        for (t, weight) in quadrature {
            let shape = [
                (1. - t) * (1. - 2. * t),
                t * (2. * t - 1.),
                4. * t * (1. - t),
            ];
            let weighted_radius = length * weight * (a.x * (1. - t) + b.x * t);
            for i in 0..3 {
                for j in 0..3 {
                    matrix.add(
                        edge.nodes[i],
                        edge.nodes[j],
                        weighted_radius * shape[i] * shape[j],
                    );
                }
            }
        }
    }
    Ok(matrix)
}

impl AxisymmetricGuideStudy {
    /// Prepares a conforming fluid mesh with exact ring cap and tip stations.
    ///
    /// # Errors
    /// Rejects asymmetric guides, invalid clearances, crossings and excessive resources.
    pub fn prepare_mesh(&self) -> Result<(Mesh, f64), String> {
        let aperture = self
            .guide
            .horizontal_spline
            .last()
            .ok_or("Missing guide profile")?[1];
        self.guide.validate_for_aperture(aperture)?;
        if self.guide.horizontal_spline != self.guide.vertical_spline {
            return Err("Axisymmetric reference requires identical H/V profiles; use 3D for asymmetric guides/supports".into());
        }
        if let GuideMouthTermination::UniformRigidDuct {
            max_transverse_dofs,
        } = self.mouth_termination
            && (!self.rigid_walls
                || !(2..=duct::MAX_TRANSVERSE_DOFS).contains(&max_transverse_dofs))
        {
            return Err("Uniform rigid duct continuation requires rigid walls and a transverse DOF budget in 2..256".into());
        }
        if let GuideMouthTermination::InfiniteRigidBaffle { quadrature } = &self.mouth_termination {
            quadrature.validate()?;
        }
        let node_limit = self.solver.node_limit()?;
        let (axial_limit, radial_limit) = if self.solver.is_dense() {
            (128, 32)
        } else {
            (512, 128)
        };
        if !(1..=2).contains(&self.pressure_degree)
            || !(2..=axial_limit).contains(&self.axial_cells)
            || !(1..=radial_limit).contains(&self.radial_cells_per_band)
            || !self.air_density_kg_per_m3.is_finite()
            || !(1e-6..=1e6).contains(&self.air_density_kg_per_m3)
            || !self.sound_speed_m_per_s.is_finite()
            || !(1.0..=1e6).contains(&self.sound_speed_m_per_s)
            || self
                .source_velocity_rms_m_per_s
                .iter()
                .any(|v| !v.is_finite())
            || !self.source_velocity_rms_m_per_s[0]
                .hypot(self.source_velocity_rms_m_per_s[1])
                .is_finite()
            || self.source_velocity_rms_m_per_s[0].hypot(self.source_velocity_rms_m_per_s[1]) == 0.
            || self.source_velocity_rms_m_per_s[0].hypot(self.source_velocity_rms_m_per_s[1])
                > 0.01 * self.sound_speed_m_per_s
            || self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() > 128
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || !(1e-3..=1e8).contains(f))
            || self.frequencies_hz.windows(2).any(|f| f[1] <= f[0])
        {
            return Err("Invalid guide medium, mesh, source velocity or frequency grid".into());
        }
        let spline = CubicSpline::try_from_control_points(&self.guide.horizontal_spline)
            .map_err(|e| e.to_string())?;
        let depth = self.guide.depth_m;
        // Bound this component reference to finite speaker-scale metric geometry.
        if !(1e-8..=10.).contains(&depth)
            || self
                .guide
                .horizontal_spline
                .iter()
                .any(|p| !(1e-8..=10.).contains(&p[1]))
        {
            return Err("Guide reference geometry must lie within 10 nm..10 m".into());
        }
        let ring = self
            .guide
            .phase_plug
            .as_ref()
            .and_then(|p| p.annular_ring.as_ref());
        let mut stations: Vec<_> = self
            .guide
            .horizontal_spline
            .iter()
            .map(|p| depth * (1. - p[0]))
            .collect();
        if let Some(p) = &self.guide.phase_plug {
            stations.push(p.tip_z_m);
        }
        if let Some(r) = ring {
            stations.extend(r.axial_bounds_m);
        }
        stations.sort_by(f64::total_cmp);
        stations.dedup();
        // Exact feature positions take precedence over roundoff-close uniform
        // samples. Distinct physical features are never silently merged.
        let tolerance = 32. * f64::EPSILON * depth;
        if stations.windows(2).any(|p| p[1] - p[0] < tolerance) {
            return Err(
                "Distinct guide features are too close for the reference coordinate precision"
                    .into(),
            );
        }
        for i in 0..=self.axial_cells {
            let z = depth * (i as f64 / self.axial_cells as f64);
            if !stations.iter().any(|p| (p - z).abs() <= tolerance) {
                stations.push(z);
            }
        }
        stations.sort_by(f64::total_cmp);
        let nr = 3 * self.radial_cells_per_band;
        if stations
            .len()
            .checked_mul(nr + 1)
            .is_none_or(|n| n > node_limit)
        {
            return Err(format!(
                "Guide reference exceeds {node_limit} prepared nodes before allocation; revise its explicit mesh/solver policy"
            ));
        }
        let mut mesh = Mesh::new(2);
        let mut clearance = f64::INFINITY;
        for &z in &stations {
            let lo = inner(self, z)?;
            let hi = radius(&spline, z, depth);
            let mut breaks = vec![lo, hi];
            if let Some(r) = ring {
                let [a, b] = r.axial_bounds_m;
                let clamped = z.clamp(a, b);
                let t = (clamped - a) / (b - a);
                let ri = r.inner_radius_m[0] * (1. - t) + r.inner_radius_m[1] * t;
                let ro = r.outer_radius_m[0] * (1. - t) + r.outer_radius_m[1] * t;
                let ilo = inner(self, clamped)?;
                let ohi = radius(&spline, clamped, depth);
                if ohi <= ilo {
                    return Err("Guide and central body intersect".into());
                }
                let remap = |r: f64| lo + (r - ilo) / (ohi - ilo) * (hi - lo);
                breaks = vec![lo, remap(ri), remap(ro), hi];
                // Only actual solid/fluid gaps are physical clearances; the
                // virtual radial partitions outside ring caps are mesh lines.
                clearance = clearance.min(hi - lo);
                if z >= a && z <= b {
                    clearance = clearance.min(breaks[1] - lo).min(hi - breaks[2]);
                }
            } else {
                clearance = clearance.min(hi - lo);
            }
            let required = self
                .guide
                .phase_plug
                .as_ref()
                .map_or(0., |p| p.minimum_clearance_m);
            if !hi.is_finite()
                || breaks.iter().any(|r| !r.is_finite() || *r < 0.)
                || breaks.windows(2).any(|r| r[1] <= r[0])
                || clearance < required
            {
                return Err(
                    "Phase plug/ring intersects the guide or violates prepared fluid clearance"
                        .into(),
                );
            }
            for i in 0..=nr {
                let (band, fraction) = if ring.is_some() {
                    (
                        (i / self.radial_cells_per_band).min(2),
                        (i - self.radial_cells_per_band * (i / self.radial_cells_per_band).min(2))
                            as f64
                            / self.radial_cells_per_band as f64,
                    )
                } else {
                    (0, i as f64 / nr as f64)
                };
                mesh.add_node(Point::new_2d(
                    breaks[band] * (1. - fraction) + breaks[band + 1] * fraction,
                    z,
                ));
            }
        }
        for j in 0..stations.len() - 1 {
            for i in 0..nr {
                let solid = ring.is_some_and(|r| {
                    stations[j] >= r.axial_bounds_m[0]
                        && stations[j + 1] <= r.axial_bounds_m[1]
                        && i >= self.radial_cells_per_band
                        && i < 2 * self.radial_cells_per_band
                });
                if solid {
                    continue;
                }
                let a = j * (nr + 1) + i;
                let b = a + 1;
                let c = a + nr + 1;
                let d = c + 1;
                mesh.add_element(ElementType::Triangle, vec![a, b, d]);
                mesh.add_element(ElementType::Triangle, vec![a, d, c]);
            }
        }
        // Remove solid-interior nodes: leaving them would create zero FEM rows.
        let mut used = vec![false; mesh.nodes.len()];
        for e in &mesh.elements {
            for &n in &e.nodes {
                used[n] = true;
            }
        }
        let mut remap = vec![0; used.len()];
        let mut nodes = vec![];
        for (i, p) in mesh.nodes.iter().enumerate() {
            if used[i] {
                remap[i] = nodes.len();
                nodes.push(*p);
            }
        }
        mesh.nodes = nodes;
        for e in &mut mesh.elements {
            for n in &mut e.nodes {
                *n = remap[*n];
            }
        }
        mesh.detect_boundaries();
        for e in &mut mesh.elements {
            e.marker = 1;
        }
        for b in &mut mesh.boundaries {
            b.marker = if b.nodes.iter().all(|&n| mesh.nodes[n].y == 0.) {
                SOURCE
            } else if b.nodes.iter().all(|&n| mesh.nodes[n].y == depth) {
                MOUTH
            } else if b.nodes.iter().all(|&n| mesh.nodes[n].x == 0.) {
                AXIS
            } else if b.nodes.iter().all(|&n| {
                (mesh.nodes[n].x - radius(&spline, mesh.nodes[n].y, depth)).abs()
                    <= 32. * f64::EPSILON * depth
            }) {
                WALL
            } else if b.nodes.iter().all(|&n| {
                inner(self, mesh.nodes[n].y)
                    .is_ok_and(|r| (mesh.nodes[n].x - r).abs() <= 32. * f64::EPSILON * depth)
            }) {
                CENTRAL
            } else {
                RING
            };
        }
        mesh.register_physical_group(2, 1, "guide-fluid")
            .map_err(|e| e.to_string())?;
        for (tag, label) in [
            (SOURCE, "source"),
            (MOUTH, "matched-mouth"),
            (WALL, "guide-wall"),
            (RING, "phase-plug/ring"),
            (CENTRAL, "phase-plug/central"),
            (AXIS, "symmetry-axis"),
        ] {
            if mesh.boundaries.iter().any(|b| b.marker == tag) {
                mesh.register_physical_group(1, tag, label)
                    .map_err(|e| e.to_string())?;
            }
        }
        mesh.validate_connectivity()
            .map_err(|e| format!("Invalid guide mesh connectivity: {e:?}"))?;
        if self.pressure_degree == 2 {
            // Count exact shared edges before allocating any pressure midpoints.
            let mut edges = std::collections::BTreeSet::new();
            for element in &mesh.elements {
                for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                    let a = element.nodes[a];
                    let b = element.nodes[b];
                    edges.insert((a.min(b), a.max(b)));
                }
            }
            let total = mesh
                .nodes
                .len()
                .checked_add(edges.len())
                .ok_or("Quadratic guide node count overflow")?;
            if total > node_limit {
                return Err(format!(
                    "Quadratic guide requires {total} pressure nodes; declared limit {node_limit}, rejected before midpoint allocation"
                ));
            }
            mesh = mesh.to_p2();
            mesh.validate_connectivity()
                .map_err(|e| format!("Invalid quadratic guide connectivity: {e:?}"))?;
        }
        Ok((mesh, clearance))
    }

    /// Solves the full meridional Helmholtz field and checks residual/RMS work.
    ///
    /// # Errors
    /// Rejects invalid meshes, singular solves, nonfinite states and failed algebraic gates.
    pub fn solve(&self) -> Result<AxisymmetricGuideResult, String> {
        self.solve_with_control(None)
    }

    /// Solves a guide with actual frequency progress and cooperative cancellation.
    ///
    /// Cancellation is checked before preparation and around each frequency solve;
    /// direct factorization itself is not interruptible. No partial sweep is returned.
    ///
    /// # Errors
    /// Rejects cancelled execution, invalid geometry, failed solves and algebraic gates.
    pub fn solve_with_control(
        &self,
        control: Option<&crate::simulation::SimulationControl>,
    ) -> Result<AxisymmetricGuideResult, String> {
        if let Some(c) = control {
            c.check().map_err(|e| e.to_string())?;
        }
        let (mesh, clearance) = self.prepare_mesh()?;
        self.solve_prepared_with_control(mesh, clearance, control)
    }

    #[cfg(test)]
    fn solve_prepared(
        &self,
        mesh: Mesh,
        clearance: f64,
    ) -> Result<AxisymmetricGuideResult, String> {
        self.solve_prepared_with_control(mesh, clearance, None)
    }

    fn solve_prepared_with_control(
        &self,
        mesh: Mesh,
        clearance: f64,
        control: Option<&crate::simulation::SimulationControl>,
    ) -> Result<AxisymmetricGuideResult, String> {
        if let Some(c) = control {
            c.check().map_err(|e| e.to_string())?;
        }
        let duct_modes = match self.mouth_termination {
            GuideMouthTermination::LocalMatched
            | GuideMouthTermination::InfiniteRigidBaffle { .. } => None,
            GuideMouthTermination::UniformRigidDuct {
                max_transverse_dofs,
            } => Some(duct::prepare(
                &mesh,
                self.pressure_degree,
                max_transverse_dofs,
            )?),
        };
        let baffled_aperture = if let GuideMouthTermination::InfiniteRigidBaffle { quadrature } =
            &self.mouth_termination
        {
            Some(radiation::prepare(
                &mesh,
                self.pressure_degree,
                quadrature,
                control,
            )?)
        } else {
            None
        };
        let n = mesh.nodes.len();
        let degree = if self.pressure_degree == 1 {
            PolynomialDegree::P1
        } else {
            PolynomialDegree::P2
        };
        let space = H1Space::new(degree);
        space.validate(&mesh).map_err(|e| e.to_string())?;
        for i in 0..mesh.elements.len() {
            space
                .try_tabulate(&mesh, i, 1. / 3., 1. / 3., 0.)
                .map_err(|e| format!("Guide element {i} failed geometric preflight: {e}"))?;
        }
        let k = assemble_bilinear(
            &AxiLaplacianForm,
            &space,
            &space,
            &mesh,
            2 * self.pressure_degree,
        );
        let m = assemble_bilinear(
            &AxiMassForm,
            &space,
            &space,
            &mesh,
            2 * self.pressure_degree + 2,
        );
        let source = guide_boundary_mass(&mesh, degree, SOURCE)?;
        let mouth = guide_boundary_mass(&mesh, degree, MOUTH)?;
        let mut wall = guide_boundary_mass(&mesh, degree, WALL)?;
        for marker in [RING, CENTRAL] {
            let extra = guide_boundary_mass(&mesh, degree, marker)?;
            for i in 0..extra.nnz() {
                wall.add(extra.rows[i], extra.cols[i], extra.values[i]);
            }
        }
        let weights = |matrix: &sonium_fem::assembly::MassMatrix| {
            let mut v = vec![0.; n];
            for i in 0..matrix.nnz() {
                v[matrix.rows[i]] += matrix.values[i];
            }
            v
        };
        let source_weights = weights(&source);
        let mouth_weights = weights(&mouth);
        let source_area = TAU * source_weights.iter().sum::<f64>();
        let mouth_area = TAU * mouth_weights.iter().sum::<f64>();
        if source_area <= 0. || mouth_area <= 0. {
            return Err("Guide source or mouth area is missing".into());
        }
        let rho = self.air_density_kg_per_m3;
        let c = self.sound_speed_m_per_s;
        let velocity = Complex64::new(
            self.source_velocity_rms_m_per_s[0],
            self.source_velocity_rms_m_per_s[1],
        );
        let work = |matrix: &sonium_fem::assembly::MassMatrix, p: &[Complex64]| -> f64 {
            TAU * (0..matrix.nnz())
                .map(|i| (p[matrix.rows[i]].conj() * p[matrix.cols[i]]).re * matrix.values[i])
                .sum::<f64>()
        };
        let mut points = vec![];
        for &frequency in &self.frequencies_hz {
            if let Some(c) = control {
                c.check().map_err(|e| e.to_string())?;
                c.start_frequency(frequency);
            }
            let omega = TAU * frequency;
            let wave = omega / c;
            let wall_admittance = if self.rigid_walls {
                0.
            } else {
                1. / self.guide.surface_specific_impedance_pa_s_per_m
            };
            let baffled_frequency = baffled_aperture
                .as_ref()
                .map(|a| a.factor(frequency, rho, c, control))
                .transpose()?;
            let mouth_entries = if let Some(radiation) = &baffled_frequency {
                radiation.entries().to_vec()
            } else if let Some(modes) = &duct_modes {
                modes.entries(wave)
            } else {
                (0..mouth.nnz())
                    .map(|i| {
                        (
                            mouth.rows[i],
                            mouth.cols[i],
                            Complex64::new(0., wave * mouth.values[i]),
                        )
                    })
                    .collect()
            };
            let rhs: Vec<_> = source_weights
                .iter()
                .map(|b| Complex64::new(0., omega * rho * b) * velocity)
                .collect();
            let (p, linear_solver) = match &self.solver {
                GuideLinearSolver::DenseReference => {
                    let mut a = DenseMatrix::zeros(n, n);
                    for i in 0..k.values.len() {
                        a[[k.rows[i], k.cols[i]]] += Complex64::new(k.values[i], 0.);
                    }
                    for i in 0..m.values.len() {
                        a[[m.rows[i], m.cols[i]]] -= Complex64::new(wave * wave * m.values[i], 0.);
                    }
                    for &(row, col, value) in &mouth_entries {
                        a[[row, col]] += value;
                    }
                    let wall_admittance = if self.rigid_walls {
                        0.
                    } else {
                        1. / self.guide.surface_specific_impedance_pa_s_per_m
                    };
                    for i in 0..wall.nnz() {
                        a[[wall.rows[i], wall.cols[i]]] +=
                            Complex64::new(0., omega * rho * wall_admittance * wall.values[i]);
                    }
                    let p = lu_factorize(&a)
                        .map_err(|e| e.to_string())?
                        .solve(&rhs)
                        .map_err(|e| e.to_string())?;
                    (
                        p,
                        GuideSolverDiagnostics {
                            backend: "dense_lu".into(),
                            matrix_entries: n * n,
                            matrix_payload_bytes: n * n * std::mem::size_of::<Complex64>(),
                            factor_entries: None,
                            reported_factor_bytes: None,
                            factor_budget_bytes: None,
                        },
                    )
                }
                GuideLinearSolver::SparseLu {
                    max_factor_bytes, ..
                } => {
                    let mut entries = Vec::with_capacity(
                        k.values.len() + m.values.len() + mouth_entries.len() + wall.nnz(),
                    );
                    for i in 0..k.values.len() {
                        entries.push((k.rows[i], k.cols[i], Complex64::new(k.values[i], 0.)));
                    }
                    for i in 0..m.values.len() {
                        entries.push((
                            m.rows[i],
                            m.cols[i],
                            Complex64::new(-wave * wave * m.values[i], 0.),
                        ));
                    }
                    entries.extend_from_slice(&mouth_entries);
                    for i in 0..wall.nnz() {
                        entries.push((
                            wall.rows[i],
                            wall.cols[i],
                            Complex64::new(0., omega * rho * wall_admittance * wall.values[i]),
                        ));
                    }
                    let a =
                        CsrMatrix::try_from_triplets(n, n, entries).map_err(|e| e.to_string())?;
                    let config = SparseDirectConfig {
                        method: SparseDirectMethod::SupernodalLu,
                        ordering: Ordering::NestedDissection,
                        memory_budget_bytes: Some(*max_factor_bytes),
                        ..Default::default()
                    };
                    let factor = factorize_sparse_configured(&a, &config, None)
                        .map_err(|e| e.to_string())?;
                    let p = factor.factor().solve(&rhs).map_err(|e| e.to_string())?;
                    let diagnostic = GuideSolverDiagnostics {
                        backend: "sparse_supernodal_lu_nested_dissection".into(),
                        matrix_entries: a.values.len(),
                        matrix_payload_bytes: a.values.len() * std::mem::size_of::<Complex64>()
                            + (a.col_indices.len() + a.row_ptrs.len())
                                * std::mem::size_of::<usize>(),
                        factor_entries: Some(factor.factor().factor_nonzeros()),
                        reported_factor_bytes: Some(factor.factor().factor_memory_bytes()),
                        factor_budget_bytes: Some(*max_factor_bytes),
                    };
                    (p, diagnostic)
                }
            };
            if let Some(c) = control {
                c.check().map_err(|e| e.to_string())?;
            }
            let baffled_state = baffled_frequency
                .as_ref()
                .map(|r| r.evaluate(&p))
                .transpose()?;
            // Verify against the original FE forms, independently of either
            // dense/CSR assembly, ordering, pivoting or solver diagnostics.
            let mut applied = vec![Complex64::new(0., 0.); n];
            for i in 0..k.values.len() {
                applied[k.rows[i]] += k.values[i] * p[k.cols[i]];
            }
            for i in 0..m.values.len() {
                applied[m.rows[i]] -= wave * wave * m.values[i] * p[m.cols[i]];
            }
            if let Some((boundary, _)) = &baffled_state {
                for &(id, value) in boundary {
                    applied[id] += value;
                }
            } else if let Some(modes) = &duct_modes {
                modes.apply(wave, &p, &mut applied);
            } else {
                for i in 0..mouth.nnz() {
                    applied[mouth.rows[i]] +=
                        Complex64::new(0., wave * mouth.values[i]) * p[mouth.cols[i]];
                }
            }
            for i in 0..wall.nnz() {
                applied[wall.rows[i]] +=
                    Complex64::new(0., omega * rho * wall_admittance * wall.values[i])
                        * p[wall.cols[i]];
            }
            let residual = (applied
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (*a - *b).norm_sqr())
                .sum::<f64>()
                / rhs.iter().map(Complex64::norm_sqr).sum::<f64>())
            .sqrt();
            let source_integral = p
                .iter()
                .zip(&source_weights)
                .map(|(p, b)| p * b * TAU)
                .sum::<Complex64>();
            let mouth_integral = p
                .iter()
                .zip(&mouth_weights)
                .map(|(p, b)| p * b * TAU)
                .sum::<Complex64>();
            let source_power = (source_integral * velocity.conj()).re;
            let mouth_power = if let Some((_, state)) = &baffled_state {
                state.radiation_power_w
            } else {
                duct_modes.as_ref().map_or_else(
                    || work(&mouth, &p) / (rho * c),
                    |modes| modes.power(wave, omega * rho, &p),
                )
            };
            let wall_power = work(&wall, &p) * wall_admittance;
            let closure = (source_power - mouth_power - wall_power).abs()
                / source_power.abs().max(mouth_power + wall_power).max(1e-30);
            if p.iter().any(|p| !p.re.is_finite() || !p.im.is_finite())
                || !residual.is_finite()
                || residual > 1e-8
                || !closure.is_finite()
                || closure > 1e-8
                || source_power <= 0.
                || mouth_power < 0.
                || wall_power < 0.
            {
                return Err(
                    "Guide solve failed finite-state, true-residual or RMS-power gate".into(),
                );
            }
            let impedance = source_integral / (source_area * source_area * velocity);
            let transfer = mouth_integral / (mouth_area * velocity);
            points.push(AxisymmetricGuidePoint {
                baffled_radiation: baffled_state.map(|(_, point)| point),
                frequency_hz: frequency,
                pressure_rms_pa: p.iter().map(|p| [p.re, p.im]).collect(),
                input_impedance_pa_s_per_m3: [impedance.re, impedance.im],
                mouth_pressure_per_source_velocity_pa_s_per_m: [transfer.re, transfer.im],
                source_power_w: source_power,
                mouth_power_w: mouth_power,
                wall_power_w: wall_power,
                relative_power_closure: closure,
                relative_residual: residual,
                linear_solver: Some(linear_solver),
            });
            if let Some(c) = control {
                c.check().map_err(|e| e.to_string())?;
                c.complete_frequency(frequency);
            }
        }
        let volume = TAU * m.values.iter().sum::<f64>();
        Ok(AxisymmetricGuideResult {duct_modes,schema_version:1,study:self.clone(),mesh,fluid_volume_m3:volume,source_area_m2:source_area,mouth_area_m2:mouth_area,minimum_sampled_clearance_m:clearance,points,assumptions:vec!["Resolved lossless axisymmetric P1/P2 fluid with prescribed planar source; no distributed dome or source-load feedback.".into(),match self.mouth_termination { GuideMouthTermination::LocalMatched => "Local matched mouth impedance rho*c: not free-space radiation, exact multimodal termination, beamwidth or cabinet directivity.", GuideMouthTermination::UniformRigidDuct { .. } => "Discrete multimode uniform rigid duct continuation: outgoing/decaying modes of the mouth cross-section, not free-space radiation, beamwidth or cabinet directivity.", GuideMouthTermination::InfiniteRigidBaffle { .. } => "Coupled P0 annular normal velocity and P1/P2 pressure trace with Rayleigh half-space radiation in an infinite rigid planar baffle; not finite-cabinet/full-space radiation. Saved fields are asymptotic range-factored far-field coefficients, not finite-distance receiver pressures." }.into(),"Central body and optional floating ring are piecewise-linear mesh approximations; non-axisymmetric supports require 3D.".into(),"Rigid or declared real resistive surfaces only; thermoviscous gap losses, boundary-layer resolution and material dispersion remain unqualified.".into(),"Residual and RMS work gates are algebraic checks; mesh/shape/frequency and termination qualification remain separate.".into()]})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_sim_speaker_modeling::waveguide_design::{PhasePlugDesign, PhasePlugRing};

    fn tube() -> AxisymmetricGuideStudy {
        AxisymmetricGuideStudy {
            mouth_termination: GuideMouthTermination::LocalMatched,
            guide: ProductWaveguideDesign {
                driver_id: "reference-piston".into(),
                phase_plug: None,
                horizontal_spline: vec![[0., 0.01], [1., 0.01]],
                vertical_spline: vec![[0., 0.01], [1., 0.01]],
                depth_m: 0.03,
                surface_specific_impedance_pa_s_per_m: 2.5e6,
            },
            axial_cells: 24,
            radial_cells_per_band: 2,
            air_density_kg_per_m3: 1.21,
            sound_speed_m_per_s: 343.,
            rigid_walls: true,
            source_velocity_rms_m_per_s: [0.1, 0.],
            frequencies_hz: vec![500., 2000.],
            solver: GuideLinearSolver::DenseReference,
            pressure_degree: 1,
        }
    }
    fn plugged() -> AxisymmetricGuideStudy {
        let mut s = tube();
        s.guide.horizontal_spline = vec![[0., 0.04], [1., 0.01]];
        s.guide.vertical_spline = s.guide.horizontal_spline.clone();
        s.guide.phase_plug = Some(PhasePlugDesign {
            tip_z_m: 0.003,
            mouth_radius_m: 0.012,
            exponential_growth: 2.,
            minimum_clearance_m: 0.0005,
            source_travel_m: 0.0001,
            annular_ring: Some(PhasePlugRing {
                axial_bounds_m: [0.01, 0.02],
                inner_radius_m: [0.008, 0.014],
                outer_radius_m: [0.009, 0.016],
            }),
        });
        s
    }

    fn baffled_policy() -> BaffledRadiationPolicy {
        BaffledRadiationPolicy {
            max_annular_panels: 128,
            velocity_subdivisions: 1,
            radial_order: 24,
            azimuth_order: 128,
            hemisphere_order: 64,
            far_field_angle_intervals: 90,
        }
    }

    #[test]
    fn baffled_coupling_dense_sparse_fields_close_physical_work_and_change_the_loaded_solution() {
        let mut study = plugged();
        study.axial_cells = 12;
        study.pressure_degree = 2;
        study.frequencies_hz = vec![1800., 10000., 22000.];
        let local = study.solve().unwrap();
        study.mouth_termination = GuideMouthTermination::InfiniteRigidBaffle {
            quadrature: baffled_policy(),
        };
        let dense = study.solve().unwrap();
        study.solver = sparse_policy();
        let sparse = study.solve().unwrap();
        for ((a, b), old) in dense.points.iter().zip(&sparse.points).zip(&local.points) {
            assert!(a.baffled_radiation.is_some());
            let radiation = a.baffled_radiation.as_ref().unwrap();
            assert!(radiation.relative_radiation_power_difference < 1e-6);
            assert!(
                (radiation.far_field_power_w - a.source_power_w).abs() / a.source_power_w < 1e-6
            );
            for (pa, pb) in a.pressure_rms_pa.iter().zip(&b.pressure_rms_pa) {
                assert!(
                    (Complex64::new(pa[0], pa[1]) - Complex64::new(pb[0], pb[1])).norm() < 1e-8
                );
            }
            let z = Complex64::new(
                a.input_impedance_pa_s_per_m3[0],
                a.input_impedance_pa_s_per_m3[1],
            );
            let before = Complex64::new(
                old.input_impedance_pa_s_per_m3[0],
                old.input_impedance_pa_s_per_m3[1],
            );
            assert!((z - before).norm() / z.norm() > 1e-3);
            assert!(a.relative_residual < 1e-8 && a.relative_power_closure < 1e-8);
        }
    }

    #[test]
    fn baffled_resistive_source_rotation_scales_fields_and_rms_power_consistently() {
        let mut study = tube();
        study.pressure_degree = 2;
        study.rigid_walls = false;
        study.frequencies_hz = vec![5000.];
        study.mouth_termination = GuideMouthTermination::InfiniteRigidBaffle {
            quadrature: baffled_policy(),
        };
        let base = study.solve().unwrap();
        study.source_velocity_rms_m_per_s = [0., 0.2];
        let rotated = study.solve().unwrap();
        let a = &base.points[0];
        let b = &rotated.points[0];
        assert!(a.wall_power_w > 0.);
        for (x, y) in a.pressure_rms_pa.iter().zip(&b.pressure_rms_pa) {
            assert!(
                (Complex64::new(y[0], y[1]) - Complex64::new(0., 2.) * Complex64::new(x[0], x[1]))
                    .norm()
                    < 1e-8
            );
        }
        for (x, y) in [
            (a.source_power_w, b.source_power_w),
            (a.mouth_power_w, b.mouth_power_w),
            (a.wall_power_w, b.wall_power_w),
        ] {
            assert!((y / x - 4.).abs() < 1e-8);
        }
        let ar = a.baffled_radiation.as_ref().unwrap();
        let br = b.baffled_radiation.as_ref().unwrap();
        for (x, y) in ar
            .far_field_pressure_radius_product_pa_m
            .iter()
            .zip(&br.far_field_pressure_radius_product_pa_m)
        {
            assert!(
                (Complex64::new(y[0], y[1]) - Complex64::new(0., 2.) * Complex64::new(x[0], x[1]))
                    .norm()
                    < 1e-8
            );
        }
        assert!(
            ar.relative_radiation_power_difference < 1e-6
                && br.relative_radiation_power_difference < 1e-6
        );
    }

    #[test]
    fn thin_uniform_guide_recovers_the_independent_baffled_piston_load_limit() {
        let mut study = tube();
        study.axial_cells = 2;
        study.radial_cells_per_band = 4;
        study.pressure_degree = 2;
        study.frequencies_hz = vec![500.];
        let mut policy = baffled_policy();
        policy.radial_order = 32;
        policy.azimuth_order = 256;
        study.mouth_termination = GuideMouthTermination::InfiniteRigidBaffle { quadrature: policy };
        // Independent J1/Struve H1 piston impedance at ka=2*pi*500*.01/343.
        let expected = Complex64::new(0.004188652113685243, 0.07757162839443571) * 1.21 * 343.
            / (std::f64::consts::PI * 0.01_f64.powi(2));
        let mut errors = Vec::new();
        for length in [1e-3, 1e-4] {
            study.guide.depth_m = length;
            let result = study.solve().unwrap();
            let z = result.points[0].input_impedance_pa_s_per_m3;
            errors.push((Complex64::new(z[0], z[1]) - expected).norm() / expected.norm());
        }
        assert!(
            errors[1] < errors[0] / 4.,
            "Thin-duct limit did not contract: {errors:?}"
        );
        assert!(
            errors[1] < 0.02,
            "Thin-duct load differs from piston limit: {errors:?}"
        );
    }

    #[test]
    fn baffled_aperture_capacity_is_explicit_and_checked_before_dense_allocation() {
        let mut study = tube();
        let mut policy = baffled_policy();
        policy.max_annular_panels = 1;
        study.mouth_termination = GuideMouthTermination::InfiniteRigidBaffle { quadrature: policy };
        assert!(
            study
                .solve()
                .unwrap_err()
                .contains("before dense aperture allocation")
        );
    }

    #[test]
    fn uniform_duct_modes_recover_circular_cutoffs_and_full_trace_completeness() {
        let mut study = tube();
        study.axial_cells = 2;
        study.radial_cells_per_band = 12;
        study.pressure_degree = 2;
        study.solver = sparse_policy();
        let (mesh, _) = study.prepare_mesh().unwrap();
        let modes = duct::prepare(&mesh, 2, 256).unwrap();
        // First two nonzero axisymmetric Neumann disk roots: J1(alpha)=0.
        for (idx, root) in [(1, 3.8317059702075125_f64), (2, 7.015586669815619)] {
            let actual = modes.transverse_wavenumber_squared_per_m2[idx].sqrt() * 0.01;
            assert!((actual / root - 1.).abs() < 2e-5, "{actual} != {root}");
        }
        assert!(modes.maximum_eigenpair_residual < 1e-10);
        assert!(modes.maximum_mass_orthogonality_defect < 1e-10);
        let mass = guide_boundary_mass(&mesh, PolynomialDegree::P2, MOUTH).unwrap();
        let mut expected = DenseMatrix::<f64>::zeros(mesh.nodes.len(), mesh.nodes.len());
        for i in 0..mass.nnz() {
            expected[[mass.rows[i], mass.cols[i]]] += mass.values[i];
        }
        for (i, &gi) in modes.node_indices.iter().enumerate() {
            for (j, &gj) in modes.node_indices.iter().enumerate() {
                let reconstructed = (0..modes.node_indices.len())
                    .map(|m| modes.mass_weighted_shapes[m][i] * modes.mass_weighted_shapes[m][j])
                    .sum::<f64>();
                assert!((reconstructed - expected[[gi, gj]]).abs() < 1e-12 * 0.01_f64.powi(2));
            }
        }
    }

    #[test]
    fn uniform_duct_outgoing_and_evanescent_modes_have_correct_branch_and_power() {
        let mut study = tube();
        study.pressure_degree = 2;
        let (mesh, _) = study.prepare_mesh().unwrap();
        let modes = duct::prepare(&mesh, 2, 256).unwrap();
        let lambda = modes.transverse_wavenumber_squared_per_m2[1];
        for ratio in [0.5_f64, 1., 1.5] {
            let wave = ratio * lambda.sqrt();
            let mut p = vec![Complex64::new(0., 0.); mesh.nodes.len()];
            for (i, &id) in modes.node_indices.iter().enumerate() {
                p[id] = Complex64::new(0.3, -0.7) * modes.pressure_shapes[1][i];
            }
            let mut applied = vec![Complex64::new(0., 0.); p.len()];
            modes.apply(wave, &p, &mut applied);
            let mut work = Complex64::new(0., 0.);
            for (&pi, &ai) in p.iter().zip(&applied) {
                work += pi.conj() * ai;
            }
            let expected = 0.58 * (wave * wave - lambda).abs().sqrt();
            if ratio < 1. {
                assert!((work.re - expected).abs() < 1e-8);
                assert!(work.im.abs() < 1e-8);
            }
            if ratio > 1. {
                assert!((work.im - expected).abs() < 1e-8);
                assert!(work.re.abs() < 1e-8);
            }
            if ratio == 1. {
                assert!(work.norm() < 1e-4);
            }
            let power = modes.power(wave, 1., &p);
            assert!((power - TAU * work.im).abs() < 1e-8);
            if ratio < 1. {
                assert!(power < 1e-18);
            }
        }
    }

    #[test]
    fn uniform_duct_solves_circular_and_annular_planes_and_preserves_legacy_json() {
        let mut study = tube();
        study.pressure_degree = 2;
        let legacy = serde_json::to_value(&study).unwrap();
        assert!(legacy.get("mouth_termination").is_none());
        let local = study.solve().unwrap();
        assert!(local.duct_modes.is_none());
        study.mouth_termination = GuideMouthTermination::UniformRigidDuct {
            max_transverse_dofs: 256,
        };
        for annular in [false, true] {
            let (mut mesh, clearance) = study.prepare_mesh().unwrap();
            if annular {
                for node in &mut mesh.nodes {
                    node.x = 0.004 + 0.6 * node.x;
                }
            }
            let result = study.solve_prepared(mesh, clearance).unwrap();
            assert!(result.duct_modes.is_some());
            for point in result.points {
                let impedance = Complex64::new(
                    point.input_impedance_pa_s_per_m3[0],
                    point.input_impedance_pa_s_per_m3[1],
                );
                let reference =
                    study.air_density_kg_per_m3 * study.sound_speed_m_per_s / result.source_area_m2;
                assert!((impedance / reference - Complex64::new(1., 0.)).norm() < 1e-5);
                assert!(point.relative_power_closure < 1e-10);
            }
        }
    }

    #[test]
    fn uniform_duct_plugged_dense_sparse_and_capacity_controls_agree() {
        let mut study = plugged();
        study.axial_cells = 12;
        study.pressure_degree = 2;
        study.frequencies_hz = vec![1800., 10000., 22000.];
        study.mouth_termination = GuideMouthTermination::UniformRigidDuct {
            max_transverse_dofs: 256,
        };
        let dense = study.solve().unwrap();
        study.solver = sparse_policy();
        let sparse = study.solve().unwrap();
        for (a, b) in dense.points.iter().zip(&sparse.points) {
            for (pa, pb) in a.pressure_rms_pa.iter().zip(&b.pressure_rms_pa) {
                assert!(
                    (Complex64::new(pa[0], pa[1]) - Complex64::new(pb[0], pb[1])).norm() < 1e-8
                );
            }
            assert!(a.relative_power_closure < 1e-10 && b.relative_power_closure < 1e-10);
        }
        study.mouth_termination = GuideMouthTermination::UniformRigidDuct {
            max_transverse_dofs: 2,
        };
        assert!(
            study
                .solve()
                .unwrap_err()
                .contains("before dense transverse allocation")
        );
        study.rigid_walls = false;
        assert!(
            study
                .prepare_mesh()
                .unwrap_err()
                .contains("requires rigid walls")
        );
        study.rigid_walls = true;
        study.mouth_termination = GuideMouthTermination::UniformRigidDuct {
            max_transverse_dofs: 257,
        };
        assert!(study.prepare_mesh().is_err());
    }

    #[test]
    fn quadratic_pressure_preserves_affine_geometry_and_checks_total_dofs_before_promotion() {
        let mut study = plugged();
        let (linear, _) = study.prepare_mesh().unwrap();
        study.pressure_degree = 2;
        let (quadratic, _) = study.prepare_mesh().unwrap();
        assert_eq!(linear.nodes, &quadratic.nodes[..linear.nodes.len()]);
        assert_eq!(linear.elements.len(), quadratic.elements.len());
        for (a, b) in linear.elements.iter().zip(&quadratic.elements) {
            assert_eq!(a.nodes, &b.nodes[..3]);
            assert_eq!(b.nodes.len(), 6);
            assert_eq!(a.marker, b.marker);
        }
        for (a, b) in linear.boundaries.iter().zip(&quadratic.boundaries) {
            assert_eq!(a.nodes, &b.nodes[..2]);
            assert_eq!(b.nodes.len(), 3);
            assert_eq!(a.marker, b.marker);
        }
        study.axial_cells = 48;
        study.radial_cells_per_band = 4;
        study.solver = GuideLinearSolver::SparseLu {
            max_prepared_nodes: 1000,
            max_factor_bytes: 128 * 1024 * 1024,
        };
        assert!(
            study
                .prepare_mesh()
                .unwrap_err()
                .contains("before midpoint allocation")
        );
        study.pressure_degree = 3;
        assert!(study.prepare_mesh().is_err());
    }

    #[test]
    fn explicit_quadratic_budget_admits_the_next_consistent_ring_refinement() {
        let mut study = plugged();
        study.axial_cells = 216;
        study.radial_cells_per_band = 27;
        study.pressure_degree = 2;
        study.solver = sparse_policy();
        assert!(
            study
                .prepare_mesh()
                .unwrap_err()
                .contains("before midpoint allocation")
        );
        study.solver = GuideLinearSolver::SparseLu {
            max_prepared_nodes: 65536,
            max_factor_bytes: 256 * 1024 * 1024,
        };
        let (mesh, _) = study.prepare_mesh().unwrap();
        assert!(mesh.nodes.len() > 32768 && mesh.nodes.len() <= 65536);
    }

    #[test]
    fn quadratic_circular_and_annular_ducts_recover_power_phase_and_improve_dispersion() {
        let mut study = tube();
        study.axial_cells = 12;
        study.radial_cells_per_band = 1;
        study.frequencies_hz = vec![2000., 5000.];
        study.solver = sparse_policy();
        for annular in [false, true] {
            let mut errors = vec![];
            for degree in [1, 2] {
                study.pressure_degree = degree;
                let (mut mesh, clearance) = study.prepare_mesh().unwrap();
                if annular {
                    for node in &mut mesh.nodes {
                        node.x = 0.004 + 0.6 * node.x;
                    }
                }
                let result = study.solve_prepared(mesh, clearance).unwrap();
                let area = std::f64::consts::PI
                    * (0.01_f64.powi(2) - if annular { 0.004_f64.powi(2) } else { 0. });
                assert!((result.source_area_m2 / area - 1.).abs() < 1e-12);
                assert!((result.fluid_volume_m3 / (area * 0.03) - 1.).abs() < 1e-12);
                let mut worst = 0_f64;
                for p in &result.points {
                    let actual = Complex64::new(
                        p.mouth_pressure_per_source_velocity_pa_s_per_m[0],
                        p.mouth_pressure_per_source_velocity_pa_s_per_m[1],
                    );
                    let exact = Complex64::from_polar(
                        study.air_density_kg_per_m3 * study.sound_speed_m_per_s,
                        -TAU * p.frequency_hz * 0.03 / study.sound_speed_m_per_s,
                    );
                    worst = worst.max((actual / exact - Complex64::new(1., 0.)).norm());
                    assert!(p.relative_power_closure < 1e-10);
                    assert!(p.relative_residual < 1e-10);
                }
                errors.push(worst);
            }
            assert!(errors[1] < errors[0] / 20., "P1/P2 errors {errors:?}");
        }
    }

    #[test]
    fn quadratic_boundary_integrates_the_full_trace_including_midpoint_work() {
        let mut study = tube();
        study.pressure_degree = 2;
        let (mesh, _) = study.prepare_mesh().unwrap();
        let matrix = guide_boundary_mass(&mesh, PolynomialDegree::P2, MOUTH).unwrap();
        let mut volume = 0.;
        for value in &matrix.values {
            volume += value * TAU;
        }
        assert!((volume / (std::f64::consts::PI * 0.01_f64.powi(2)) - 1.).abs() < 1e-12);
        let midpoint = mesh
            .boundaries
            .iter()
            .find(|b| b.marker == MOUTH)
            .unwrap()
            .nodes[2];
        assert!((0..matrix.nnz()).any(|i| matrix.rows[i] == midpoint
            && matrix.cols[i] == midpoint
            && matrix.values[i] > 0.));
        let p: Vec<_> = mesh
            .nodes
            .iter()
            .map(|n| Complex64::new(1. + n.x / 0.01, 0.))
            .collect();
        let work = TAU
            * (0..matrix.nnz())
                .map(|i| matrix.values[i] * (p[matrix.rows[i]].conj() * p[matrix.cols[i]]).re)
                .sum::<f64>();
        // Direct integral 2*pi*integral_0^R r*(1+r/R)^2 dr = 17*pi*R²/6.
        assert!((work / (17. * std::f64::consts::PI * 0.01_f64.powi(2) / 6.) - 1.).abs() < 1e-12);
    }

    #[test]
    fn quadratic_plugged_resistive_sparse_and_dense_solutions_agree() {
        let mut study = plugged();
        study.pressure_degree = 2;
        study.rigid_walls = false;
        study.frequencies_hz = vec![1800., 22000.];
        let dense = study.solve().unwrap();
        study.solver = sparse_policy();
        let sparse = study.solve().unwrap();
        for (a, b) in dense.points.iter().zip(&sparse.points) {
            let difference = a
                .pressure_rms_pa
                .iter()
                .zip(&b.pressure_rms_pa)
                .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
                .sum::<f64>();
            let norm = a
                .pressure_rms_pa
                .iter()
                .map(|a| a[0] * a[0] + a[1] * a[1])
                .sum::<f64>();
            assert!((difference / norm).sqrt() < 1e-9);
            assert!(b.wall_power_w > 0.);
            assert!(b.relative_power_closure < 1e-10);
        }
    }

    fn sparse_policy() -> GuideLinearSolver {
        GuideLinearSolver::SparseLu {
            max_prepared_nodes: 32768,
            max_factor_bytes: 128 * 1024 * 1024,
        }
    }

    #[test]
    fn sparse_and_dense_agree_for_circular_plugged_and_resistive_fields() {
        let mut lossy = plugged();
        lossy.rigid_walls = false;
        for mut study in [tube(), plugged(), lossy] {
            study.frequencies_hz = vec![1800., 10000., 22000.];
            let dense = study.solve().unwrap();
            study.solver = sparse_policy();
            let sparse = study.solve().unwrap();
            assert_eq!(dense.mesh.nodes, sparse.mesh.nodes);
            for (a, b) in dense.points.iter().zip(&sparse.points) {
                let difference = a
                    .pressure_rms_pa
                    .iter()
                    .zip(&b.pressure_rms_pa)
                    .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
                    .sum::<f64>();
                let norm = a
                    .pressure_rms_pa
                    .iter()
                    .map(|a| a[0] * a[0] + a[1] * a[1])
                    .sum::<f64>();
                assert!((difference / norm).sqrt() < 1e-9);
                assert!((a.source_power_w - b.source_power_w).abs() / a.source_power_w < 1e-9);
                assert!(
                    b.linear_solver
                        .as_ref()
                        .unwrap()
                        .backend
                        .starts_with("sparse_")
                );
            }
        }
    }

    #[test]
    fn sparse_reference_exceeds_old_capacity_without_dense_operator_storage() {
        let mut study = tube();
        study.axial_cells = 64;
        study.radial_cells_per_band = 6;
        study.frequencies_hz = vec![2000.];
        assert!(study.prepare_mesh().unwrap_err().contains("900"));
        study.solver = sparse_policy();
        let result = study.solve().unwrap();
        assert!(result.mesh.nodes.len() > 900);
        let point = &result.points[0];
        let diagnostic = point.linear_solver.as_ref().unwrap();
        let n = result.mesh.nodes.len();
        assert!(diagnostic.matrix_entries < 10 * n);
        assert!(diagnostic.matrix_payload_bytes < n * n * 16 / 20);
        assert!(
            diagnostic.reported_factor_bytes.unwrap() <= diagnostic.factor_budget_bytes.unwrap()
        );
        let expected =
            study.air_density_kg_per_m3 * study.sound_speed_m_per_s / result.source_area_m2;
        let actual = Complex64::new(
            point.input_impedance_pa_s_per_m3[0],
            point.input_impedance_pa_s_per_m3[1],
        );
        assert!((actual / expected - Complex64::new(1., 0.)).norm() < 1e-4);
    }

    #[test]
    fn sparse_policy_and_factor_budget_fail_explicitly_and_dense_wire_default_is_unchanged() {
        let study = tube();
        let value = serde_json::to_value(&study).unwrap();
        assert!(value.get("solver").is_none());
        let decoded: AxisymmetricGuideStudy = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(decoded).unwrap(), value);
        let mut study = study;
        study.solver = GuideLinearSolver::SparseLu {
            max_prepared_nodes: 65537,
            max_factor_bytes: 128 * 1024 * 1024,
        };
        assert!(study.prepare_mesh().is_err());
        study.solver = GuideLinearSolver::SparseLu {
            max_prepared_nodes: 32768,
            max_factor_bytes: 1,
        };
        assert!(study.solve().unwrap_err().to_lowercase().contains("budget"));
    }

    #[test]
    fn matched_circular_and_annular_ducts_recover_absolute_impedance_phase_and_rms_power() {
        let s = tube();
        for annular in [false, true] {
            let (mut mesh, clearance) = s.prepare_mesh().unwrap();
            // Independently inject a uniform annular reference mesh into the
            // assembly/solve helper, not the product geometry preparation API.
            if annular {
                for p in &mut mesh.nodes {
                    p.x = 0.004 + 0.6 * p.x;
                }
            }
            let result = s.solve_prepared(mesh, clearance).unwrap();
            let area = std::f64::consts::PI
                * (0.01_f64.powi(2) - if annular { 0.004_f64.powi(2) } else { 0. });
            assert!((result.source_area_m2 / area - 1.).abs() < 1e-12);
            assert!((result.fluid_volume_m3 / (area * 0.03) - 1.).abs() < 1e-12);
            for p in &result.points {
                let z = Complex64::new(
                    p.input_impedance_pa_s_per_m3[0],
                    p.input_impedance_pa_s_per_m3[1],
                );
                let z0 = s.air_density_kg_per_m3 * s.sound_speed_m_per_s / area;
                assert!((z / Complex64::new(z0, 0.) - Complex64::new(1., 0.)).norm() < 0.001);
                let transfer = Complex64::new(
                    p.mouth_pressure_per_source_velocity_pa_s_per_m[0],
                    p.mouth_pressure_per_source_velocity_pa_s_per_m[1],
                );
                let exact = Complex64::from_polar(
                    s.air_density_kg_per_m3 * s.sound_speed_m_per_s,
                    -TAU * p.frequency_hz * 0.03 / s.sound_speed_m_per_s,
                );
                assert!((transfer / exact - Complex64::new(1., 0.)).norm() < 0.001);
                let expected =
                    s.air_density_kg_per_m3 * s.sound_speed_m_per_s * area * 0.1_f64.powi(2);
                assert!((p.source_power_w / expected - 1.).abs() < 0.001);
                assert!(p.relative_power_closure < 1e-10);
                assert!(p.relative_residual < 1e-10);
            }
        }
    }

    #[test]
    fn ring_is_a_removed_solid_with_caps_and_positive_clearance_and_resistive_loss() {
        let mut s = plugged();
        let a = s.solve().unwrap();
        let ring = s
            .guide
            .phase_plug
            .as_ref()
            .unwrap()
            .annular_ring
            .as_ref()
            .unwrap();
        for e in &a.mesh.elements {
            let center = e
                .nodes
                .iter()
                .map(|&i| a.mesh.nodes[i])
                .fold([0., 0.], |a, p| [a[0] + p.x / 3., a[1] + p.y / 3.]);
            let [z0, z1] = ring.axial_bounds_m;
            if center[1] > z0 && center[1] < z1 {
                let t = (center[1] - z0) / (z1 - z0);
                let inner = ring.inner_radius_m[0] * (1. - t) + ring.inner_radius_m[1] * t;
                let outer = ring.outer_radius_m[0] * (1. - t) + ring.outer_radius_m[1] * t;
                assert!(center[0] <= inner + 1e-14 || center[0] >= outer - 1e-14);
            }
        }
        assert!(a.minimum_sampled_clearance_m >= 0.0005);
        assert!(
            a.mesh
                .boundaries
                .iter()
                .any(|b| b.marker == RING && b.nodes.iter().all(|&i| a.mesh.nodes[i].y == 0.01))
        );
        s.rigid_walls = false;
        let b = s.solve().unwrap();
        for p in &b.points {
            assert!(p.wall_power_w > 0.);
            assert!(p.relative_power_closure < 1e-10);
        }
        assert!(
            a.points
                .iter()
                .zip(&b.points)
                .any(|(a, b)| a.input_impedance_pa_s_per_m3 != b.input_impedance_pa_s_per_m3)
        );
    }

    #[test]
    fn complex_source_rotation_and_scaling_preserve_impedance_and_scale_rms_work() {
        let s = plugged();
        let a = s.solve().unwrap();
        let mut s = s;
        s.source_velocity_rms_m_per_s = [0., 0.2];
        let b = s.solve().unwrap();
        for (a, b) in a.points.iter().zip(&b.points) {
            for j in 0..2 {
                assert!(
                    (a.input_impedance_pa_s_per_m3[j] - b.input_impedance_pa_s_per_m3[j]).abs()
                        < 1e-7
                );
            }
            assert!((b.source_power_w / a.source_power_w - 4.).abs() < 1e-10);
            for (a, b) in a.pressure_rms_pa.iter().zip(&b.pressure_rms_pa) {
                assert!((b[0] + 2. * a[1]).abs() < 1e-9);
                assert!((b[1] - 2. * a[0]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn crossed_clearances_invalid_travel_asymmetry_and_capacity_fail_before_solving() {
        let mut s = plugged();
        s.guide.phase_plug.as_mut().unwrap().source_travel_m = 0.01;
        assert!(s.prepare_mesh().is_err());
        let mut s = plugged();
        s.guide
            .phase_plug
            .as_mut()
            .unwrap()
            .annular_ring
            .as_mut()
            .unwrap()
            .outer_radius_m = [0.05, 0.06];
        assert!(s.prepare_mesh().is_err());
        let mut s = plugged();
        s.guide.vertical_spline[0][1] += 0.001;
        assert!(s.prepare_mesh().is_err());
        let s = plugged();
        let (mesh, _) = s.prepare_mesh().unwrap();
        let mut stations: Vec<_> = mesh.nodes.iter().map(|p| p.y).collect();
        stations.sort_by(f64::total_cmp);
        stations.dedup();
        assert!(
            stations
                .windows(2)
                .all(|p| p[1] - p[0] > 32. * f64::EPSILON * s.guide.depth_m)
        );
        assert!(stations.contains(&0.01) && stations.contains(&0.02));
        let mut s = plugged();
        s.axial_cells = 128;
        s.radial_cells_per_band = 32;
        assert!(s.prepare_mesh().unwrap_err().contains("900"));
    }
}
