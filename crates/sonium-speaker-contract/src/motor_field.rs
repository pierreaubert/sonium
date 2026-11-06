//! Product-owned motor geometry and portable static magnetic study settings.
//!
//! Physical definitions are shared by studies under stable IDs. Exterior
//! truncation, mesh resolution, DC operating point and constitutive selection
//! belong to each study. This contract links neither FEM nor a renderer and
//! makes no automatic material, numerical-cohort or hardware qualification claim.

// Rust guideline compliant 2026-10-09
use crate::document::DocumentError;
use serde::{Deserialize, Serialize};

/// Meridional rectangular bounds, in meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    /// Inner and outer radius.
    pub radius_m: [f64; 2],
    /// Lower and upper axial coordinate.
    pub axial_m: [f64; 2],
}
/// Linear recoil or constant-permeability physical region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    /// Unique material-region name.
    pub name: String,
    /// Meridional cross section.
    pub bounds: Bounds,
    /// Constant/recoil relative permeability; B–H studies may explicitly override steel.
    pub relative_permeability: f64,
    /// Signed radial and axial remanence, in teslas.
    pub remanence_rz_t: [f64; 2],
}
/// Reference azimuthal direction for positive winding current.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindingDirection {
    /// Positive azimuthal current.
    Forward,
    /// Negative azimuthal current.
    Reversed,
}
/// One uniformly filled winding in air.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Winding {
    /// Meridional winding cross section.
    pub bounds: Bounds,
    /// Active conductor turns.
    pub turns: u32,
    /// Reference azimuthal direction.
    pub orientation: WindingDirection,
}
/// Physical motor geometry independent of numerical exterior boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    /// Nonoverlapping named magnetic regions.
    pub regions: Vec<Region>,
    /// Independent winding references sharing one physical motor.
    /// Static field execution currently admits two; other counts remain explicit definitions.
    pub windings: Vec<Winding>,
}
/// Explicit monotone material table and declared origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// Exact nonremanent region to override.
    pub region: String,
    /// Increasing (B tesla, H ampere/meter) pairs, starting at the origin.
    pub bh_points_t_a_per_m: Vec<(f64, f64)>,
    /// Declared origin, including assumed extensions; not a validation certificate.
    pub provenance: String,
    /// Declared start of an assumed high-B extension, in tesla.
    ///
    /// Must equal a supplied table knot before its endpoint. Absence means
    /// unknown, not no extension. This does not certify the preceding curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumed_extension_from_b_t: Option<f64>,
}
/// One physical motor owned by the common product.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    /// Stable motor identity referenced by studies.
    pub id: String,
    /// Optional existing product driver; absent denotes an explicit independent component.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_id: Option<String>,
    /// Physical geometry/material origin; unknown measurements stay unknown.
    pub provenance: String,
    /// Shared physical geometry.
    pub geometry: Geometry,
    /// Declared B–H overrides, retained even in an explicitly linear study.
    pub materials: Vec<Material>,
}
/// Homogeneous-potential exterior truncation, in the motor's local frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    /// Outer radius in meters; the axis is r=0.
    pub outer_radius_m: f64,
    /// Lower and upper axial boundaries in meters.
    pub axial_domain_m: [f64; 2],
}
/// Explicit field mesh and per-state admission limits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resolution {
    /// Uniform interior maximum cell size, in meters.
    pub maximum_cell_size_m: f64,
    /// Minimum subdivisions between every pair of physical feature coordinates.
    pub subdivisions_per_strip: usize,
    /// Maximum admitted nodes, checked by the worker before mesh allocation.
    pub maximum_nodes: usize,
    /// Triangle quadrature order.
    pub quadrature_order: usize,
    /// Maximum recovered quadrature samples in each state.
    pub maximum_quadrature_states: usize,
}
/// Bounded nonlinear solve and optional numerical acceleration settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    /// Source-continuation steps in an uninitialized or fresh coarse solve.
    pub continuation_steps: usize,
    /// Maximum Newton corrections per continuation step.
    pub maximum_iterations: usize,
    /// Maximum line-search halvings per correction.
    pub maximum_backtracks: usize,
    /// Optional exterior-air grading scale, in meters; physical cells remain unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exterior_grading_length_m: Option<f64>,
    /// Optional fresh coarse subdivision count used only to initialize fine Newton.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_initialization_subdivisions: Option<usize>,
}
/// Explicit constitutive choice for a shared physical definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialModel {
    /// Use region permeabilities/recoil laws; B–H tables remain retained but inactive.
    RegionPermeability,
    /// Apply the definition's explicitly supplied nonremanent B–H overrides.
    DeclaredBhCurves,
}
/// Static field study referring to one product-owned motor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    /// Existing physical motor identity.
    pub motor_id: String,
    /// Explicit constitutive choice, never inferred from a display label.
    pub material_model: MaterialModel,
    /// Declared DC winding currents, in amperes.
    pub bias_current_a: [f64; 2],
    /// Numerical exterior boundaries.
    pub domain: Domain,
    /// Field discretization and admission bounds.
    pub resolution: Resolution,
    /// Actual nonlinear solver budgets and acceleration settings.
    pub config: SolverConfig,
}

fn invalid(path: &str, message: &str) -> DocumentError {
    DocumentError {
        path: format!("motor.{path}"),
        message: message.into(),
    }
}
fn text(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum
}
fn valid_bounds(b: Bounds) -> bool {
    // Same minimum feature as the field mesher; never silently merge interfaces.
    b.radius_m.iter().chain(&b.axial_m).all(|x| x.is_finite())
        && b.radius_m[0] >= 0.0
        && b.radius_m[1] - b.radius_m[0] >= 1e-7
        && b.axial_m[1] - b.axial_m[0] >= 1e-7
}
fn overlap(a: Bounds, b: Bounds) -> bool {
    a.radius_m[1].min(b.radius_m[1]) > a.radius_m[0].max(b.radius_m[0])
        && a.axial_m[1].min(b.axial_m[1]) > a.axial_m[0].max(b.axial_m[0])
}
impl Definition {
    /// Validate physical shape, winding references and supplied material tables.
    ///
    /// # Errors
    /// Rejects ambiguous IDs, invalid/overlapping geometry and unsupported B–H overrides.
    pub fn validate(&self) -> Result<(), DocumentError> {
        if !text(&self.id, 128)
            || !text(&self.provenance, 4096)
            || self.driver_id.as_ref().is_some_and(|id| !text(id, 128))
            || self.geometry.regions.len() > 32
            || !(1..=32).contains(&self.geometry.windings.len())
            || self.materials.len() > self.geometry.regions.len()
        {
            return Err(invalid(
                "definition",
                "invalid identity, provenance or region count",
            ));
        }
        for (i, r) in self.geometry.regions.iter().enumerate() {
            if !text(&r.name, 128)
                || !valid_bounds(r.bounds)
                || !r.relative_permeability.is_finite()
                || r.relative_permeability <= 0.0
                || r.remanence_rz_t.iter().any(|x| !x.is_finite())
                || self.geometry.regions[..i]
                    .iter()
                    .any(|p| p.name == r.name || overlap(p.bounds, r.bounds))
            {
                return Err(invalid(
                    "geometry.regions",
                    "invalid, duplicate or overlapping material region",
                ));
            }
        }
        for w in &self.geometry.windings {
            if !valid_bounds(w.bounds)
                || w.bounds.radius_m[0] <= 0.0
                || !(1..=10000).contains(&w.turns)
                || self
                    .geometry
                    .regions
                    .iter()
                    .any(|r| overlap(r.bounds, w.bounds))
            {
                return Err(invalid(
                    "geometry.windings",
                    "windings must be separate nonempty air regions with valid turns",
                ));
            }
        }
        for (i, w) in self.geometry.windings.iter().enumerate() {
            if self.geometry.windings[..i]
                .iter()
                .any(|p| overlap(p.bounds, w.bounds))
            {
                return Err(invalid("geometry.windings", "windings overlap"));
            }
        }
        for (i, m) in self.materials.iter().enumerate() {
            let r = self
                .geometry
                .regions
                .iter()
                .find(|r| r.name == m.region)
                .ok_or_else(|| invalid("materials.region", "unknown physical region"))?;
            if r.remanence_rz_t != [0.0; 2]
                || self.materials[..i].iter().any(|p| p.region == m.region)
                || !text(&m.provenance, 4096)
                || !(2..=4096).contains(&m.bh_points_t_a_per_m.len())
                || m.bh_points_t_a_per_m[0] != (0.0, 0.0)
                || m.bh_points_t_a_per_m
                    .iter()
                    .any(|&(b, h)| !b.is_finite() || !h.is_finite() || b < 0.0 || h < 0.0)
                || m.bh_points_t_a_per_m.windows(2).any(|p| {
                    p[1].0 <= p[0].0
                        || p[1].1 <= p[0].1
                        || !((p[1].1 - p[0].1) / (p[1].0 - p[0].0)).is_finite()
                })
            {
                return Err(invalid(
                    "materials",
                    "ambiguous, remanent or nonmonotone B-H override",
                ));
            }
            if m.assumed_extension_from_b_t.is_some_and(|boundary| {
                !boundary.is_finite()
                    || !m.bh_points_t_a_per_m[..m.bh_points_t_a_per_m.len() - 1]
                        .iter()
                        .any(|point| point.0 == boundary)
            }) {
                return Err(invalid(
                    "materials.assumed_extension_from_b_t",
                    "extension boundary must be a finite supplied knot before the endpoint",
                ));
            }
        }
        Ok(())
    }
}
impl Study {
    /// Validate the selected physical source and numerical controls before admission.
    ///
    /// Actual node/quadrature counts are checked again before worker mesh allocation.
    /// No supplied curve, requested fidelity or source identity is silently substituted.
    ///
    /// # Errors
    /// Rejects source mismatches, unsupported models, invalid domains and invalid budgets.
    pub fn validate(&self, source: &Definition) -> Result<(), DocumentError> {
        source.validate()?;
        if source.geometry.windings.len() != 2 {
            return Err(invalid(
                "study.windings",
                "this static executor currently requires exactly two windings; no dummy or truncated winding is substituted",
            ));
        }
        if self.motor_id != source.id {
            return Err(invalid("study.motor_id", "source identity mismatch"));
        }
        if self.material_model == MaterialModel::DeclaredBhCurves && source.materials.is_empty() {
            return Err(invalid(
                "study.material_model",
                "no declared B-H curves are available",
            ));
        }
        let d = self.domain;
        let r = self.resolution;
        let c = self.config;
        if !d.outer_radius_m.is_finite()
            || d.outer_radius_m <= 0.0
            || d.outer_radius_m > 1.0
            || d.axial_domain_m.iter().any(|x| !x.is_finite())
            || !(1e-7..=2.0).contains(&(d.axial_domain_m[1] - d.axial_domain_m[0]))
        {
            return Err(invalid(
                "study.domain",
                "invalid speaker-scale exterior domain",
            ));
        }
        for b in source
            .geometry
            .regions
            .iter()
            .map(|r| r.bounds)
            .chain(source.geometry.windings.iter().map(|w| w.bounds))
        {
            if b.radius_m[1] >= d.outer_radius_m
                || b.axial_m[0] <= d.axial_domain_m[0]
                || b.axial_m[1] >= d.axial_domain_m[1]
            {
                return Err(invalid(
                    "study.domain",
                    "all physical regions need an exterior air buffer",
                ));
            }
        }
        if self.bias_current_a.iter().any(|x| !x.is_finite())
            || !r.maximum_cell_size_m.is_finite()
            || r.maximum_cell_size_m <= 0.0
            || !(1..=128).contains(&r.subdivisions_per_strip)
            || !(16..=2000000).contains(&r.maximum_nodes)
            || !(2..=12).contains(&r.quadrature_order)
            || !(1..=32000000).contains(&r.maximum_quadrature_states)
            || !(1..=64).contains(&c.continuation_steps)
            || !(1..=128).contains(&c.maximum_iterations)
            || !(1..=32).contains(&c.maximum_backtracks)
            || c.exterior_grading_length_m
                .is_some_and(|s| !s.is_finite() || !(1e-7..=2.0).contains(&s))
            || c.bias_initialization_subdivisions.is_some_and(|n| {
                n == 0
                    || n >= r.subdivisions_per_strip
                    || !(r.maximum_cell_size_m * r.subdivisions_per_strip as f64 / n as f64)
                        .is_finite()
            })
        {
            return Err(invalid(
                "study.settings",
                "invalid currents, mesh or solver admission limits",
            ));
        }
        estimate_valid(source, self)?;
        Ok(())
    }
}

/// Reported static winding parameters in the declared current references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    /// Axial Lorentz contribution, in tesla meters; not complete incremental moving force.
    pub lorentz_force_factor_tm: [f64; 2],
    /// Total DC flux linkage, in webers.
    pub bias_flux_linkage_wb: [f64; 2],
    /// All raw differential inductance entries, in henries.
    pub differential_inductance_h: [[f64; 2]; 2],
}
/// Producer-reported equation checks, distinct from independent convergence evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlgebraicChecks {
    /// Bias and two incremental-system residuals.
    pub true_relative_residuals: [f64; 3],
    /// Nonlinear constitutive/source work closure defect.
    pub bias_work_relative_defect: f64,
    /// Each incremental tensor-energy/source work defect.
    pub incremental_energy_relative_defects: [f64; 2],
    /// Raw off-diagonal reciprocity defect.
    pub reciprocity_relative_defect: f64,
}
/// Exact original field and small native-facing summary from a fresh worker solve.
///
/// Original nodal fields and coarse initialization are retained without display
/// simplification. Mesh/domain/grading/quadrature and material qualification are
/// UNASSESSED here: equation closure alone cannot establish them. The independently
/// retained qualification cohorts are separate evidence, never inferred from a label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultData {
    /// Optional worker-prepared display cache; original fields remain authoritative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_view: Option<crate::motor_field_view::Samples>,
    /// Explicit display preparation failure; never discards original scientific fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_view_error: Option<String>,
    /// Stable result discriminator, independent of the outer job protocol.
    pub format: String,
    /// Result-envelope format, currently1.
    pub schema_version: u32,
    /// Actual implemented backend; currently CPU only.
    pub actual_backend: String,
    /// Actual scalar arithmetic; currently f64 only.
    pub precision: String,
    /// Worker computation/encoding time, in seconds; not a latency guarantee.
    pub elapsed_s: f64,
    /// Exact physical source used by the worker.
    pub motor: Definition,
    /// Exact numerical study used by the worker.
    pub study: Study,
    /// SHA-256 of the canonical source/study tuple.
    pub source_sha256: String,
    /// Exact UTF-8 extraction JSON, including all nodal and coarse fields.
    pub field_json: String,
    /// SHA-256 of the exact original extraction bytes.
    pub field_sha256: String,
    /// Reported grid size; not an estimate of an error bound.
    pub mesh_nodes: usize,
    /// Reported P1 triangle count.
    pub mesh_triangles: usize,
    /// Signed parameters from this actual operating point.
    pub parameters: Parameters,
    /// Actual worker closure diagnostics; independent numerical qualification is unassessed.
    pub algebraic_checks: AlgebraicChecks,
}

/// Field-independent result metadata for bounded external scientific artifacts.
///
/// This retains all original result metadata and the optional display cache.
/// Deserialization alone never establishes source binding or field integrity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    /// Optional worker-prepared display cache; original fields remain authoritative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_view: Option<crate::motor_field_view::Samples>,
    /// Explicit display preparation failure; never discards original scientific fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_view_error: Option<String>,
    /// Stable result discriminator, independent of the outer job protocol.
    pub format: String,
    /// Result-envelope format, currently1.
    pub schema_version: u32,
    /// Actual implemented backend; currently CPU only.
    pub actual_backend: String,
    /// Actual scalar arithmetic; currently f64 only.
    pub precision: String,
    /// Worker computation/encoding time, in seconds; not a latency guarantee.
    pub elapsed_s: f64,
    /// Exact physical source used by the worker.
    pub motor: Definition,
    /// Exact numerical study used by the worker.
    pub study: Study,
    /// SHA-256 of the canonical source/study tuple.
    pub source_sha256: String,
    /// SHA-256 of the exact original extraction bytes.
    pub field_sha256: String,
    /// Reported grid size; not an estimate of an error bound.
    pub mesh_nodes: usize,
    /// Reported P1 triangle count.
    pub mesh_triangles: usize,
    /// Signed parameters from this actual operating point.
    pub parameters: Parameters,
    /// Actual worker closure diagnostics; independent numerical qualification is unassessed.
    pub algebraic_checks: AlgebraicChecks,
}

/// Hash a physical motor and its exact numerical study without linking a solver.
///
/// # Errors
/// Rejects invalid source/study inputs and serialization failures.
pub fn source_sha256(motor: &Definition, study: &Study) -> Result<String, DocumentError> {
    use sha2::{Digest, Sha256};
    study.validate(motor)?;
    let raw = serde_json::to_vec(&(motor, study))
        .map_err(|_| invalid("source", "serialization failed"))?;
    Ok(format!("{:x}", Sha256::digest(raw)))
}

/// Exact structured-grid admission counts for one numerical field state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridEstimate {
    /// P1 nodes in the actual tensor grid.
    pub nodes: usize,
    /// Meridional triangles.
    pub triangles: usize,
    /// Recovered quadrature samples in each state.
    pub quadrature_samples_per_state: usize,
    /// Separate fresh coarse initialization counts, when requested.
    pub initialization: Option<Box<GridEstimate>>,
}
fn grid_counts(
    source: &Definition,
    study: &Study,
    resolution: Resolution,
) -> Result<GridEstimate, DocumentError> {
    let mut radial = vec![0.0, study.domain.outer_radius_m];
    let mut axial = study.domain.axial_domain_m.to_vec();
    let mut rmax = 0.0_f64;
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for b in source
        .geometry
        .regions
        .iter()
        .map(|r| r.bounds)
        .chain(source.geometry.windings.iter().map(|w| w.bounds))
    {
        radial.extend(b.radius_m);
        axial.extend(b.axial_m);
        rmax = rmax.max(b.radius_m[1]);
        zmin = zmin.min(b.axial_m[0]);
        zmax = zmax.max(b.axial_m[1]);
    }
    let count = |mut points: Vec<f64>, interior: [f64; 2]| -> Result<usize, DocumentError> {
        points.sort_by(f64::total_cmp);
        points.dedup();
        let mut total = 1usize;
        for pair in points.windows(2) {
            let width = pair[1] - pair[0];
            if width < 1e-7 {
                return Err(invalid(
                    "study.mesh_features",
                    "distinct interfaces are below mesher resolution",
                ));
            }
            let raw = if let Some(scale) = study
                .config
                .exterior_grading_length_m
                .filter(|_| pair[1] <= interior[0] || pair[0] >= interior[1])
            {
                ((width / scale).ln_1p() / (resolution.maximum_cell_size_m / scale).ln_1p()).ceil()
            } else {
                (width / resolution.maximum_cell_size_m).ceil()
            };
            if !raw.is_finite() || raw > resolution.maximum_nodes as f64 {
                return Err(invalid(
                    "study.mesh_budget",
                    "coordinate count exceeds the node budget",
                ));
            }
            total = total.saturating_add((raw as usize).max(resolution.subdivisions_per_strip));
        }
        Ok(total)
    };
    let nr = count(radial, [0.0, rmax])?;
    let nz = count(axial, [zmin, zmax])?;
    let nodes = nr.saturating_mul(nz);
    let triangles = (nr - 1).saturating_mul(nz - 1).saturating_mul(2);
    // Positive triangle rules used by the shared FEM API; larger orders use Duffy q×q.
    let q = match resolution.quadrature_order {
        2 => 3,
        3 | 4 => 6,
        5 => 7,
        6 => 12,
        q => q * q,
    };
    let quadrature_samples_per_state = triangles.saturating_mul(q);
    if nodes > resolution.maximum_nodes
        || quadrature_samples_per_state > resolution.maximum_quadrature_states
    {
        return Err(invalid(
            "study.mesh_budget",
            "actual node or quadrature count exceeds the declared budget",
        ));
    }
    Ok(GridEstimate {
        nodes,
        triangles,
        quadrature_samples_per_state,
        initialization: None,
    })
}
fn estimate_valid(source: &Definition, study: &Study) -> Result<GridEstimate, DocumentError> {
    let mut estimate = grid_counts(source, study, study.resolution)?;
    if let Some(n) = study.config.bias_initialization_subdivisions {
        let resolution = Resolution {
            maximum_cell_size_m: study.resolution.maximum_cell_size_m
                * study.resolution.subdivisions_per_strip as f64
                / n as f64,
            subdivisions_per_strip: n,
            ..study.resolution
        };
        estimate.initialization = Some(Box::new(grid_counts(source, study, resolution)?));
    }
    Ok(estimate)
}
impl Study {
    /// Return actual grid counts without allocating a mesh or linking FEM.
    ///
    /// Each fine/coarse grid requires a bias and two winding derivatives. Newton
    /// and continuation work are additional; these are not latency estimates.
    ///
    /// # Errors
    /// Rejects invalid source/settings or counts beyond the declared admission budgets.
    pub fn estimate(&self, source: &Definition) -> Result<GridEstimate, DocumentError> {
        self.validate(source)?;
        estimate_valid(source, self)
    }
}

/// Canonical static motor result discriminator.
pub const RESULT_FORMAT: &str = "sonium-motor-field-result-v1";

#[derive(Deserialize)]
struct RawGeometry {
    outer_radius_m: f64,
    axial_domain_m: [f64; 2],
    regions: Vec<Region>,
    windings: Vec<Winding>,
}
#[derive(Deserialize)]
struct RawBias {
    true_relative_residual: f64,
    work_relative_defect: f64,
}
#[derive(Deserialize)]
struct RawIncrement {
    true_relative_residual: f64,
    energy_relative_defect: f64,
}
#[derive(Deserialize)]
struct RawBinding {
    geometry: RawGeometry,
    resolution: Resolution,
    config: SolverConfig,
    materials: Vec<Material>,
    bias_current_a: [f64; 2],
    lorentz_force_factor_tm: [f64; 2],
    bias_flux_linkage_wb: [f64; 2],
    differential_inductance_h: [[f64; 2]; 2],
    bias: RawBias,
    unit_current: [RawIncrement; 2],
    reciprocity_relative_defect: f64,
}
impl ResultData {
    /// Capture all metadata without copying the original field string.
    pub fn metadata(&self) -> Metadata {
        Metadata {
            field_view: self.field_view.clone(),
            field_view_error: self.field_view_error.clone(),
            format: self.format.clone(),
            schema_version: self.schema_version,
            actual_backend: self.actual_backend.clone(),
            precision: self.precision.clone(),
            elapsed_s: self.elapsed_s,
            motor: self.motor.clone(),
            study: self.study.clone(),
            source_sha256: self.source_sha256.clone(),
            field_sha256: self.field_sha256.clone(),
            mesh_nodes: self.mesh_nodes,
            mesh_triangles: self.mesh_triangles,
            parameters: self.parameters.clone(),
            algebraic_checks: self.algebraic_checks.clone(),
        }
    }

    /// Join metadata and original bytes without changing the legacy wire format.
    ///
    /// # Errors
    /// Rejects changed original fields or inconsistent metadata/source bindings.
    pub fn from_original(metadata: Metadata, field_json: String) -> Result<Self, DocumentError> {
        let result = Self {
            field_view: metadata.field_view,
            field_view_error: metadata.field_view_error,
            format: metadata.format,
            schema_version: metadata.schema_version,
            actual_backend: metadata.actual_backend,
            precision: metadata.precision,
            elapsed_s: metadata.elapsed_s,
            motor: metadata.motor,
            study: metadata.study,
            source_sha256: metadata.source_sha256,
            field_sha256: metadata.field_sha256,
            mesh_nodes: metadata.mesh_nodes,
            mesh_triangles: metadata.mesh_triangles,
            parameters: metadata.parameters,
            algebraic_checks: metadata.algebraic_checks,
            field_json,
        };
        result.validate_binding()?;
        Ok(result)
    }

    /// Verify source identity, original bytes and reported scalar consistency.
    ///
    /// # Errors
    /// Rejects unsupported formats, malformed originals, changed bindings or
    /// failed producer diagnostics. This does not qualify physical accuracy.
    pub fn validate_binding(&self) -> Result<(), DocumentError> {
        use sha2::{Digest, Sha256};
        let metadata = self.metadata();
        metadata.validate_header()?;
        if format!("{:x}", Sha256::digest(self.field_json.as_bytes())) != self.field_sha256 {
            return Err(invalid(
                "result.field_json",
                "original field digest changed",
            ));
        }
        let raw = serde_json::from_str(&self.field_json)
            .map_err(|_| invalid("result.field_json", "malformed original extraction"))?;
        metadata.validate_raw(raw)
    }
}

impl Metadata {
    /// Validate source, mesh, display cache and reported diagnostic gates.
    ///
    /// No field is read and no independent numerical qualification is inferred.
    ///
    /// # Errors
    /// Rejects malformed metadata, invalid source/settings or inconsistent counts.
    pub fn validate_header(&self) -> Result<(), DocumentError> {
        if let Some(view) = &self.field_view {
            view.validate(&self.field_sha256)
                .map_err(|e| invalid("result.field_view", &e))?;
        }
        if self
            .field_view_error
            .as_ref()
            .is_some_and(|error| !text(error, 4096) || self.field_view.is_some())
        {
            return Err(invalid(
                "result.field_view",
                "ambiguous or invalid display preparation status",
            ));
        }
        let estimate = self.study.estimate(&self.motor)?;
        if self.schema_version != 1
            || self.actual_backend != "cpu"
            || self.precision != "f64"
            || !self.elapsed_s.is_finite()
            || self.elapsed_s < 0.0
            || self.format != RESULT_FORMAT
            || self.source_sha256 != source_sha256(&self.motor, &self.study)?
            || self.field_sha256.len() != 64
            || !self
                .field_sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            || self.mesh_nodes != estimate.nodes
            || self.mesh_triangles != estimate.triangles
        {
            return Err(invalid(
                "result",
                "unsupported format, changed source/bytes or inconsistent mesh counts",
            ));
        }
        let parameters = &self.parameters;
        let checks = &self.algebraic_checks;
        if parameters
            .lorentz_force_factor_tm
            .iter()
            .chain(&parameters.bias_flux_linkage_wb)
            .chain(parameters.differential_inductance_h.iter().flatten())
            .any(|x| !x.is_finite())
            || checks
                .true_relative_residuals
                .iter()
                .chain(std::iter::once(&checks.reciprocity_relative_defect))
                .any(|x| !x.is_finite() || *x < 0.0 || *x > 1e-9)
            || checks
                .incremental_energy_relative_defects
                .iter()
                .chain(std::iter::once(&checks.bias_work_relative_defect))
                .any(|x| !x.is_finite() || *x < 0.0 || *x > 1e-8)
        {
            return Err(invalid(
                "result.algebraic_checks",
                "nonfinite parameter or failed producer closure diagnostic",
            ));
        }
        Ok(())
    }

    /// Stream original field bindings while checking exact length and digest.
    ///
    /// Large nodal arrays are skipped while reading source/scalar bindings.
    /// The64KiB reader buffer and declared artifact bound limit read-ahead;
    /// fields remain external and are never accumulated in a JSON string.
    /// Producer diagnostics are not independent field-equation recovery.
    ///
    /// # Errors
    /// Rejects invalid metadata, over-budget/truncated/changed originals, trailing
    /// data, source/scalar disagreement or failed producer closure diagnostics.
    pub fn validate_original(
        &self,
        reader: impl std::io::Read,
        bytes: u64,
    ) -> Result<(), DocumentError> {
        use sha2::Digest;
        self.validate_header()?;
        if bytes == 0 || bytes > crate::motor_field_artifact::MAX_FIELD_BYTES {
            return Err(invalid(
                "result.field",
                "external field size exceeds its declared artifact budget",
            ));
        }
        let mut checked = crate::motor_field_artifact::DigestReader::new(reader.take(bytes + 1));
        let raw: RawBinding = serde_json::from_reader(std::io::BufReader::with_capacity(
            crate::motor_field_artifact::IO_CHUNK_BYTES,
            &mut checked,
        ))
        .map_err(|_| {
            invalid(
                "result.field",
                "malformed original extraction or field read failed",
            )
        })?;
        if checked.bytes != bytes || format!("{:x}", checked.digest.finalize()) != self.field_sha256
        {
            return Err(invalid(
                "result.field",
                "original field length or digest changed",
            ));
        }
        self.validate_raw(raw)
    }

    fn validate_raw(&self, raw: RawBinding) -> Result<(), DocumentError> {
        let active = if self.study.material_model == MaterialModel::DeclaredBhCurves {
            self.motor.materials.as_slice()
        } else {
            &[]
        };
        let parameters = Parameters {
            lorentz_force_factor_tm: raw.lorentz_force_factor_tm,
            bias_flux_linkage_wb: raw.bias_flux_linkage_wb,
            differential_inductance_h: raw.differential_inductance_h,
        };
        let checks = AlgebraicChecks {
            true_relative_residuals: [
                raw.bias.true_relative_residual,
                raw.unit_current[0].true_relative_residual,
                raw.unit_current[1].true_relative_residual,
            ],
            bias_work_relative_defect: raw.bias.work_relative_defect,
            incremental_energy_relative_defects: std::array::from_fn(|i| {
                raw.unit_current[i].energy_relative_defect
            }),
            reciprocity_relative_defect: raw.reciprocity_relative_defect,
        };
        if raw.geometry.outer_radius_m != self.study.domain.outer_radius_m
            || raw.geometry.axial_domain_m != self.study.domain.axial_domain_m
            || raw.geometry.regions != self.motor.geometry.regions
            || raw.geometry.windings != self.motor.geometry.windings
            // The original executor accepts constitutive tables, not source-only
            // extension annotations. Bind every original constitutive field;
            // full annotated source identity is checked by source_sha256 above.
            || raw.materials.len() != active.len()
            || raw.materials.iter().zip(active).any(|(raw, source)| {
                raw.region != source.region
                    || raw.bh_points_t_a_per_m != source.bh_points_t_a_per_m
                    || raw.provenance != source.provenance
                    || raw.assumed_extension_from_b_t.is_some()
            })
            || raw.resolution != self.study.resolution
            || raw.config != self.study.config
            || raw.bias_current_a != self.study.bias_current_a
            || parameters != self.parameters
            || checks != self.algebraic_checks
        {
            return Err(invalid(
                "result.binding",
                "original field source, numerical settings or reported parameters disagree",
            ));
        }
        Ok(())
    }
}
