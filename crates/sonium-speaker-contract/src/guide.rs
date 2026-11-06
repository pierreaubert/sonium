//! Portable resolved guide inputs and complete retained component results.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod radiation;
#[doc(inline)]
pub use radiation::{BaffledRadiationPoint, BaffledRadiationPolicy};

/// Explicit local, duct or infinite-baffle mouth boundary.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum MouthTermination {
    /// Local normal-incidence impedance rho*c.
    #[default]
    LocalMatched,
    /// All discrete radial modes of a semi-infinite uniform rigid duct.
    UniformRigidDuct { max_transverse_dofs: usize },
    /// Coupled annular Rayleigh radiation into an infinite rigid baffle half-space.
    InfiniteRigidBaffle { quadrature: BaffledRadiationPolicy },
}
impl MouthTermination {
    /// Human-readable physical assumption for native/result clients.
    pub fn label(&self) -> &'static str {
        match self {
            Self::LocalMatched => "Local matching (rho*c)",
            Self::UniformRigidDuct { .. } => "Uniform rigid duct continuation",
            Self::InfiniteRigidBaffle { .. } => "Infinite rigid baffle (half-space radiation)",
        }
    }
}

/// Declared component linear algebra policy.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case", deny_unknown_fields)]
pub enum GuideSolver {
    /// Original reference with at most 900 pressure nodes.
    #[default]
    DenseReference,
    /// Exact sparse LU with post-factorization payload acceptance.
    SparseLu {
        max_prepared_nodes: usize,
        max_factor_bytes: usize,
    },
}

/// Assumed or measured tapered annular solid, in local guide coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnnularRing {
    /// Ring start and end axial coordinates in meters.
    pub axial_bounds_m: [f64; 2],
    /// Ring inner radius at each axial endpoint, in meters.
    pub inner_radius_m: [f64; 2],
    /// Ring outer radius at each axial endpoint, in meters.
    pub outer_radius_m: [f64; 2],
}
/// Portable wire representation of the product-owned central-body geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhasePlug {
    /// Zero-radius central-body tip position in meters.
    pub tip_z_m: f64,
    /// Central-body radius at the guide mouth, in meters.
    pub mouth_radius_m: f64,
    /// Dimensionless exponential-profile growth.
    pub exponential_growth: f64,
    /// Required declared fluid clearance in meters.
    pub minimum_clearance_m: f64,
    /// Declared planar-source travel allowance in meters.
    pub source_travel_m: f64,
    /// Optional independently tapered annular solid.
    pub annular_ring: Option<AnnularRing>,
}
/// Guide profile and source identity; shape execution remains product-owned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideGeometry {
    /// Prescribed source identity, without inferred physical driver properties.
    pub driver_id: String,
    /// Horizontal profile control points [station t, radius in meters].
    pub horizontal_spline: Vec<[f64; 2]>,
    /// Vertical profile; must equal the horizontal profile for axisymmetry.
    pub vertical_spline: Vec<[f64; 2]>,
    /// Local axial source-to-mouth distance in meters.
    pub depth_m: f64,
    /// Declared real specific surface resistance in Pa s/m.
    pub surface_specific_impedance_pa_s_per_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Optional central body and annular ring.
    pub phase_plug: Option<PhasePlug>,
}
fn degree_one() -> usize {
    1
}

/// Resolved component request, matching the product executor's scientific schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideStudy {
    /// Explicit product-owned guide geometry wire representation.
    pub guide: GuideGeometry,
    /// Base axial intervals, with physical feature stations inserted exactly.
    pub axial_cells: usize,
    /// Radial intervals in each fluid band.
    pub radial_cells_per_band: usize,
    /// Uniform air density in kg/m³.
    pub air_density_kg_per_m3: f64,
    /// Uniform sound speed in m/s.
    pub sound_speed_m_per_s: f64,
    /// Exact rigid walls when true; otherwise declared real surface resistance.
    pub rigid_walls: bool,
    /// Complex prescribed source velocity [real, imaginary] in m/s RMS.
    pub source_velocity_rms_m_per_s: [f64; 2],
    /// Strictly increasing explicit solved frequency grid in hertz.
    pub frequencies_hz: Vec<f64>,
    #[serde(default)]
    /// Explicit linear-algebra and resource policy.
    pub solver: GuideSolver,
    #[serde(default = "degree_one")]
    /// Pressure polynomial degree, one or two.
    pub pressure_degree: usize,
    #[serde(default)]
    /// Declared mouth boundary; no choice represents a finite speaker cabinet.
    pub mouth_termination: MouthTermination,
}
impl GuideStudy {
    /// Checks portable bounds; conforming geometry admission remains with the solver.
    ///
    /// # Errors
    /// Rejects unsupported policies, nonfinite inputs, invalid grids and incompatible mouth models.
    pub fn validate(&self) -> Result<(), String> {
        let in_range = |v: f64, lo: f64, hi: f64| v.is_finite() && (lo..=hi).contains(&v);
        let (axial, radial) = match self.solver {
            GuideSolver::DenseReference => (128, 32),
            GuideSolver::SparseLu {
                max_prepared_nodes,
                max_factor_bytes,
            } => {
                if !(1..=65536).contains(&max_prepared_nodes)
                    || !(1..=512 * 1024 * 1024).contains(&max_factor_bytes)
                {
                    return Err("Invalid explicit sparse guide resource policy".into());
                }
                (512, 128)
            }
        };
        if !(1..=2).contains(&self.pressure_degree)
            || !(2..=axial).contains(&self.axial_cells)
            || !(1..=radial).contains(&self.radial_cells_per_band)
            || !in_range(self.air_density_kg_per_m3, 1e-6, 1e6)
            || !in_range(self.sound_speed_m_per_s, 1., 1e6)
            || self
                .source_velocity_rms_m_per_s
                .iter()
                .any(|v| !v.is_finite())
            || !in_range(
                self.source_velocity_rms_m_per_s[0].hypot(self.source_velocity_rms_m_per_s[1]),
                f64::MIN_POSITIVE,
                0.01 * self.sound_speed_m_per_s,
            )
            || self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() > 128
            || self.frequencies_hz.iter().any(|&f| !in_range(f, 1e-3, 1e8))
            || self.frequencies_hz.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(
                "Invalid guide degree, mesh, medium, source Mach number or explicit frequency grid"
                    .into(),
            );
        }
        if let MouthTermination::UniformRigidDuct {
            max_transverse_dofs,
        } = self.mouth_termination
            && (!self.rigid_walls || !(2..=256).contains(&max_transverse_dofs))
        {
            return Err(
                "Uniform duct continuation requires rigid walls and 2..256 transverse DOFs".into(),
            );
        }
        if let MouthTermination::InfiniteRigidBaffle { quadrature } = &self.mouth_termination {
            quadrature.validate()?;
        }
        let g = &self.guide;
        if g.driver_id.trim().is_empty()
            || g.horizontal_spline != g.vertical_spline
            || !in_range(g.depth_m, 1e-8, 10.)
            || !in_range(g.surface_specific_impedance_pa_s_per_m, 1e-8, 1e15)
        {
            return Err(
                "Invalid axisymmetric guide identity, profiles, depth or surface resistance".into(),
            );
        }
        let knots = &g.horizontal_spline;
        if !(2..=64).contains(&knots.len())
            || knots.first().map(|p| p[0]) != Some(0.)
            || knots.last().map(|p| p[0]) != Some(1.)
            || knots
                .iter()
                .any(|p| !in_range(p[0], 0., 1.) || !in_range(p[1], 1e-8, 10.))
            || knots.windows(2).any(|w| w[0][0] >= w[1][0])
        {
            return Err(
                "Guide knots must span 0..1 with positive radii and strictly increasing stations"
                    .into(),
            );
        }
        if let Some(p) = &g.phase_plug {
            if !in_range(p.tip_z_m, 0., g.depth_m)
                || !in_range(p.mouth_radius_m, 1e-8, 10.)
                || !in_range(p.exponential_growth, -20., 20.)
                || !in_range(p.minimum_clearance_m, 1e-8, 10.)
                || !in_range(p.source_travel_m, 0., 10.)
            {
                return Err("Invalid declared phase-plug geometry or clearance".into());
            }
            if let Some(r) = &p.annular_ring
                && (!in_range(r.axial_bounds_m[0], 0., g.depth_m)
                    || !in_range(r.axial_bounds_m[1], 0., g.depth_m)
                    || r.axial_bounds_m[0] >= r.axial_bounds_m[1]
                    || (0..2).any(|i| {
                        !in_range(r.inner_radius_m[i], 1e-8, 10.)
                            || !in_range(r.outer_radius_m[i], 1e-8, 10.)
                            || r.inner_radius_m[i] >= r.outer_radius_m[i]
                    }))
            {
                return Err("Invalid tapered ring bounds or radii".into());
            }
        }
        Ok(())
    }
}

/// Original meridional node coordinates, with x=radius and y=axial position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideNode {
    /// Radial coordinate in meters.
    pub x: f64,
    /// Local axial coordinate in meters.
    pub y: f64,
    /// Unused Cartesian coordinate, exactly zero for this meridional mesh.
    pub z: f64,
}
/// Original element with all original mesh metadata retained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideElement {
    /// Original node coordinates or node connectivity in solver order.
    pub nodes: Vec<usize>,
    #[serde(flatten)]
    /// All remaining original solver fields, retained without substitution.
    pub metadata: BTreeMap<String, serde_json::Value>,
}
/// Original mesh; unrendered boundary/physical-group metadata remains exportable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideMesh {
    /// Original node coordinates or node connectivity in solver order.
    pub nodes: Vec<GuideNode>,
    /// Original fluid pressure elements, including midpoint indices for P2.
    pub elements: Vec<GuideElement>,
    #[serde(flatten)]
    /// All remaining original solver fields, retained without substitution.
    pub metadata: BTreeMap<String, serde_json::Value>,
}
/// Saved complex pressure and RMS work at one frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuidePoint {
    /// Saved acoustic frequency in hertz.
    pub frequency_hz: f64,
    /// Complex nodal pressure [real, imaginary] in pascals RMS.
    pub pressure_rms_pa: Vec<[f64; 2]>,
    /// Complex source pressure per inward volume flow in Pa s/m³.
    pub input_impedance_pa_s_per_m3: [f64; 2],
    /// Complex average mouth pressure per source velocity in Pa s/m.
    pub mouth_pressure_per_source_velocity_pa_s_per_m: [f64; 2],
    /// RMS work entering at the prescribed source, in watts.
    pub source_power_w: f64,
    /// RMS power leaving through the declared mouth model, in watts.
    pub mouth_power_w: f64,
    /// Declared resistive wall dissipation in watts.
    pub wall_power_w: f64,
    /// Retained relative RMS-work closure defect.
    pub relative_power_closure: f64,
    /// Retained independently recomputed equation residual.
    pub relative_residual: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Complete coupled annular aperture and asymptotic half-space radiation data.
    pub baffled_radiation: Option<BaffledRadiationPoint>,
    #[serde(flatten)]
    /// All remaining original solver fields, retained without substitution.
    pub metadata: BTreeMap<String, serde_json::Value>,
}
/// Complete component result; extra solver diagnostics and modal basis are retained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideResult {
    /// Portable artifact version, currently one.
    pub schema_version: u32,
    /// Exact declared scientific guide request.
    pub study: GuideStudy,
    /// Complete retained fluid mesh and its original metadata.
    pub mesh: GuideMesh,
    /// Saved frequency states in exact request-grid order.
    pub points: Vec<GuidePoint>,
    /// Executor-provided model assumptions and qualification limits.
    pub assumptions: Vec<String>,
    /// Revolved physical fluid volume in m³.
    pub fluid_volume_m3: f64,
    /// Revolved prescribed source area in m².
    pub source_area_m2: f64,
    /// Revolved fluid mouth area in m².
    pub mouth_area_m2: f64,
    /// Minimum fluid clearance over prepared mesh stations, in meters.
    pub minimum_sampled_clearance_m: f64,
    #[serde(flatten)]
    /// All remaining original solver fields, retained without substitution.
    pub metadata: BTreeMap<String, serde_json::Value>,
}
/// Snapshot-bound resolved guide job artifact for native and headless clients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideRun {
    /// Portable artifact version, currently one.
    pub schema_version: u32,
    /// SHA-256 of compact canonical scientific document bytes.
    pub canonical_document_sha256: String,
    /// SHA-256 of the exact admitted immutable project snapshot.
    pub input_snapshot_sha256: String,
    /// Stable canonical study identity.
    pub study_id: String,
    /// Complete retained component result.
    pub result: GuideResult,
}
impl GuideRun {
    /// Validates finite arrays, connectivity, scientific identity and algebraic gates.
    ///
    /// # Errors
    /// Rejects malformed/oversized fields, inconsistent grids, or failed retained solver gates.
    pub fn validate(&self) -> Result<(), String> {
        self.result.study.validate()?;
        let r = &self.result;
        let n = r.mesh.nodes.len();
        let hash = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit());
        if self.schema_version != 1
            || r.schema_version != 1
            || !hash(&self.canonical_document_sha256)
            || !hash(&self.input_snapshot_sha256)
            || self.study_id.is_empty()
            || !(3..=65536).contains(&n)
            || r.mesh.elements.is_empty()
            || r.mesh.elements.len() > 131072
            || r.assumptions.is_empty()
            || r.points.len() != r.study.frequencies_hz.len()
            || [
                r.fluid_volume_m3,
                r.source_area_m2,
                r.mouth_area_m2,
                r.minimum_sampled_clearance_m,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || r.mesh
                .nodes
                .iter()
                .any(|p| !p.x.is_finite() || !p.y.is_finite() || p.x < 0. || p.z != 0.)
        {
            return Err("Invalid guide artifact envelope, physical measures or coordinates".into());
        }
        let node_limit = match r.study.solver {
            GuideSolver::DenseReference => 900,
            GuideSolver::SparseLu {
                max_prepared_nodes, ..
            } => max_prepared_nodes,
        };
        if n > node_limit {
            return Err("Guide result exceeds declared pressure-node budget".into());
        }
        if let MouthTermination::UniformRigidDuct {
            max_transverse_dofs,
        } = r.study.mouth_termination
        {
            let basis = r
                .metadata
                .get("duct_modes")
                .ok_or("Uniform duct result is missing its retained transverse basis")?;
            let ids = basis["node_indices"]
                .as_array()
                .ok_or("Missing transverse node indices")?;
            let count = ids.len();
            if count < 2
                || count > max_transverse_dofs
                || ids.iter().any(|v| v.as_u64().is_none_or(|i| i >= n as u64))
            {
                return Err("Invalid retained transverse basis dimensions".into());
            }
            for key in ["pressure_shapes", "mass_weighted_shapes"] {
                let rows = basis[key]
                    .as_array()
                    .ok_or("Missing transverse mode vectors")?;
                if rows.len() != count
                    || rows.iter().any(|row| {
                        row.as_array().is_none_or(|r| {
                            r.len() != count
                                || r.iter().any(|v| v.as_f64().is_none_or(|x| !x.is_finite()))
                        })
                    })
                {
                    return Err("Invalid retained transverse mode vectors".into());
                }
            }
            for key in [
                "maximum_eigenpair_residual",
                "maximum_mass_orthogonality_defect",
            ] {
                if basis[key]
                    .as_f64()
                    .is_none_or(|v| !v.is_finite() || !(0.0..=1e-9).contains(&v))
                {
                    return Err("Failed retained transverse algebraic gate".into());
                }
            }
            let values = basis["transverse_wavenumber_squared_per_m2"]
                .as_array()
                .ok_or("Missing transverse spectrum")?;
            if values.len() != count
                || values
                    .iter()
                    .any(|v| v.as_f64().is_none_or(|x| !x.is_finite() || x < 0.))
            {
                return Err("Invalid retained transverse spectrum".into());
            }
        }
        crate::guide_field::validate_mesh(&r.mesh, r.study.pressure_degree)?;
        for (p, &f) in r.points.iter().zip(&r.study.frequencies_hz) {
            if p.frequency_hz != f
                || p.pressure_rms_pa.len() != n
                || p.pressure_rms_pa
                    .iter()
                    .flatten()
                    .chain(p.input_impedance_pa_s_per_m3.iter())
                    .chain(p.mouth_pressure_per_source_velocity_pa_s_per_m.iter())
                    .any(|v| !v.is_finite())
                || [
                    p.source_power_w,
                    p.mouth_power_w,
                    p.wall_power_w,
                    p.relative_power_closure,
                    p.relative_residual,
                ]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
                || p.source_power_w <= 0.
                || p.relative_power_closure > 1e-8
                || p.relative_residual > 1e-8
            {
                return Err("Invalid guide field/grid or retained algebraic gate".into());
            }
            let closure = (p.source_power_w - p.mouth_power_w - p.wall_power_w).abs()
                / p.source_power_w.max(p.mouth_power_w + p.wall_power_w);
            if !closure.is_finite() || closure > 1e-8 {
                return Err("Retained guide RMS powers do not close".into());
            }
            match (&r.study.mouth_termination, &p.baffled_radiation) {
                (MouthTermination::InfiniteRigidBaffle { quadrature }, Some(data)) => {
                    radiation::validate_point(data, quadrature, &r.mesh, p)?;
                }
                (MouthTermination::InfiniteRigidBaffle { .. }, None) => {
                    return Err(
                        "Infinite-baffle result is missing its retained radiation data".into(),
                    );
                }
                (_, Some(_)) => {
                    return Err("Radiation data does not match the declared mouth model".into());
                }
                (_, None) => {}
            }
        }
        Ok(())
    }
}
