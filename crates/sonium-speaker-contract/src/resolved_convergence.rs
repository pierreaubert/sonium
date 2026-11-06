//! Source-bound refinement assessment for resolved speaker radiation.
//!
//! Agreement across refinements is an empirical criterion, not an error bound.
//! Numerical residuals, signed powers, outgoing work and observable changes are
//! checked separately. This assessor does not establish producer authenticity.

// Rust guideline compliant 2026-10-09

use crate::studio_whole::RadiationDiagnostic;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Coordinate spacing inside each fixed physical geometry interval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalMeshSpacing {
    /// Historical equal-width cells; PML normal cells remain uniform too.
    #[default]
    Uniform,
    /// Cosine coordinates concentrate cells at both physical interval endpoints.
    Cosine,
    /// Grade long homogeneous exterior intervals while keeping short intervals uniform.
    CosineExterior,
}

impl PhysicalMeshSpacing {
    /// Describe the physical spacing without claiming mesh accuracy.
    pub fn label(self) -> &'static str {
        match self {
            Self::Uniform => "uniform physical intervals",
            Self::Cosine => "cosine physical intervals; uniform normal PML layers",
            Self::CosineExterior => "cosine exterior intervals; uniform geometry/PML intervals",
        }
    }

    fn is_uniform(&self) -> bool {
        *self == Self::Uniform
    }
}

/// Explicit initializer for the unchanged native residual-gated solve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveInitialization {
    /// Ordinary native initial-guess policy.
    #[default]
    Native,
    /// Seed with existing sparse LU on the exact assembled system.
    SparseLu,
    /// Use existing row/column equilibration with strict partial pivoting.
    SparseLuEquilibrated,
    /// Positive diagonal congruence before existing strict native sparse LU.
    SparseLuJacobi,
}

impl SolveInitialization {
    /// Describe the initializer without promising solver convergence.
    pub fn label(self) -> &'static str {
        match self {
            Self::Native => "native initialization",
            Self::SparseLu => "sparse LU seed; native residual gate",
            Self::SparseLuEquilibrated => "equilibrated sparse LU seed; native residual gate",
            Self::SparseLuJacobi => "Jacobi-scaled sparse LU seed; original native residual gate",
        }
    }

    fn is_native(&self) -> bool {
        *self == Self::Native
    }
}

/// Controlled refinement family; unlisted combinations are rejected.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    /// Physical interval refinement; normal PML layer count remains fixed.
    PhysicalIntervals,
    /// Normal PML layer refinement at fixed physical interval count and extent.
    PmlLayers,
    /// Stronger target attenuation at a fixed mesh and PML extent.
    AttenuationTarget,
    /// PML thickness at fixed normal cell width and target attenuation.
    PmlThicknessAtFixedCellWidth,
}

/// Exact varied controls; other source configuration is bound by SHA-256.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    pub id: String,
    pub physical_cells_per_interval: usize,
    pub pml_cells: usize,
    pub pml_start_m: f64,
    pub pml_thickness_m: f64,
    pub target_reflection: f64,
}

/// One native frequency observation, retaining complex phase and signed work.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub frequency_hz: f64,
    pub load_n_s_per_m: [f64; 2],
    pub far_field_pressure_rms_pa: [f64; 2],
    pub input_power_w: f64,
    pub port_loss_w: f64,
    pub cavity_loss_w: f64,
    pub linear_relative_residual: f64,
    pub resolved_power_residual_w: f64,
    pub radiation: RadiationDiagnostic,
}

/// Completed case evidence from one common physical source and receiver setup.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub controls: Controls,
    pub source_sha256: String,
    pub producer_sha256: String,
    pub mesh_sha256: String,
    pub nodes: usize,
    pub drive_velocity_rms_m_per_s: [f64; 2],
    pub points: Vec<Point>,
}

/// Predeclared observable-change and native residual criteria.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Criteria {
    pub relative_complex_pressure: f64,
    pub absolute_pressure_pa: f64,
    pub relative_load: f64,
    pub absolute_load_n_s_per_m: f64,
    pub relative_power: f64,
    pub absolute_power_w: f64,
    pub maximum_linear_residual: f64,
    pub maximum_relative_power_residual: f64,
}

/// Named controlled ladder over original case identities.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ladder {
    pub id: String,
    pub axis: Axis,
    pub case_ids: Vec<String>,
}

/// Bounded synthetic-template experiment intent, shared by runner and reader.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Specification {
    pub schema_version: u32,
    /// Explicit source-bound spacing; omitted historical specifications are uniform.
    #[serde(default, skip_serializing_if = "PhysicalMeshSpacing::is_uniform")]
    pub physical_mesh_spacing: PhysicalMeshSpacing,
    /// Optional native sparse reference seed; historical runs use native initialization.
    #[serde(default, skip_serializing_if = "SolveInitialization::is_native")]
    pub solve_initialization: SolveInitialization,
    pub frequencies_hz: Vec<f64>,
    pub drive_velocity_rms_m_per_s: [f64; 2],
    pub cases: Vec<Controls>,
    pub criteria: Criteria,
    pub ladders: Vec<Ladder>,
}

impl Specification {
    /// Validate bounded controls and exact ladder membership before execution.
    ///
    /// # Errors
    /// Rejects unsupported versions, invalid grids/drives/controls/criteria,
    /// duplicate identities and missing, repeated or undersized ladder members.
    pub fn validate(&self) -> Result<(), String> {
        let criteria = &self.criteria;
        let limits = [
            criteria.relative_complex_pressure,
            criteria.absolute_pressure_pa,
            criteria.relative_load,
            criteria.absolute_load_n_s_per_m,
            criteria.relative_power,
            criteria.absolute_power_w,
            criteria.maximum_linear_residual,
            criteria.maximum_relative_power_residual,
        ];
        if self.schema_version != 1
            || self.cases.is_empty()
            || self.cases.len() > 64
            || self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() > 256
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || self.frequencies_hz.windows(2).any(|f| f[0] >= f[1])
            || !norm(self.drive_velocity_rms_m_per_s).is_finite()
            || norm(self.drive_velocity_rms_m_per_s) == 0.
            || limits.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self.ladders.len() > 64
        {
            return Err("Invalid bounded resolved refinement specification".into());
        }
        let mut ids = BTreeSet::new();
        for c in &self.cases {
            if c.id.trim().is_empty()
                || !ids.insert(c.id.as_str())
                || c.physical_cells_per_interval == 0
                || c.pml_cells == 0
                || [c.pml_start_m, c.pml_thickness_m, c.target_reflection]
                    .iter()
                    .any(|v| !v.is_finite() || *v <= 0.)
                || c.target_reflection >= 1.
            {
                return Err("Invalid or duplicate refinement control identity".into());
            }
        }
        let mut ladders = BTreeSet::new();
        for ladder in &self.ladders {
            let members = ladder
                .case_ids
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            if ladder.id.trim().is_empty()
                || !ladders.insert(ladder.id.as_str())
                || members.len() != ladder.case_ids.len()
                || members.len() < 3
                || !members.is_subset(&ids)
            {
                return Err("Invalid or incomplete refinement ladder membership".into());
            }
        }
        Ok(())
    }
}

/// One adjacent-case comparison at one frequency.
#[derive(Debug, Serialize)]
pub struct Change {
    pub coarse_id: String,
    pub fine_id: String,
    pub frequency_hz: f64,
    pub complex_pressure_difference_pa: f64,
    pub complex_pressure_tolerance_pa: f64,
    pub load_difference_n_s_per_m: f64,
    pub load_tolerance_n_s_per_m: f64,
    pub outgoing_power_difference_w: f64,
    pub outgoing_power_tolerance_w: f64,
    pub reaction_power_difference_w: f64,
    pub reaction_power_tolerance_w: f64,
    pub within_criteria: bool,
}

/// Refinement result; all original levels and failed checks remain explicit.
#[derive(Debug, Serialize)]
pub struct Assessment {
    pub schema_version: u32,
    pub axis: Axis,
    pub criteria: Criteria,
    pub changes: Vec<Change>,
    pub failed_native_cases: Vec<String>,
    pub within_requested_criteria: bool,
    pub scope: &'static str,
}

fn hash_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn norm(value: [f64; 2]) -> f64 {
    value[0].hypot(value[1])
}
fn difference(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

impl Case {
    /// Validate finite native evidence without interpreting it as qualification.
    ///
    /// # Errors
    /// Rejects invalid hashes/controls, zero drive, missing/reordered points,
    /// nonfinite values and diagnostics inconsistent with signed observables.
    pub fn validate(&self) -> Result<(), String> {
        let c = &self.controls;
        if c.id.trim().is_empty()
            || c.physical_cells_per_interval == 0
            || c.pml_cells == 0
            || !hash_valid(&self.source_sha256)
            || !hash_valid(&self.producer_sha256)
            || !hash_valid(&self.mesh_sha256)
            || self.nodes == 0
            || self.points.is_empty()
            || !norm(self.drive_velocity_rms_m_per_s).is_finite()
            || norm(self.drive_velocity_rms_m_per_s) == 0.
            || self
                .drive_velocity_rms_m_per_s
                .iter()
                .any(|v| !v.is_finite())
            || [c.pml_start_m, c.pml_thickness_m, c.target_reflection]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || c.target_reflection >= 1.
        {
            return Err("Invalid resolved refinement case identity/controls".into());
        }
        let mut previous = 0.;
        for p in &self.points {
            if !p.frequency_hz.is_finite()
                || p.frequency_hz <= previous
                || [p.load_n_s_per_m, p.far_field_pressure_rms_pa]
                    .iter()
                    .flatten()
                    .any(|v| !v.is_finite())
                || [
                    p.input_power_w,
                    p.port_loss_w,
                    p.cavity_loss_w,
                    p.linear_relative_residual,
                    p.resolved_power_residual_w,
                ]
                .iter()
                .any(|v| !v.is_finite())
                || p.linear_relative_residual < 0.
            {
                return Err("Invalid resolved refinement frequency observations".into());
            }
            p.radiation.validate([
                p.input_power_w,
                p.port_loss_w,
                p.cavity_loss_w,
                p.radiation.reaction_power_w,
            ])?;
            let residual =
                p.input_power_w - p.port_loss_w - p.cavity_loss_w - p.radiation.reaction_power_w;
            if !residual.is_finite()
                || (residual - p.resolved_power_residual_w).abs()
                    > 1e-12 * residual.abs().max(p.input_power_w.abs()).max(1e-12)
            {
                return Err(
                    "Resolved refinement power ledger differs from signed observables".into(),
                );
            }
            previous = p.frequency_hz;
        }
        Ok(())
    }
}

/// Assess a controlled ladder, requiring all adjacent comparisons to pass.
///
/// At least three levels are required. Source, drive, receiver/frequency intent
/// and all controls outside the selected family must remain identical. Physical
/// refinement also changes conforming tangential PML resolution; it is not an
/// independently fixed full PML mesh. No physical case is silently discarded.
///
/// # Errors
/// Rejects invalid evidence/criteria, mixed sources, duplicate case identities,
/// unmatched grids, uncontrolled changes, reversed refinement and overflow.
pub fn assess(axis: Axis, cases: &[Case], criteria: Criteria) -> Result<Assessment, String> {
    let bounds = [
        criteria.relative_complex_pressure,
        criteria.absolute_pressure_pa,
        criteria.relative_load,
        criteria.absolute_load_n_s_per_m,
        criteria.relative_power,
        criteria.absolute_power_w,
        criteria.maximum_linear_residual,
        criteria.maximum_relative_power_residual,
    ];
    if cases.len() < 3 || cases.len() > 64 || bounds.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("Refinement needs 3..64 levels and finite positive criteria".into());
    }
    let mut ids = BTreeSet::new();
    let mut failed_native_cases = Vec::new();
    for case in cases {
        case.validate()?;
        if !ids.insert(&case.controls.id)
            || case.source_sha256 != cases[0].source_sha256
            || case.producer_sha256 != cases[0].producer_sha256
            || case.drive_velocity_rms_m_per_s != cases[0].drive_velocity_rms_m_per_s
        {
            return Err("Refinement case identity/source/drive differs".into());
        }
        if case.points.iter().any(|p| {
            let scale = p
                .input_power_w
                .abs()
                .max(p.port_loss_w.abs())
                .max(p.cavity_loss_w.abs())
                .max(p.radiation.reaction_power_w.abs());
            p.linear_relative_residual > criteria.maximum_linear_residual
                || p.resolved_power_residual_w.abs()
                    > criteria.absolute_power_w + criteria.maximum_relative_power_residual * scale
                || !p.radiation.signed_powers_nonnegative
                || !p.radiation.within_tolerance
                || !p.radiation.angular_quadrature_within_tolerance
        }) {
            failed_native_cases.push(case.controls.id.clone());
        }
    }
    let mut changes = Vec::new();
    for pair in cases.windows(2) {
        let (a, b) = (&pair[0].controls, &pair[1].controls);
        let fixed_extent = a.pml_start_m == b.pml_start_m && a.pml_thickness_m == b.pml_thickness_m;
        let allowed = match axis {
            Axis::PhysicalIntervals => {
                fixed_extent
                    && a.pml_cells == b.pml_cells
                    && a.target_reflection == b.target_reflection
                    && a.physical_cells_per_interval < b.physical_cells_per_interval
            }
            Axis::PmlLayers => {
                fixed_extent
                    && a.physical_cells_per_interval == b.physical_cells_per_interval
                    && a.target_reflection == b.target_reflection
                    && a.pml_cells < b.pml_cells
            }
            Axis::AttenuationTarget => {
                fixed_extent
                    && a.physical_cells_per_interval == b.physical_cells_per_interval
                    && a.pml_cells == b.pml_cells
                    && a.target_reflection > b.target_reflection
                    && pair[0].mesh_sha256 == pair[1].mesh_sha256
                    && pair[0].nodes == pair[1].nodes
            }
            Axis::PmlThicknessAtFixedCellWidth => {
                a.pml_start_m == b.pml_start_m
                    && a.physical_cells_per_interval == b.physical_cells_per_interval
                    && a.target_reflection == b.target_reflection
                    && a.pml_thickness_m < b.pml_thickness_m
                    && ((a.pml_thickness_m / a.pml_cells as f64)
                        - (b.pml_thickness_m / b.pml_cells as f64))
                        .abs()
                        < 1e-12 * (a.pml_thickness_m / a.pml_cells as f64)
            }
        };
        let mesh_refined = matches!(axis, Axis::AttenuationTarget)
            || (pair[1].nodes > pair[0].nodes && pair[0].mesh_sha256 != pair[1].mesh_sha256);
        if !allowed || !mesh_refined || pair[0].points.len() != pair[1].points.len() {
            return Err("Uncontrolled, reversed or mismatched refinement ladder".into());
        }
        for (coarse, fine) in pair[0].points.iter().zip(&pair[1].points) {
            if coarse.frequency_hz != fine.frequency_hz {
                return Err("Refinement frequency grids differ".into());
            }
            let pressure_difference = difference(
                coarse.far_field_pressure_rms_pa,
                fine.far_field_pressure_rms_pa,
            );
            let pressure_tolerance = criteria.absolute_pressure_pa
                + criteria.relative_complex_pressure
                    * norm(coarse.far_field_pressure_rms_pa)
                        .max(norm(fine.far_field_pressure_rms_pa));
            let load_difference = difference(coarse.load_n_s_per_m, fine.load_n_s_per_m);
            let load_tolerance = criteria.absolute_load_n_s_per_m
                + criteria.relative_load
                    * norm(coarse.load_n_s_per_m).max(norm(fine.load_n_s_per_m));
            let old_out = coarse.radiation.refined_sphere_power_w;
            let new_out = fine.radiation.refined_sphere_power_w;
            let outgoing_difference = (old_out - new_out).abs();
            let outgoing_tolerance =
                criteria.absolute_power_w + criteria.relative_power * old_out.max(new_out);
            let old_reaction = coarse.radiation.reaction_power_w;
            let new_reaction = fine.radiation.reaction_power_w;
            let reaction_difference = (old_reaction - new_reaction).abs();
            let reaction_tolerance = criteria.absolute_power_w
                + criteria.relative_power * old_reaction.abs().max(new_reaction.abs());
            if [
                pressure_difference,
                pressure_tolerance,
                load_difference,
                load_tolerance,
                outgoing_difference,
                outgoing_tolerance,
                reaction_difference,
                reaction_tolerance,
            ]
            .iter()
            .any(|v| !v.is_finite())
            {
                return Err("Nonfinite refinement comparison".into());
            }
            changes.push(Change {
                coarse_id: a.id.clone(),
                fine_id: b.id.clone(),
                frequency_hz: coarse.frequency_hz,
                complex_pressure_difference_pa: pressure_difference,
                complex_pressure_tolerance_pa: pressure_tolerance,
                load_difference_n_s_per_m: load_difference,
                load_tolerance_n_s_per_m: load_tolerance,
                outgoing_power_difference_w: outgoing_difference,
                outgoing_power_tolerance_w: outgoing_tolerance,
                reaction_power_difference_w: reaction_difference,
                reaction_power_tolerance_w: reaction_tolerance,
                within_criteria: pressure_difference <= pressure_tolerance
                    && load_difference <= load_tolerance
                    && outgoing_difference <= outgoing_tolerance
                    && reaction_difference <= reaction_tolerance,
            });
        }
    }
    let within_requested_criteria =
        failed_native_cases.is_empty() && changes.iter().all(|c| c.within_criteria);
    Ok(Assessment {
        schema_version: 1,
        axis,
        criteria,
        changes,
        failed_native_cases,
        within_requested_criteria,
        scope: "All supplied levels retained; empirical observable-change and signed-work criteria only. Not a rigorous error bound, full-band convergence, producer authenticity or hardware qualification.",
    })
}
