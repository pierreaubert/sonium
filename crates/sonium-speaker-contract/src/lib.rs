//! Portable speaker contracts shared by native, browser, and worker clients.
//!
//! This crate owns serialized study identities and fidelity labels without
//! linking a renderer or solver. The `legacy` module preserves the existing
//! version-one job payload during canonical product-document migration.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

pub mod angular_response;
pub mod chamber_geometry;
pub mod circuit;
pub mod coherent_pressure;
pub mod compression_result;
pub mod crossover_campaign;
pub mod decay_result;
pub mod distortion_result;
pub mod diy_campaigns;
pub mod document;
pub mod driver_lab;
pub mod driver_lab_archive;
mod dual_coil_lab;
pub mod evidence;
pub mod execution_evidence;
pub mod field_peak;
pub mod field_peak_archive;
pub mod frequency_grid;
pub mod geometry_preview;
pub mod guide;
pub mod guide_angular_refinement;
pub mod guide_campaign;
pub mod guide_design;
pub mod guide_design_archive;
pub mod guide_design_frequency;
pub mod guide_design_tolerance;
pub mod guide_directivity;
pub mod guide_driver;
pub mod guide_field;
pub mod guide_field_refinement;
pub mod guide_frequency;
pub mod guide_quadrature;
pub mod guide_quadrature_archive;
pub mod guide_report;
pub mod guide_voltage;
pub mod interior_result;
pub mod job;
pub mod lab;
pub mod legacy;
pub mod measurement;
pub mod motor_archive;
pub mod motor_campaign;
pub mod motor_cohort;
pub mod motor_cohort_archive;
/// Product-owned static magnetic motor definitions and study settings.
pub mod motor_field;
pub mod motor_field_artifact;
pub mod motor_field_view;
pub mod motor_package;
pub mod passive_result;
pub mod phase_result;
pub mod project_assets;
pub mod radiation_result;
pub mod refinement_campaign;
pub mod report_bundle;
pub mod resolved_convergence;
pub mod resolved_refinement_archive;
pub mod sensitivity;
pub mod sensitivity_campaign;
pub mod speaker_lab;
pub mod speaker_lab_result;
pub mod studio_bem;
pub mod studio_config;
pub mod studio_field;
pub mod studio_partial;
pub mod studio_spatial;
pub mod studio_whole;
pub mod switch_result;
pub mod templates;

/// Current Workbench project schema version.
pub const WORKBENCH_SCHEMA_VERSION: u32 = 1;

/// Study kinds in the unified model tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkbenchStudyKind {
    /// Resolved axisymmetric guide/phase-plug component.
    ResolvedGuide,
    /// Cold driver feedback on a frozen resolved-guide source and qualification cohort.
    GuideDriver,
    /// Stationary magnetic bias plus motor extraction.
    Motor,
    /// Coupled small-signal frequency sweep.
    DriverLinear,
    /// Original lumped steady-state Driver Lab thermal compression.
    DriverThermal,
    /// Eigenfrequency and breakup check.
    Breakup,
    /// Lumped or resolved enclosure system study.
    EnclosureSystem,
    /// BEM radiation and CEA-2034 product study.
    ProductRadiation,
    /// Large-signal lumped or resolved-port study.
    LargeSignal,
    /// Port campaign, sweep, and optimisation study.
    PortOptimisation,
    /// Parametric sweep or optimiser study.
    Optimise,
}

/// Fidelity label carried by every study and result.
///
/// The label is part of provenance: a result never hides which tier
/// produced it, and lower tiers are never promoted silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FidelityLabel {
    /// Lumped-parameter model.
    Lumped,
    /// Reduced-order or DtN-coupled model.
    Reduced,
    /// Distributed FEM/BEM model.
    Distributed,
    /// Monolithic coupled model.
    Monolithic,
}

/// One study in the Workbench model tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkbenchStudy {
    /// Stable study identifier within the project.
    pub id: String,
    /// Study kind.
    pub kind: WorkbenchStudyKind,
    /// Declared fidelity tier for this study.
    pub fidelity: FidelityLabel,
    /// Whether the study is enabled in the tree.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_enabled() -> bool {
    true
}

impl WorkbenchStudyKind {
    /// Short display label for the model tree.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ResolvedGuide => "Resolved Guide",
            Self::GuideDriver => "Driver-loaded Guide",
            Self::Motor => "Motor",
            Self::DriverLinear => "Driver Linear",
            Self::DriverThermal => "Driver Thermal",
            Self::Breakup => "Breakup",
            Self::EnclosureSystem => "Enclosure System",
            Self::ProductRadiation => "Product Radiation",
            Self::LargeSignal => "Large Signal",
            Self::PortOptimisation => "Port Optimisation",
            Self::Optimise => "Optimise",
        }
    }
}

impl FidelityLabel {
    /// Short display label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Lumped => "lumped",
            Self::Reduced => "reduced",
            Self::Distributed => "distributed",
            Self::Monolithic => "monolithic",
        }
    }
}

/// Explicit whole-speaker spatial reference companion observations.
pub mod spatial_reference;
pub mod spatial_source;

/// Controlled native whole-speaker frequency studies and original-result comparisons.
pub mod whole_frequency;
pub mod whole_frequency_mesh;

pub mod whole_joint_mesh;
/// Original spatial fluid-mesh refinement campaigns.
pub mod whole_mesh;

/// Original spatial worst-bracket frequency follow-ups.
pub mod whole_frequency_local;

/// Physical resolved-enclosure inputs for the whole-speaker template.
pub mod whole_geometry;

/// Guarded whole-speaker physical design trials and sampled objectives.
pub mod whole_design;

/// Original scalar-interface work decomposition.
pub mod interface_projection;

/// Original spatial operating quantities.
pub mod spatial_operating;

/// Spatial whole-speaker design scores and limits.
pub mod whole_spatial;

/// Full spatial operating and complex-frequency comparisons.
pub mod whole_spatial_frequency;
