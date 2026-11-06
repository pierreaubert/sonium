//! Typed finite-cabinet radiation results and physical source identities.

// Rust guideline compliant 2026-02-21

use crate::passive_result::PassiveSystemSweep;
use serde::{Deserialize, Serialize};

/// Angularly aggregated response curves, independent of preference scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpinoramaCurves {
    /// On-axis SPL in dB re 20 micropascals.
    pub on_axis_db: Vec<f64>,
    /// Listening-window SPL in dB.
    pub listening_window_db: Vec<f64>,
    /// Early-reflection SPL in dB.
    pub early_reflections_db: Vec<f64>,
    /// Sound-power response in dB.
    pub sound_power_db: Vec<f64>,
    /// Estimated in-room response in dB, not a particular room simulation.
    pub estimated_in_room_db: Vec<f64>,
    /// Listening window minus sound power, in dB.
    pub sound_power_di_db: Vec<f64>,
    /// Listening window minus early reflections, in dB.
    pub early_reflections_di_db: Vec<f64>,
}

/// Physical source mapped to its actual BEM aperture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiationSource {
    /// Driver or port identity from the canonical product.
    pub source_id: String,
    /// `driver` or `port`; port sources are not electromechanical drivers.
    pub source_kind: String,
    /// Stable exterior mesh source index.
    pub mesh_source_index: usize,
    /// Physical effective radiating area in square meters.
    pub nominal_area_m2: f64,
    /// Actual polygonal BEM aperture area in square meters.
    pub mesh_area_m2: f64,
}

/// Exact exterior geometry used by the radiation solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiationGeometry {
    /// Coordinates in the simulator-centered frame, in meters.
    pub nodes_m: Vec<[f64; 3]>,
    /// Triangle connectivity.
    pub triangles: Vec<[usize; 3]>,
    /// Physical source index per triangle, or None for cabinet surfaces.
    pub source_index: Vec<Option<usize>>,
}

/// A one-way network-to-exterior radiation solve with explicit observation geometry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveRadiationResult {
    /// SHA-256 of the canonical serialized scientific document, not raw file bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_document_sha256: Option<String>,
    /// Optional bounded catalogue campaign, with independent finalist evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossover_campaign: Option<crate::crossover_campaign::CrossoverCampaignResult>,
    /// Optional all-state response using the same immutable exterior operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_sweep: Option<crate::switch_result::PassiveSwitchSweep>,
    /// Result schema version.
    pub schema_version: u32,
    /// Actual coupling/fidelity used.
    pub model: String,
    /// The loaded network that prescribed every aperture's motion or flow.
    pub network: PassiveSystemSweep,
    /// Physical receiver radius in meters.
    pub observation_distance_m: f64,
    /// Radius used for reported distance correction, in meters.
    pub reported_distance_m: f64,
    /// Acoustic-axis height above the cabinet bottom, in meters.
    pub axis_height_m: f64,
    /// Frequency axis in hertz.
    pub frequencies_hz: Vec<f64>,
    /// Frequency controlling wavelength-based meshing, independent of the solved grid.
    pub mesh_frequency_hz: f64,
    /// Uniform planar subdivisions applied to the same base polygon geometry.
    #[serde(default)]
    pub mesh_subdivision_levels: u8,
    /// Signed positive-angle ordering: H 0..350, then V 0..350, step 10 degrees.
    pub angle_step_degrees: u16,
    /// Total complex RMS pressure, exp(+i omega t), after reporting correction.
    /// Dimensions are frequency by receiver by [real, imaginary].
    pub pressure_rms_pa: Vec<Vec<[f64; 2]>>,
    /// Optional source by frequency by receiver complex RMS contributions.
    pub source_pressure_rms_pa: Option<Vec<Vec<Vec<[f64; 2]>>>>,
    /// On-axis phase/group-delay estimates, absent in older result files.
    #[serde(default)]
    pub on_axis_phase: Option<crate::phase_result::PhaseAnalysis>,
    /// Optional finite-band receiver impulse/cumulative-tail processing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_axis_decay: Option<crate::decay_result::DecayAnalysis>,
    /// Angular aggregate curves at the declared reporting distance.
    pub spinorama: SpinoramaCurves,
    /// Score only when supported by the grid; the band remains explicit.
    pub preference_score: Option<f64>,
    /// Reason preference scoring could not be evaluated on this grid.
    pub preference_unavailable_reason: Option<String>,
    /// Full-width main-lobe -6 dB crossing estimate on the 10-degree grid.
    pub horizontal_beamwidth_degrees: Vec<Option<f64>>,
    /// Actual physical source-to-mesh mapping.
    pub sources: Vec<RadiationSource>,
    /// Exact exterior geometry, independent of display approximations.
    pub geometry: RadiationGeometry,
    /// Maximum reconstructed source-flow relative error.
    pub maximum_volume_flow_relative_error: f64,
    /// Maximum relative pressure superposition error, when contributions ran.
    pub maximum_superposition_relative_error: Option<f64>,
    /// Exact backend/precision/residual provenance emitted by the BEM solver.
    pub solver_provenance: serde_json::Value,
    /// Number of independently evaluated uncompressed H-matrix residual checks.
    #[serde(default)]
    pub exact_residual_evaluations: usize,
    /// Omissions and limits that prevent overclaiming a physical-speaker result.
    pub assumptions: Vec<String>,
}
