//! Portable phase and group-delay estimates with explicit sampling exclusions.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

/// Numerical sampling policy retained alongside every phase estimate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseSamplingPolicy {
    /// Largest allowed adjacent frequency spacing, in octaves.
    pub maximum_step_octaves: f64,
    /// Largest allowed wrapped residual-phase increment, in radians.
    pub maximum_phase_step_radians: f64,
    /// Magnitude cutoff relative to the largest magnitude in this trace.
    /// Must be strictly between zero and one.
    pub minimum_relative_magnitude: f64,
}

impl Default for PhaseSamplingPolicy {
    fn default() -> Self {
        Self {
            // A baseline numerical grid, not proof of resolving high-Q features.
            maximum_step_octaves: 1.0 / 24.0,
            maximum_phase_step_radians: std::f64::consts::FRAC_PI_2,
            minimum_relative_magnitude: 1e-6,
        }
    }
}

/// Reason a phase derivative could not be estimated at one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseExclusion {
    /// The complex response is zero or below the relative magnitude floor.
    LowMagnitude,
    /// Fewer than three connected samples pass the sampling policy.
    InsufficientConnectedSamples,
}

/// One connected frequency range with a meaningful local unwrapped phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseSegment {
    /// First included index in the parent frequency vector.
    pub start_index: usize,
    /// First excluded index; at least three samples are included.
    pub end_index: usize,
}

/// Estimated phase and group delay in the canonical exp(+i omega t) convention.
///
/// The parent result owns the frequency axis. Null entries are unavailable,
/// never fabricated zeros. Segments must be drawn separately: phase branches
/// on opposite sides of a null or a sampling gap are unrelated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseAnalysis {
    /// Analysis algorithm/schema version, independent of the solver schema.
    pub schema_version: u32,
    /// Exact derivative/unwrap method identifier.
    pub method: String,
    /// Sampling exclusions used; passing them does not prove grid convergence.
    pub sampling_policy: PhaseSamplingPolicy,
    /// Known nominal flight time removed before phase unwrapping, in seconds.
    pub reference_delay_s: f64,
    /// Geometric meaning of the nominal reference delay.
    pub reference_delay_definition: String,
    /// Local unwrapped phase with nominal propagation retained, in radians.
    pub phase_radians: Vec<Option<f64>>,
    /// Local unwrapped phase with nominal propagation removed, in radians.
    pub reference_removed_phase_radians: Vec<Option<f64>>,
    /// -d phase/d angular frequency with nominal propagation retained, in seconds.
    pub group_delay_s: Vec<Option<f64>>,
    /// Group delay minus the nominal reference delay, in seconds.
    pub reference_removed_group_delay_s: Vec<Option<f64>>,
    /// 1/f comparison in seconds; not an audibility criterion.
    pub one_over_frequency_s: Vec<f64>,
    /// Exclusion per parent sample, or None when an estimate is available.
    pub exclusions: Vec<Option<PhaseExclusion>>,
    /// Connected ranges that may be plotted without bridging unavailable data.
    pub segments: Vec<PhaseSegment>,
    /// Number of adjacent frequency gaps excluded by the sampling policy.
    pub excluded_frequency_edges: usize,
    /// Number of adjacent residual-phase steps excluded by the sampling policy.
    pub excluded_phase_edges: usize,
    /// Limits that prevent treating numerical estimates as physical qualification.
    pub assumptions: Vec<String>,
}
