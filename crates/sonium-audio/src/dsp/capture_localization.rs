//! Near-field source multilateration from microphone ranges.
//!
//! Spherical-wave solver: complements the far-field plane-wave direction
//! finding in [`crate::dsp::capture_array`]. Given surveyed microphone positions and
//! per-microphone ranges (distance plus sigma, e.g. from chirp arrival times),
//! [`solve_position`] estimates the 3D source position with per-axis
//! uncertainty, residual diagnostics, and dilution of precision.
//!
//! Deterministic: fixed iteration order, no randomness, `f64` throughout.
//! Total: every input maps to `Some` estimate or `None` (refusal); no panics.
//!
//! Three microphones admit a mirror pair across the microphone plane; neither
//! solution is published ([`solve_position`] returns `None`) and the caller is
//! expected to flag the case via [`geometry_rank`]. Four or more coplanar
//! microphones keep the mirror ambiguity but a position IS published with
//! [`PositionEstimate::mirror_ambiguous`] set; the published mirror is
//! deterministic for a given build yet carries no physical preference.

mod cells;
mod consts;
mod joint;
mod misc;
mod model;
mod solve;
#[cfg(test)]
mod tests;
mod types;

pub use consts::*;
pub use joint::*;
pub use solve::*;
pub use types::*;
