//! All-state passive responses and their shared exterior unit-flow operator.

// Rust guideline compliant 2026-02-21

use crate::circuit::SwitchSetting;
use crate::passive_result::PassiveSystemSweep;
use crate::radiation_result::SpinoramaCurves;
use serde::{Deserialize, Serialize};

/// A complete setting, retaining either physical results or an explicit failure.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassiveSwitchState {
    /// Exactly one selected position for every control, in product order.
    pub settings: Vec<SwitchSetting>,
    /// Actual outcome; a failed solve never supplies fabricated curves.
    pub outcome: PassiveSwitchOutcome,
}

/// Completed fields or the reason a particular setting cannot be evaluated.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum PassiveSwitchOutcome {
    /// Loaded circuit, coherent field and angular metrics at the declared drive.
    Completed {
        /// Recomputed network, including component stresses and power gates.
        network: Box<PassiveSystemSweep>,
        /// Frequency by receiver complex RMS pressure, exp(+i omega t).
        pressure_rms_pa: Vec<Vec<[f64; 2]>>,
        /// Aggregates computed by the normal product result pipeline.
        spinorama: SpinoramaCurves,
        /// Full-width horizontal main-lobe estimate on the saved angular grid.
        horizontal_beamwidth_degrees: Vec<Option<f64>>,
    },
    /// A network or linear-envelope failure is retained, never ranked as success.
    Failed {
        /// Concrete solver/admission reason.
        reason: String,
    },
}

/// A shared exterior basis applied to every declared circuit setting.
///
/// This is one-way linear radiation. Unit-flow solves do not establish an
/// admissible physical operating level or exterior feedback into the network.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassiveSwitchSweep {
    /// Artifact schema, currently one.
    pub schema_version: u32,
    /// SHA-256 of exact mesh/model/medium/receiver/grid/solver basis inputs.
    pub operator_identity: String,
    /// Product source IDs in unit-operator order, all drivers then all ports.
    pub source_ids: Vec<String>,
    /// Source by frequency by receiver complex pressure per outward RMS m^3/s.
    /// Units are Pa s/m^3 after the parent's declared reporting correction.
    pub pressure_per_volume_flow_pa_s_per_m3: Vec<Vec<Vec<[f64; 2]>>>,
    /// Separate real solver provenance for each unit-flow field.
    pub source_solver_provenance: Vec<serde_json::Value>,
    /// Total unit-source frequency evaluations, excluding the independent total.
    pub basis_frequency_evaluations: usize,
    /// Uncompressed residual checks made during the unit-source solves.
    pub basis_exact_residual_evaluations: usize,
    /// Difference from an independent total-field solve for the selected setting.
    pub reference_superposition_relative_error: f64,
    /// Every Cartesian control setting, including unsuccessful evaluations.
    pub states: Vec<PassiveSwitchState>,
    /// Omitted physics and limits of using this operator for design search.
    pub assumptions: Vec<String>,
}

impl PassiveSwitchSweep {
    /// Checks saved axes, source identities, finite fields and unique settings.
    ///
    /// This validates artifact integrity, not physical or discretization accuracy.
    ///
    /// # Errors
    /// Rejects unsupported schemas, malformed shapes/identities, invalid diagnostics,
    /// mismatched network settings or incomplete/duplicate control combinations.
    pub fn validate(
        &self,
        parent: &crate::radiation_result::PassiveRadiationResult,
    ) -> Result<(), String> {
        let frequencies = parent.frequencies_hz.len();
        let receivers = 72;
        let count = parent.sources.len();
        if self.schema_version != 1
            || self.operator_identity.len() != 64
            || !self
                .operator_identity
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            || self.source_ids
                != parent
                    .sources
                    .iter()
                    .map(|s| s.source_id.clone())
                    .collect::<Vec<_>>()
            || count == 0
            || frequencies < 2
            || self.source_solver_provenance.len() != count
            || self.basis_frequency_evaluations != count * frequencies
            || !self.reference_superposition_relative_error.is_finite()
            || !(0.0..=1e-8).contains(&self.reference_superposition_relative_error)
            || self.states.is_empty()
            || self.states.len() > 256
            || self
                .states
                .len()
                .saturating_mul(frequencies)
                .saturating_mul(receivers)
                > 4_000_000
        {
            return Err("invalid switch sweep identity, dimensions or diagnostics".into());
        }
        let valid_field = |field: &[Vec<[f64; 2]>]| {
            field.len() == frequencies
                && field.iter().all(|row| {
                    row.len() == receivers && row.iter().flatten().all(|v| v.is_finite())
                })
        };
        if self.pressure_per_volume_flow_pa_s_per_m3.len() != count
            || self
                .pressure_per_volume_flow_pa_s_per_m3
                .iter()
                .any(|field| !valid_field(field))
        {
            return Err("invalid switch unit-flow field".into());
        }
        let mut unique = std::collections::BTreeSet::new();
        let mut axes =
            std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
        let controls: Vec<_> = self.states[0]
            .settings
            .iter()
            .map(|s| s.control_id.as_str())
            .collect();
        for state in &self.states {
            if state
                .settings
                .iter()
                .map(|s| s.control_id.as_str())
                .collect::<Vec<_>>()
                != controls
                || state
                    .settings
                    .iter()
                    .any(|s| s.control_id.is_empty() || s.position_id.is_empty())
            {
                return Err("inconsistent switch control identities/order".into());
            }
            let key: Vec<_> = state
                .settings
                .iter()
                .map(|s| (s.control_id.clone(), s.position_id.clone()))
                .collect();
            if !unique.insert(key) {
                return Err("duplicate switch setting".into());
            }
            for setting in &state.settings {
                axes.entry(setting.control_id.clone())
                    .or_default()
                    .insert(setting.position_id.clone());
            }
            match &state.outcome {
                PassiveSwitchOutcome::Failed { reason } if reason.trim().is_empty() => {
                    return Err("failed switch setting requires a reason".into());
                }
                PassiveSwitchOutcome::Failed { .. } => {}
                PassiveSwitchOutcome::Completed {
                    network,
                    pressure_rms_pa,
                    spinorama,
                    horizontal_beamwidth_degrees,
                } => {
                    if network.switch_states != state.settings
                        || network.points.len() != frequencies
                        || network
                            .points
                            .iter()
                            .zip(&parent.frequencies_hz)
                            .any(|(p, f)| p.frequency_hz != *f)
                        || !valid_field(pressure_rms_pa)
                        || horizontal_beamwidth_degrees.len() != frequencies
                        || horizontal_beamwidth_degrees
                            .iter()
                            .flatten()
                            .any(|v| !v.is_finite() || !(0.0..=360.0).contains(v))
                    {
                        return Err("invalid switch response axes, settings or fields".into());
                    }
                    for curve in [
                        &spinorama.on_axis_db,
                        &spinorama.listening_window_db,
                        &spinorama.early_reflections_db,
                        &spinorama.sound_power_db,
                        &spinorama.estimated_in_room_db,
                        &spinorama.sound_power_di_db,
                        &spinorama.early_reflections_di_db,
                    ] {
                        if curve.len() != frequencies || curve.iter().any(|v| !v.is_finite()) {
                            return Err("invalid switch aggregate curve".into());
                        }
                    }
                }
            }
        }
        if axes.len() != controls.len()
            || axes
                .values()
                .try_fold(1usize, |n, v| n.checked_mul(v.len()))
                != Some(self.states.len())
        {
            return Err("incomplete Cartesian switch combinations".into());
        }
        Ok(())
    }
}
