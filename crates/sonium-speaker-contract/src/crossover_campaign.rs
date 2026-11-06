//! Bounded passive-component catalogues, objectives and auditable candidate results.

// Rust guideline compliant 2026-02-21

use crate::circuit::{CircuitElement, ElementLaw, PassiveCircuit, SwitchSetting};
use crate::document::{ProjectDocument, StudyInputs};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Calibration observation conditions that cannot silently change during fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplicaObservation {
    /// RMS terminal-source voltage used by the calibration acquisition.
    pub voltage_vrms: f64,
    /// Physical receiver radius in meters before any reporting correction.
    pub observation_distance_m: f64,
    /// Radius in meters associated with the supplied target SPL values.
    pub reported_distance_m: f64,
    /// Acoustic-axis height in meters above the cabinet bottom.
    pub axis_height_m: f64,
}

/// Optimization purpose and separation of calibration from held-out validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CampaignPurpose {
    /// Improve an established assumed or measured baseline against declared targets.
    DesignImprovement,
    /// Fit only supplied calibration targets; held-out data is never an objective.
    ReplicaFit {
        /// Immutable identity of the supplied calibration dataset.
        calibration_dataset_id: String,
        /// Separate held-out dataset, reserved for later measurement validation.
        held_out_dataset_id: String,
        /// Fixed acquisition reference; loading different data is an explicit edit.
        observation: ReplicaObservation,
    },
}

/// SI component property selected by stable physical component identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentProperty {
    /// Resistance, including explicit inductor/capacitor parasitic resistance.
    ResistanceOhm,
    /// Inductance in henries.
    InductanceH,
    /// Capacitance in farads.
    CapacitanceF,
}

/// Discrete manufactured-value catalogue and independent bounded tolerance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentVariable {
    /// Identified always-connected or switched component.
    pub component_id: String,
    /// Property varied; component law and wiring stay unchanged.
    pub property: ComponentProperty,
    /// Strictly increasing positive actual values; no post-search snapping.
    pub values: Vec<f64>,
    /// Independent symmetric relative interval; every corner is evaluated.
    pub relative_tolerance: f64,
}

/// Absolute RMS electrical ratings for one physical component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentRating {
    /// Maximum RMS component voltage in volts.
    pub voltage_vrms: f64,
    /// Maximum RMS branch current in amperes.
    pub current_arms: f64,
    /// Maximum average dissipated power in watts.
    pub dissipation_w: f64,
}

/// Mandatory constraints evaluated at every state, frequency and tolerance corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossoverLimits {
    /// Minimum whole-system terminal impedance magnitude in ohms.
    pub minimum_impedance_ohm: f64,
    /// Maximum absolute terminal phase in degrees.
    pub maximum_impedance_phase_degrees: f64,
    /// Maximum RMS amplifier current in amperes.
    pub maximum_source_current_arms: f64,
    /// Maximum outlet-average peak Mach, bounded by the linear tier's 0.05.
    pub maximum_port_peak_mach: f64,
    /// Positive peak excursion limit in meters for every physical driver.
    pub driver_peak_excursion_m: BTreeMap<String, f64>,
    /// Explicit ratings for every component, including switched branches.
    pub component_ratings: BTreeMap<String, ComponentRating>,
}

/// State-specific absolute acoustic targets on the actual acquired grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchTarget {
    /// Exact complete control selection in declared product order.
    pub settings: Vec<SwitchSetting>,
    /// On-axis target SPL at the study reporting radius, dB re 20 micropascals.
    pub on_axis_db: Vec<f64>,
    /// Estimated in-room target SPL at the same declared voltage/radius.
    pub estimated_in_room_db: Vec<f64>,
}

/// Exhaustive bounded catalogue search with worst-corner acoustic error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossoverCampaignPlan {
    /// Must be one.
    pub schema_version: u32,
    /// Design improvement or declared calibration-only replica fitting.
    pub purpose: CampaignPurpose,
    /// Explicit target source, units, preprocessing and assumption description.
    pub target_provenance: String,
    /// Immutable target sample axis in hertz, matching the actual acquired grid.
    pub frequencies_hz: Vec<f64>,
    /// One to four independent component properties, at most 256 combinations.
    pub variables: Vec<ComponentVariable>,
    /// Exactly one target per declared switch combination.
    pub targets: Vec<SwitchTarget>,
    /// Nonnegative weights on the actual frequency grid; positive total.
    pub frequency_weights: Vec<f64>,
    /// Nonnegative on-axis error weight.
    pub on_axis_weight: f64,
    /// Nonnegative estimated-in-room error weight; combined weight is positive.
    pub estimated_in_room_weight: f64,
    /// Physical constraints, required before a candidate is rankable.
    pub limits: CrossoverLimits,
    /// Hard number of candidates including the original baseline, at most 257.
    pub maximum_candidates: usize,
    /// Hard network-frequency budget including independent finalist solves.
    pub maximum_network_frequency_evaluations: usize,
    /// Required improvement in worst-corner RMS dB error against a feasible baseline.
    pub minimum_improvement_db: f64,
}

/// Iterates all physical component definitions in canonical order.
pub fn components(circuit: &PassiveCircuit) -> impl Iterator<Item = &CircuitElement> {
    circuit.elements.iter().chain(
        circuit
            .controls
            .iter()
            .flat_map(|c| &c.positions)
            .flat_map(|p| &p.elements),
    )
}

/// Gets one compatible physical component value.
///
/// # Errors
/// Rejects missing components, wire values and incompatible property/law pairs.
pub fn component_value(
    circuit: &PassiveCircuit,
    variable: &ComponentVariable,
) -> Result<f64, String> {
    let element = components(circuit)
        .find(|c| c.id == variable.component_id)
        .ok_or("unknown component variable")?;
    match (&element.law, variable.property) {
        (ElementLaw::Resistor { resistance_ohm }, ComponentProperty::ResistanceOhm)
        | (ElementLaw::Inductor { resistance_ohm, .. }, ComponentProperty::ResistanceOhm)
        | (ElementLaw::Capacitor { resistance_ohm, .. }, ComponentProperty::ResistanceOhm) => {
            Ok(*resistance_ohm)
        }
        (ElementLaw::Inductor { inductance_h, .. }, ComponentProperty::InductanceH) => {
            Ok(*inductance_h)
        }
        (ElementLaw::Capacitor { capacitance_f, .. }, ComponentProperty::CapacitanceF) => {
            Ok(*capacitance_f)
        }
        _ => Err("component property is incompatible with its physical law".into()),
    }
}

/// Sets a positive finite value without changing component law or wiring.
///
/// # Errors
/// Rejects nonpositive/nonfinite values, unknown IDs or incompatible properties.
pub fn set_component_value(
    circuit: &mut PassiveCircuit,
    variable: &ComponentVariable,
    value: f64,
) -> Result<(), String> {
    if !value.is_finite() || value <= 0. {
        return Err("component candidate must be finite and positive".into());
    }
    let element = circuit
        .elements
        .iter_mut()
        .chain(
            circuit
                .controls
                .iter_mut()
                .flat_map(|c| &mut c.positions)
                .flat_map(|p| &mut p.elements),
        )
        .find(|c| c.id == variable.component_id)
        .ok_or("unknown component variable")?;
    let slot = match (&mut element.law, variable.property) {
        (ElementLaw::Resistor { resistance_ohm }, ComponentProperty::ResistanceOhm)
        | (ElementLaw::Inductor { resistance_ohm, .. }, ComponentProperty::ResistanceOhm)
        | (ElementLaw::Capacitor { resistance_ohm, .. }, ComponentProperty::ResistanceOhm) => {
            resistance_ohm
        }
        (ElementLaw::Inductor { inductance_h, .. }, ComponentProperty::InductanceH) => inductance_h,
        (ElementLaw::Capacitor { capacitance_f, .. }, ComponentProperty::CapacitanceF) => {
            capacitance_f
        }
        _ => return Err("component property is incompatible with its physical law".into()),
    };
    *slot = value;
    Ok(())
}

impl CrossoverCampaignPlan {
    /// Hashes the complete serialized plan, including its pinned target axis.
    ///
    /// Identity does not admit inputs; use `validate` before executing a plan.
    ///
    /// # Errors
    /// Returns a JSON serialization failure.
    pub fn identity(&self) -> Result<String, String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }

    /// Validates complete targets, physical rating coverage and bounded search work.
    ///
    /// # Errors
    /// Rejects malformed targets, variable/catalogue/rating coverage, dataset leakage,
    /// unsupported resource sizes or insufficient independent verification budget.
    pub fn validate(
        &self,
        document: &ProjectDocument,
        radiation_study_id: &str,
    ) -> Result<(), String> {
        let Some(StudyInputs::PassiveRadiation {
            system_study_id,
            all_switch_states,
            observation_distance_m,
            reported_distance_m,
            axis_height_m,
            ..
        }) = document
            .studies
            .iter()
            .find(|s| s.study.id == radiation_study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("campaign requires passive radiation".into());
        };
        if !all_switch_states {
            return Err("campaign requires all switch states".into());
        }
        let Some(StudyInputs::PassiveSystem {
            drive,
            frequency_spacing,
            ..
        }) = document
            .studies
            .iter()
            .find(|s| s.study.id == *system_study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("campaign requires loaded dependency".into());
        };
        let acquired = frequency_spacing.frequencies(drive)?;
        if self.frequencies_hz.len() != acquired.len()
            || self
                .frequencies_hz
                .iter()
                .zip(&acquired)
                .any(|(target, actual)| {
                    !target.is_finite()
                        || *target <= 0.
                        || (*target - *actual).abs() > 1e-12 * actual.abs()
                })
            || self.frequencies_hz.windows(2).any(|w| w[1] <= w[0])
        {
            return Err("target frequency axis must match the actual acquired grid; load or explicitly resample target data before changing acquisition".into());
        }
        let circuit = document
            .product
            .passive_circuit
            .as_ref()
            .ok_or("campaign requires passive circuit")?;
        let positive = |v: f64| v.is_finite() && v > 0.;
        if self.schema_version != 1
            || self.target_provenance.trim().is_empty()
            || !(1..=4).contains(&self.variables.len())
            || !(1..=257).contains(&self.maximum_candidates)
            || self.maximum_network_frequency_evaluations > 1_000_000
            || !self.minimum_improvement_db.is_finite()
            || self.minimum_improvement_db < 0.
            || self.frequency_weights.len() != drive.points
            || self
                .frequency_weights
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || !positive(self.frequency_weights.iter().sum())
            || [self.on_axis_weight, self.estimated_in_room_weight]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || !positive(self.on_axis_weight + self.estimated_in_room_weight)
        {
            return Err("invalid campaign schema, weights or budgets".into());
        }
        if let CampaignPurpose::ReplicaFit {
            calibration_dataset_id,
            held_out_dataset_id,
            observation,
        } = &self.purpose
        {
            if calibration_dataset_id.trim().is_empty()
                || held_out_dataset_id.trim().is_empty()
                || calibration_dataset_id == held_out_dataset_id
            {
                return Err(
                    "calibration and held-out dataset identities must be distinct and nonempty"
                        .into(),
                );
            }
            let references = [
                (observation.voltage_vrms, drive.voltage_vrms),
                (observation.observation_distance_m, *observation_distance_m),
                (observation.reported_distance_m, *reported_distance_m),
                (observation.axis_height_m, *axis_height_m),
            ];
            if references.iter().any(|(reference, actual)| {
                !reference.is_finite()
                    || !actual.is_finite()
                    || (*reference - *actual).abs() > 1e-12 * actual.abs().max(1.)
            }) || observation.voltage_vrms <= 0.
                || observation.observation_distance_m <= 0.
                || observation.reported_distance_m <= 0.
                || observation.axis_height_m < 0.
            {
                return Err("calibration observation must match the declared voltage, physical receiver, reporting radius and acoustic axis".into());
            }
        }
        let mut properties = BTreeSet::new();
        let mut count = 1usize;
        let mut corners = 1usize;
        for variable in &self.variables {
            let original = component_value(circuit, variable)?;
            if !(1..=16).contains(&variable.values.len())
                || variable.values.iter().any(|v| !positive(*v))
                || variable.values.windows(2).any(|w| w[1] <= w[0])
                || !positive(original)
                || !variable.relative_tolerance.is_finite()
                || !(0.0..1.0).contains(&variable.relative_tolerance)
                || !properties.insert((
                    variable.component_id.clone(),
                    format!("{:?}", variable.property),
                ))
            {
                return Err("invalid/duplicate component catalogue or tolerance".into());
            }
            count = count
                .checked_mul(variable.values.len())
                .filter(|n| *n <= 256)
                .ok_or("component catalogue exceeds 256 combinations")?;
            if variable.relative_tolerance > 0. {
                corners *= 2;
            }
        }
        let settings = circuit.switch_combinations().map_err(|e| e.to_string())?;
        if self.targets.len() != settings.len() {
            return Err("targets must cover every switch state".into());
        }
        for (target, settings) in self.targets.iter().zip(&settings) {
            if target.settings != *settings
                || target.on_axis_db.len() != drive.points
                || target.estimated_in_room_db.len() != drive.points
                || target
                    .on_axis_db
                    .iter()
                    .chain(&target.estimated_in_room_db)
                    .any(|v| !v.is_finite())
            {
                return Err(
                    "target settings/order/axes must exactly cover the acquired grid".into(),
                );
            }
        }
        let scenarios = if corners > 1 { corners + 1 } else { 1 };
        if self.maximum_network_frequency_evaluations
            < 3 * scenarios * settings.len() * drive.points + (settings.len() + 1) * drive.points
        {
            return Err("budget must cover baseline and an independent finalist across all tolerance corners".into());
        }
        let limits = &self.limits;
        if !positive(limits.minimum_impedance_ohm)
            || !positive(limits.maximum_impedance_phase_degrees)
            || limits.maximum_impedance_phase_degrees > 180.
            || !positive(limits.maximum_source_current_arms)
            || !positive(limits.maximum_port_peak_mach)
            || limits.maximum_port_peak_mach > 0.05
            || limits
                .driver_peak_excursion_m
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>()
                != document
                    .product
                    .drivers
                    .iter()
                    .map(|d| d.id.clone())
                    .collect()
            || limits
                .driver_peak_excursion_m
                .values()
                .any(|v| !positive(*v))
            || limits
                .component_ratings
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>()
                != components(circuit).map(|c| c.id.clone()).collect()
            || limits.component_ratings.values().any(|r| {
                ![r.voltage_vrms, r.current_arms, r.dissipation_w]
                    .iter()
                    .all(|v| positive(*v))
            })
        {
            return Err("physical limits require finite positive exact driver/component coverage and a linear port envelope".into());
        }
        Ok(())
    }
}

/// One scenario's separately reported curve errors and feasibility diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignScenario {
    /// Relative component multipliers in variable order; all ones is nominal.
    pub multipliers: Vec<f64>,
    /// Worst-corner ranking uses this combined weighted RMS dB loss when feasible.
    pub diagnostic_rms_db: Option<f64>,
    /// Per-state on-axis RMS dB errors, preserving the exact target order.
    pub on_axis_rms_db: Vec<f64>,
    /// Per-state estimated-in-room RMS dB errors.
    pub estimated_in_room_rms_db: Vec<f64>,
    /// Total hard-constraint/failed-state count, including omitted extra messages.
    pub violation_count: usize,
    /// First 64 named violations; missing metrics are failures.
    pub violations: Vec<String>,
}

/// One actual catalogue candidate, retained even when infeasible.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossoverCandidate {
    /// Original component values at index zero, then declared catalogue order.
    pub values: Vec<f64>,
    /// Present only when every state/frequency/tolerance scenario is feasible.
    pub objective_rms_db: Option<f64>,
    /// All nominal/corner diagnostics; invalid results never receive a score.
    pub scenarios: Vec<CampaignScenario>,
}

/// Bounded search and independent same-fidelity verification results.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossoverCampaignResult {
    /// Schema version, currently one.
    pub schema_version: u32,
    /// Declared optimization purpose and dataset partition identities.
    pub purpose: CampaignPurpose,
    /// Explicit source and assumptions of the fixed state-specific targets.
    pub target_provenance: String,
    /// Exact component/property definitions and actual manufactured-value catalogues.
    pub variables: Vec<ComponentVariable>,
    /// Exact plan identity; scientific input remains in the immutable job snapshot.
    pub plan_sha256: String,
    /// Exact immutable exterior operator used for search.
    pub operator_identity: String,
    /// Every actually evaluated candidate, including baseline and infeasible cases.
    pub history: Vec<CrossoverCandidate>,
    /// Index of the lowest feasible search loss, including baseline when tied.
    pub best_index: Option<usize>,
    /// Whether the entire catalogue was evaluated.
    pub exhausted_catalogue: bool,
    /// Charged worst-case network-frequency slots, including preparation/verification.
    pub charged_network_frequency_evaluations: usize,
    /// Additional independent BEM frequency solves for the finalist.
    pub finalist_bem_frequency_evaluations: usize,
    /// Worst complex-field difference across every finalist corner/state/frequency.
    pub finalist_maximum_complex_relative_error: Option<f64>,
    /// Independently recomputed finalist diagnostics, separate from search ranking.
    pub finalist_scenarios: Vec<CampaignScenario>,
    /// A reproducible improved project only after independent feasibility/parity passes.
    pub candidate_document: Option<Box<ProjectDocument>>,
    /// Concrete outcome and outstanding physical qualification requirements.
    pub notes: Vec<String>,
}

impl CrossoverCampaignResult {
    /// Validates ranking, feasibility, bounds and any saved candidate project.
    ///
    /// This checks artifact consistency; it does not qualify physics or measurements.
    ///
    /// # Errors
    /// Rejects malformed histories/diagnostics, invalid ranking, exceeded budgets,
    /// unmatched target/variable identity or unverified candidate publication.
    pub fn validate(
        &self,
        plan: &CrossoverCampaignPlan,
        document: &ProjectDocument,
        study_id: &str,
    ) -> Result<(), String> {
        self.validate_history(plan, document, study_id, false)
    }

    /// Validates an incomplete search prefix without accepting finalist evidence.
    ///
    /// # Errors
    /// Rejects malformed prefixes, budgets, identities or any finalist publication.
    pub fn validate_search_checkpoint(
        &self,
        plan: &CrossoverCampaignPlan,
        document: &ProjectDocument,
        study_id: &str,
    ) -> Result<(), String> {
        if self.candidate_document.is_some()
            || !self.finalist_scenarios.is_empty()
            || self.finalist_bem_frequency_evaluations != 0
            || self.finalist_maximum_complex_relative_error.is_some()
        {
            return Err("search checkpoint cannot supply finalist acceptance evidence".into());
        }
        self.validate_history(plan, document, study_id, true)
    }

    fn validate_history(
        &self,
        plan: &CrossoverCampaignPlan,
        document: &ProjectDocument,
        study_id: &str,
        allow_empty: bool,
    ) -> Result<(), String> {
        plan.validate(document, study_id)?;
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        if self.plan_sha256 != plan.identity()? {
            return Err(
                "saved campaign plan hash does not match its declared targets, axis or policy"
                    .into(),
            );
        }
        if self.schema_version != 1
            || !hex(&self.plan_sha256)
            || !hex(&self.operator_identity)
            || self.purpose != plan.purpose
            || self.target_provenance != plan.target_provenance
            || self.variables != plan.variables
            || (!allow_empty && self.history.is_empty())
            || self.history.len() > plan.maximum_candidates
            || self.charged_network_frequency_evaluations
                > plan.maximum_network_frequency_evaluations
        {
            return Err("invalid campaign identity, history or budget".into());
        }
        let mut multipliers = vec![Vec::new()];
        for variable in &plan.variables {
            let choices = if variable.relative_tolerance > 0. {
                vec![
                    1. - variable.relative_tolerance,
                    1. + variable.relative_tolerance,
                ]
            } else {
                vec![1.]
            };
            multipliers = multipliers
                .into_iter()
                .flat_map(|prefix| {
                    choices.iter().map(move |value| {
                        let mut p = prefix.clone();
                        p.push(*value);
                        p
                    })
                })
                .collect();
        }
        if multipliers.len() > 1 {
            multipliers.insert(0, vec![1.; plan.variables.len()]);
        }
        let original = plan
            .variables
            .iter()
            .map(|v| {
                component_value(
                    document
                        .product
                        .passive_circuit
                        .as_ref()
                        .ok_or("missing circuit")?,
                    v,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let valid_scenarios = |scenarios: &[CampaignScenario]| {
            scenarios.len() == multipliers.len()
                && scenarios.iter().zip(&multipliers).all(|(s, m)| {
                    s.multipliers == *m
                        && s.violations.len() == s.violation_count.min(64)
                        && s.violations.iter().all(|v| !v.trim().is_empty())
                        && s.diagnostic_rms_db.is_none_or(|v| v.is_finite() && v >= 0.)
                        && s.on_axis_rms_db
                            .iter()
                            .chain(&s.estimated_in_room_rms_db)
                            .all(|v| v.is_finite() && *v >= 0.)
                        && s.on_axis_rms_db.len() <= plan.targets.len()
                        && s.estimated_in_room_rms_db.len() <= plan.targets.len()
                        && (s.diagnostic_rms_db.is_none()
                            || (s.on_axis_rms_db.len() == plan.targets.len()
                                && s.estimated_in_room_rms_db.len() == plan.targets.len()))
                        && (s.violation_count > 0 || s.diagnostic_rms_db.is_some())
                })
        };
        let mut catalogue = vec![Vec::new()];
        for variable in &plan.variables {
            catalogue = catalogue
                .into_iter()
                .flat_map(|prefix| {
                    variable.values.iter().map(move |value| {
                        let mut p = prefix.clone();
                        p.push(*value);
                        p
                    })
                })
                .collect();
        }
        let mut expected_values = vec![original.clone()];
        expected_values.extend(catalogue.into_iter().filter(|v| *v != original));
        if self
            .history
            .iter()
            .map(|c| &c.values)
            .ne(expected_values.iter().take(self.history.len()))
            || self.exhausted_catalogue != (self.history.len() == expected_values.len())
        {
            return Err("campaign history is not the actual catalogue prefix".into());
        }
        let mut best = None;
        for (index, candidate) in self.history.iter().enumerate() {
            if candidate.values.len() != plan.variables.len()
                || !valid_scenarios(&candidate.scenarios)
                || (index == 0 && candidate.values != original)
                || (index > 0
                    && candidate
                        .values
                        .iter()
                        .zip(&plan.variables)
                        .any(|(v, p)| !p.values.contains(v)))
            {
                return Err("invalid campaign values or scenario diagnostics".into());
            }
            let feasible = candidate
                .scenarios
                .iter()
                .all(|s| s.violation_count == 0 && s.diagnostic_rms_db.is_some());
            if candidate.objective_rms_db.is_some() != feasible {
                return Err(
                    "infeasible/missing-metric candidate has an invalid ranking score".into(),
                );
            }
            if let Some(score) = candidate.objective_rms_db {
                let worst = candidate
                    .scenarios
                    .iter()
                    .filter_map(|s| s.diagnostic_rms_db)
                    .fold(0., f64::max);
                if !score.is_finite() || score < 0. || (score - worst).abs() > 1e-10 * worst.max(1.)
                {
                    return Err("campaign score is not its worst-corner loss".into());
                }
                if best.is_none_or(|i: usize| {
                    score < self.history[i].objective_rms_db.unwrap_or(f64::INFINITY)
                }) {
                    best = Some(index);
                }
            }
        }
        if self.best_index != best
            || self
                .finalist_maximum_complex_relative_error
                .is_some_and(|v| !v.is_finite() || v < 0.)
        {
            return Err("invalid best candidate or finalist diagnostic".into());
        }
        if let Some(candidate) = &self.candidate_document {
            let index = best
                .filter(|i| *i > 0)
                .ok_or("candidate publication requires a new feasible design")?;
            if self.history[0].objective_rms_db.is_some_and(|baseline| {
                self.history[index]
                    .objective_rms_db
                    .is_none_or(|score| score + plan.minimum_improvement_db >= baseline)
            }) {
                return Err("saved candidate does not meet minimum improvement".into());
            }
            if !valid_scenarios(&self.finalist_scenarios)
                || self
                    .finalist_scenarios
                    .iter()
                    .any(|s| s.violation_count > 0)
                || self
                    .finalist_maximum_complex_relative_error
                    .is_none_or(|v| v > 1e-8)
                || self.finalist_bem_frequency_evaluations
                    != multipliers.len() * plan.targets.len() * plan.frequency_weights.len()
                || self
                    .finalist_scenarios
                    .iter()
                    .zip(&self.history[index].scenarios)
                    .any(|(a, b)| {
                        a.diagnostic_rms_db
                            .zip(b.diagnostic_rms_db)
                            .is_none_or(|(a, b)| (a - b).abs() > 1e-6)
                    })
            {
                return Err(
                    "candidate project lacks independent all-corner/state verification".into(),
                );
            }
            candidate.validate().map_err(|e| e.to_string())?;
            let mut expected = document.clone();
            let circuit = expected
                .product
                .passive_circuit
                .as_mut()
                .ok_or("missing passive circuit")?;
            for (variable, value) in plan.variables.iter().zip(&self.history[index].values) {
                set_component_value(circuit, variable, *value)?;
            }
            let Some(StudyInputs::PassiveRadiation {
                crossover_campaign, ..
            }) = expected
                .studies
                .iter_mut()
                .find(|s| s.study.id == study_id)
                .and_then(|s| s.inputs.as_mut())
            else {
                return Err("missing radiation study".into());
            };
            *crossover_campaign = None;
            if **candidate != expected {
                return Err(
                    "saved candidate differs from declared component values/context".into(),
                );
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for CampaignPurpose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DesignImprovement => f.write_str("Design improvement"),
            Self::ReplicaFit {
                calibration_dataset_id,
                held_out_dataset_id,
                observation,
            } => write!(
                f,
                "Replica fitting · calibration {calibration_dataset_id} · held-out {held_out_dataset_id} · {:.3} V RMS · {:.3} m receiver / {:.3} m reporting",
                observation.voltage_vrms,
                observation.observation_distance_m,
                observation.reported_distance_m
            ),
        }
    }
}

impl std::fmt::Display for ComponentProperty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ResistanceOhm => "resistance (Ω)",
            Self::InductanceH => "inductance (H)",
            Self::CapacitanceF => "capacitance (F)",
        })
    }
}
