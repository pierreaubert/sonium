//! Bounded all-state crossover catalogue search with independent finalist replay.
//!
//! Only component laws change during reuse. Physical product, acquisition and
//! exterior settings are held exactly fixed. Search is linear and one-way;
//! independent same-fidelity replay is not mesh or measured-speaker qualification.

// Rust guideline compliant 2026-02-21

use crate::passive_radiation::{evaluate_passive_radiation_with_control, evaluate_switch_states};
use crate::simulation::SimulationControl;
use num_complex::Complex64;
use sha2::{Digest, Sha256};
use sonium_speaker_contract::crossover_campaign::{
    CampaignScenario, CrossoverCampaignPlan, CrossoverCampaignResult, CrossoverCandidate,
    component_value, set_component_value,
};
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::radiation_result::PassiveRadiationResult;
use sonium_speaker_contract::switch_result::{PassiveSwitchOutcome, PassiveSwitchState};

/// A current-runtime exterior basis restricted to component-only candidate edits.
///
/// No constructor accepts a saved operator. Preparation runs real BEM and its
/// independent superposition gate before any candidate may reuse the fields.
#[derive(Debug)]
pub struct CrossoverEvaluator {
    context: Vec<u8>,
    baseline: PassiveRadiationResult,
    system_study_id: String,
}

fn without_campaign(document: &ProjectDocument, study_id: &str) -> Result<ProjectDocument, String> {
    let mut document = document.clone();
    let Some(StudyInputs::PassiveRadiation {
        crossover_campaign, ..
    }) = document
        .studies
        .iter_mut()
        .find(|s| s.study.id == study_id)
        .and_then(|s| s.inputs.as_mut())
    else {
        return Err("unknown passive radiation study".into());
    };
    *crossover_campaign = None;
    Ok(document)
}

fn context(document: &ProjectDocument, study_id: &str) -> Result<Vec<u8>, String> {
    let mut fixed = without_campaign(document, study_id)?;
    fixed.product.passive_circuit = None;
    serde_json::to_vec(&fixed).map_err(|e| e.to_string())
}

impl CrossoverEvaluator {
    /// Prepares a new independently checked unit-flow operator in this runtime.
    ///
    /// # Errors
    /// Rejects invalid inputs, missing all-state selection and failed BEM/network gates.
    pub fn prepare(
        document: &ProjectDocument,
        study_id: &str,
        control: Option<&SimulationControl>,
    ) -> Result<Self, String> {
        document.validate().map_err(|e| e.to_string())?;
        let scientific = without_campaign(document, study_id)?;
        let baseline = evaluate_passive_radiation_with_control(&scientific, study_id, control)?;
        Self::from_solved(&scientific, study_id, &baseline)
    }

    pub(crate) fn from_solved(
        document: &ProjectDocument,
        study_id: &str,
        baseline: &PassiveRadiationResult,
    ) -> Result<Self, String> {
        let identity = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
        );
        if baseline.canonical_document_sha256.as_deref() != Some(&identity) {
            return Err("operator preparation does not match its scientific document".into());
        }
        let basis = baseline
            .switch_sweep
            .as_ref()
            .ok_or("crossover search requires all-switch unit fields")?;
        basis.validate(baseline)?;
        let Some(StudyInputs::PassiveRadiation {
            system_study_id, ..
        }) = document
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("unknown passive radiation study".into());
        };
        Ok(Self {
            context: context(document, study_id)?,
            baseline: baseline.clone(),
            system_study_id: system_study_id.clone(),
        })
    }

    /// Returns actual baseline fields and the retained source operator provenance.
    pub fn baseline(&self) -> &PassiveRadiationResult {
        &self.baseline
    }

    /// Evaluates component-only edits with the current immutable exterior operator.
    ///
    /// # Errors
    /// Rejects every non-circuit scientific edit, malformed inputs and cancellation.
    /// Individual failed switch states remain explicit outcomes in a successful call.
    pub fn evaluate(
        &self,
        document: &ProjectDocument,
        study_id: &str,
        control: Option<&SimulationControl>,
    ) -> Result<Vec<PassiveSwitchState>, String> {
        document.validate().map_err(|e| e.to_string())?;
        if context(document, study_id)? != self.context {
            return Err("component-only operator reuse rejected a changed physical product, acquisition or exterior setting".into());
        }
        evaluate_switch_states(
            document,
            &self.system_study_id,
            &self.baseline.frequencies_hz,
            self.baseline
                .switch_sweep
                .as_ref()
                .ok_or("missing checked unit basis")?,
            control,
        )
    }
}

fn cancelled(control: Option<&SimulationControl>) -> Result<(), String> {
    if control.is_some_and(SimulationControl::is_cancelled) {
        Err("speaker simulation cancelled".into())
    } else {
        Ok(())
    }
}

fn scenarios(plan: &CrossoverCampaignPlan) -> Vec<Vec<f64>> {
    let nominal = vec![1.; plan.variables.len()];
    let mut corners = vec![Vec::new()];
    for variable in &plan.variables {
        let values = if variable.relative_tolerance > 0. {
            vec![
                1. - variable.relative_tolerance,
                1. + variable.relative_tolerance,
            ]
        } else {
            vec![1.]
        };
        corners = corners
            .into_iter()
            .flat_map(|prefix| {
                values.iter().map(move |v| {
                    let mut p = prefix.clone();
                    p.push(*v);
                    p
                })
            })
            .collect();
    }
    if corners.len() == 1 {
        vec![nominal]
    } else {
        let mut all = vec![nominal];
        all.extend(corners);
        all
    }
}

fn catalogue(plan: &CrossoverCampaignPlan, original: Vec<f64>) -> Vec<Vec<f64>> {
    let mut choices = vec![Vec::new()];
    for variable in &plan.variables {
        choices = choices
            .into_iter()
            .flat_map(|prefix| {
                variable.values.iter().map(move |v| {
                    let mut p = prefix.clone();
                    p.push(*v);
                    p
                })
            })
            .collect();
    }
    let mut result = vec![original.clone()];
    result.extend(choices.into_iter().filter(|v| *v != original));
    result
}

fn candidate_document(
    document: &ProjectDocument,
    plan: &CrossoverCampaignPlan,
    values: &[f64],
    multipliers: &[f64],
) -> Result<ProjectDocument, String> {
    let mut candidate = document.clone();
    let circuit = candidate
        .product
        .passive_circuit
        .as_mut()
        .ok_or("missing passive circuit")?;
    for ((variable, value), factor) in plan.variables.iter().zip(values).zip(multipliers) {
        set_component_value(circuit, variable, value * factor)?;
    }
    candidate.validate().map_err(|e| e.to_string())?;
    Ok(candidate)
}

fn diagnostic(
    plan: &CrossoverCampaignPlan,
    document: &ProjectDocument,
    states: &[PassiveSwitchState],
    frequencies: &[f64],
    multipliers: Vec<f64>,
) -> CampaignScenario {
    let mut result = CampaignScenario {
        multipliers,
        diagnostic_rms_db: None,
        on_axis_rms_db: Vec::new(),
        estimated_in_room_rms_db: Vec::new(),
        violation_count: 0,
        violations: Vec::new(),
    };
    let mut fail = |message: String| {
        result.violation_count += 1;
        if result.violations.len() < 64 {
            result.violations.push(message);
        }
    };
    let mut sum = 0.;
    let weights = plan.frequency_weights.iter().sum::<f64>();
    if states.len() != plan.targets.len() {
        fail("missing required switch-state metrics".into());
        return result;
    }
    for (state, target) in states.iter().zip(&plan.targets) {
        let label = state
            .settings
            .iter()
            .map(|s| format!("{}={}", s.control_id, s.position_id))
            .collect::<Vec<_>>()
            .join("/");
        let PassiveSwitchOutcome::Completed {
            network,
            spinorama,
            pressure_rms_pa,
            ..
        } = &state.outcome
        else {
            if let PassiveSwitchOutcome::Failed { reason } = &state.outcome {
                fail(format!("{label}: {reason}"));
            }
            continue;
        };
        if state.settings != target.settings
            || network.switch_states != state.settings
            || pressure_rms_pa.len() != frequencies.len()
            || pressure_rms_pa
                .iter()
                .any(|row| row.len() != 72 || row.iter().flatten().any(|v| !v.is_finite()))
            || network.points.len() != plan.frequency_weights.len()
            || spinorama.on_axis_db.len() != plan.frequency_weights.len()
            || spinorama.estimated_in_room_db.len() != plan.frequency_weights.len()
        {
            fail(format!(
                "{label}: missing/mismatched target or response axes"
            ));
            continue;
        }
        let oa = spinorama
            .on_axis_db
            .iter()
            .zip(&target.on_axis_db)
            .zip(&plan.frequency_weights)
            .map(|((v, t), w)| w * (v - t).powi(2))
            .sum::<f64>()
            / weights;
        let pir = spinorama
            .estimated_in_room_db
            .iter()
            .zip(&target.estimated_in_room_db)
            .zip(&plan.frequency_weights)
            .map(|((v, t), w)| w * (v - t).powi(2))
            .sum::<f64>()
            / weights;
        if !oa.is_finite() || !pir.is_finite() {
            fail(format!("{label}: acoustic loss exceeds numerical range"));
            continue;
        }
        result.on_axis_rms_db.push(oa.sqrt());
        result.estimated_in_room_rms_db.push(pir.sqrt());
        sum += (oa * plan.on_axis_weight + pir * plan.estimated_in_room_weight)
            / (plan.on_axis_weight + plan.estimated_in_room_weight);
        let expected_components = document
            .product
            .passive_circuit
            .as_ref()
            .and_then(|c| c.selected_elements(&state.settings).ok())
            .map(|elements| {
                elements
                    .iter()
                    .map(|e| e.id.as_str())
                    .collect::<std::collections::BTreeSet<_>>()
            });
        for (point, frequency) in network.points.iter().zip(frequencies) {
            let prefix = format!("{label} {} Hz", point.frequency_hz);
            let z = Complex64::new(point.impedance_ohm[0], point.impedance_ohm[1]);
            if point.frequency_hz != *frequency
                || point
                    .drivers
                    .iter()
                    .map(|d| d.driver_id.as_str())
                    .collect::<Vec<_>>()
                    != document
                        .product
                        .drivers
                        .iter()
                        .map(|d| d.id.as_str())
                        .collect::<Vec<_>>()
                || point
                    .ports
                    .iter()
                    .map(|p| p.port_id.as_str())
                    .collect::<Vec<_>>()
                    != document
                        .product
                        .ports
                        .iter()
                        .map(|p| p.id.as_str())
                        .collect::<Vec<_>>()
                || expected_components.as_ref().is_none_or(|ids| {
                    point.components.len() != ids.len()
                        || point
                            .components
                            .iter()
                            .map(|c| c.component_id.as_str())
                            .collect::<std::collections::BTreeSet<_>>()
                            != *ids
                })
            {
                fail(format!(
                    "{prefix}: missing/mismatched frequency, driver, port or active component metrics"
                ));
            }
            if !z.re.is_finite() || !z.im.is_finite() || !z.norm().is_finite() {
                fail(format!("{prefix}: invalid terminal impedance"));
            }
            if point.within_conservative_lumped_geometry_bounds != Some(true) {
                fail(format!(
                    "{prefix}: lumped geometry is outside its declared envelope or unknown"
                ));
            }
            for (name, value, limit) in [
                (
                    "inverse impedance magnitude",
                    plan.limits.minimum_impedance_ohm,
                    z.norm(),
                ),
                (
                    "absolute impedance phase (degrees)",
                    z.arg().to_degrees().abs(),
                    plan.limits.maximum_impedance_phase_degrees,
                ),
                (
                    "source RMS current (A)",
                    point.source_current_rms_a[0].hypot(point.source_current_rms_a[1]),
                    plan.limits.maximum_source_current_arms,
                ),
            ] {
                if !value.is_finite() || value > limit {
                    fail(format!("{prefix}: {name} {value} exceeds {limit}"));
                }
            }
            for driver in &point.drivers {
                if !driver.peak_excursion_m.is_finite()
                    || driver.peak_excursion_m < 0.
                    || plan
                        .limits
                        .driver_peak_excursion_m
                        .get(&driver.driver_id)
                        .is_none_or(|limit| driver.peak_excursion_m > *limit)
                {
                    fail(format!(
                        "{prefix}: driver {} peak excursion limit exceeded/missing",
                        driver.driver_id
                    ));
                }
            }
            for port in &point.ports {
                if !port.outlet_mean_peak_mach.is_finite()
                    || port.outlet_mean_peak_mach < 0.
                    || port.outlet_mean_peak_mach > plan.limits.maximum_port_peak_mach
                {
                    fail(format!(
                        "{prefix}: port {} peak Mach limit exceeded",
                        port.port_id
                    ));
                }
            }
            for component in &point.components {
                let Some(rating) = plan.limits.component_ratings.get(&component.component_id)
                else {
                    fail(format!(
                        "{prefix}: missing component rating {}",
                        component.component_id
                    ));
                    continue;
                };
                if component
                    .voltage_rms_v
                    .iter()
                    .chain(&component.current_rms_a)
                    .any(|v| !v.is_finite())
                    || !component.dissipation_w.is_finite()
                    || component.voltage_rms_v[0].hypot(component.voltage_rms_v[1])
                        > rating.voltage_vrms
                    || component.current_rms_a[0].hypot(component.current_rms_a[1])
                        > rating.current_arms
                    || component.dissipation_w > rating.dissipation_w
                {
                    fail(format!(
                        "{prefix}: component {} RMS voltage/current/dissipation rating exceeded",
                        component.component_id
                    ));
                }
            }
        }
    }
    if !sum.is_finite() {
        fail("combined acoustic loss exceeds numerical range".into());
    }
    if result.on_axis_rms_db.len() == states.len() && sum.is_finite() {
        result.diagnostic_rms_db = Some((sum / states.len() as f64).sqrt());
    }
    result
}

fn field_error(expected: &[Vec<[f64; 2]>], actual: &[Vec<[f64; 2]>]) -> f64 {
    expected
        .iter()
        .zip(actual)
        .map(|(a, b)| {
            let error = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
                .sum::<f64>()
                .sqrt();
            let scale = a
                .iter()
                .map(|v| v[0].powi(2) + v[1].powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-14);
            error / scale
        })
        .fold(0., f64::max)
}

pub(crate) fn run_campaign(
    document: &ProjectDocument,
    study_id: &str,
    plan: &CrossoverCampaignPlan,
    baseline: &PassiveRadiationResult,
    control: Option<&SimulationControl>,
    checkpoint: Option<&crate::campaign_checkpoint::CampaignCheckpointFile>,
) -> Result<CrossoverCampaignResult, String> {
    plan.validate(document, study_id)?;
    let evaluator = CrossoverEvaluator::from_solved(document, study_id, baseline)?;
    let circuit = document
        .product
        .passive_circuit
        .as_ref()
        .ok_or("missing passive circuit")?;
    let original = plan
        .variables
        .iter()
        .map(|v| component_value(circuit, v))
        .collect::<Result<Vec<_>, _>>()?;
    let choices = catalogue(plan, original);
    let corners = scenarios(plan);
    let per_candidate = corners.len() * plan.targets.len() * baseline.frequencies_hz.len();
    let mut result=CrossoverCampaignResult {schema_version:1,purpose:plan.purpose.clone(),target_provenance:plan.target_provenance.clone(),variables:plan.variables.clone(),plan_sha256:plan.identity()?,
        operator_identity:baseline.switch_sweep.as_ref().ok_or("missing basis")?.operator_identity.clone(),history:Vec::new(),best_index:None,exhausted_catalogue:false,
        charged_network_frequency_evaluations:(plan.targets.len()+1)*baseline.frequencies_hz.len(),finalist_bem_frequency_evaluations:0,finalist_maximum_complex_relative_error:None,finalist_scenarios:Vec::new(),candidate_document:None,
        notes:vec!["Catalogue enumeration uses actual supplied component values, with nominal and all independent tolerance corners; no post-search snapping".into(),
            "Ranking is worst-corner weighted RMS dB error across the separately declared on-axis and estimated-in-room targets for every switch state".into(),
            "Candidates outside known lumped geometry bounds or failing any electrical, excursion, port or component constraint have no rankable objective".into(),
            "Same-fidelity direct BEM replay does not qualify mesh/angles, exterior feedback, full-band performance or measured-speaker agreement".into(),
            "Replica fitting uses supplied calibration targets only. Held-out dataset identities are reserved; no held-out measurement validation is claimed".into()]};
    if let Some(checkpoint) = checkpoint {
        checkpoint.restore(document, study_id, &mut result)?;
    }
    let completed_prefix = result.history.len();
    for values in choices.iter().skip(completed_prefix) {
        cancelled(control)?;
        // Reserve both cached prediction and independent all-corner finalist work.
        if result.history.len() >= plan.maximum_candidates
            || result.charged_network_frequency_evaluations + 3 * per_candidate
                > plan.maximum_network_frequency_evaluations
        {
            break;
        }
        // Charge the entire candidate before any cancellable work. A discarded
        // partial candidate remains charged after a crash or cancellation.
        result.charged_network_frequency_evaluations += per_candidate;
        if let Some(checkpoint) = checkpoint {
            checkpoint.save(document, study_id, &result)?;
        }
        let mut record = CrossoverCandidate {
            values: values.clone(),
            objective_rms_db: None,
            scenarios: Vec::new(),
        };
        for multipliers in &corners {
            cancelled(control)?;
            let outcome = candidate_document(document, plan, values, multipliers)
                .and_then(|candidate| evaluator.evaluate(&candidate, study_id, control));
            let scenario = match outcome {
                Ok(states) => diagnostic(
                    plan,
                    document,
                    &states,
                    &baseline.frequencies_hz,
                    multipliers.clone(),
                ),
                Err(reason) => {
                    cancelled(control)?;
                    CampaignScenario {
                        multipliers: multipliers.clone(),
                        diagnostic_rms_db: None,
                        on_axis_rms_db: Vec::new(),
                        estimated_in_room_rms_db: Vec::new(),
                        violation_count: 1,
                        violations: vec![reason],
                    }
                }
            };
            record.scenarios.push(scenario);
        }
        if record
            .scenarios
            .iter()
            .all(|s| s.violation_count == 0 && s.diagnostic_rms_db.is_some())
        {
            record.objective_rms_db = record
                .scenarios
                .iter()
                .filter_map(|s| s.diagnostic_rms_db)
                .max_by(f64::total_cmp);
        }
        let index = result.history.len();
        if let Some(score) = record.objective_rms_db
            && result.best_index.is_none_or(|best| {
                score
                    < result.history[best]
                        .objective_rms_db
                        .unwrap_or(f64::INFINITY)
            })
        {
            result.best_index = Some(index);
        }
        result.history.push(record);
        result.exhausted_catalogue = result.history.len() == choices.len();
        if let Some(checkpoint) = checkpoint {
            checkpoint.save(document, study_id, &result)?;
        }
    }
    result.exhausted_catalogue = result.history.len() == choices.len();
    let Some(best) = result.best_index.filter(|i| *i > 0) else {
        result.notes.push("No feasible candidate improves the original baseline; no candidate project is produced".into());
        return Ok(result);
    };
    let best_loss = result.history[best]
        .objective_rms_db
        .ok_or("missing feasible objective")?;
    if result.history[0]
        .objective_rms_db
        .is_some_and(|baseline| best_loss + plan.minimum_improvement_db >= baseline)
    {
        result.notes.push(
            "Best feasible search candidate does not meet the declared minimum improvement".into(),
        );
        return Ok(result);
    }
    if result.charged_network_frequency_evaluations + 2 * per_candidate
        > plan.maximum_network_frequency_evaluations
    {
        result.notes.push("Cumulative budget cannot fund another independent finalist replay; search history is retained without an accepted candidate".into());
        return Ok(result);
    }
    result.charged_network_frequency_evaluations += 2 * per_candidate;
    if let Some(checkpoint) = checkpoint {
        checkpoint.save(document, study_id, &result)?;
    }
    let values = result.history[best].values.clone();
    let verification_work = corners.len() * plan.targets.len() * baseline.frequencies_hz.len();
    if let Some(control) = control {
        control.reserve_frequency_evaluations(verification_work);
    }
    let mut maximum = 0.0_f64;
    for multipliers in &corners {
        cancelled(control)?;
        let candidate = candidate_document(document, plan, &values, multipliers)?;
        let predicted = evaluator.evaluate(&candidate, study_id, control)?;
        let mut direct = Vec::new();
        for state in &predicted {
            cancelled(control)?;
            let mut independent = without_campaign(&candidate, study_id)?;
            let Some(StudyInputs::PassiveRadiation {
                all_switch_states,
                source_contributions,
                ..
            }) = independent
                .studies
                .iter_mut()
                .find(|s| s.study.id == study_id)
                .and_then(|s| s.inputs.as_mut())
            else {
                return Err("missing radiation study".into());
            };
            *all_switch_states = false;
            *source_contributions = false;
            let Some(StudyInputs::PassiveSystem { switch_states, .. }) = independent
                .studies
                .iter_mut()
                .find(|s| s.study.id == evaluator.system_study_id)
                .and_then(|s| s.inputs.as_mut())
            else {
                return Err("missing loaded study".into());
            };
            *switch_states = state.settings.clone();
            let field = match evaluate_passive_radiation_with_control(
                &independent,
                study_id,
                control,
            ) {
                Ok(field) => field,
                Err(reason) => {
                    cancelled(control)?;
                    result.notes.push(format!("Independent finalist solve failed: {reason}; no candidate project is produced"));
                    return Ok(result);
                }
            };
            if let PassiveSwitchOutcome::Completed {
                pressure_rms_pa, ..
            } = &state.outcome
            {
                maximum = maximum.max(field_error(pressure_rms_pa, &field.pressure_rms_pa));
            }
            direct.push(PassiveSwitchState {
                settings: state.settings.clone(),
                outcome: PassiveSwitchOutcome::Completed {
                    network: Box::new(field.network),
                    pressure_rms_pa: field.pressure_rms_pa,
                    spinorama: field.spinorama,
                    horizontal_beamwidth_degrees: field.horizontal_beamwidth_degrees,
                },
            });
            result.finalist_bem_frequency_evaluations += baseline.frequencies_hz.len();
        }
        result.finalist_scenarios.push(diagnostic(
            plan,
            document,
            &direct,
            &baseline.frequencies_hz,
            multipliers.clone(),
        ));
    }
    result.finalist_maximum_complex_relative_error = Some(maximum);
    let parity = result
        .finalist_scenarios
        .iter()
        .zip(&result.history[best].scenarios)
        .all(|(actual, predicted)| {
            actual.violation_count == 0
                && actual
                    .diagnostic_rms_db
                    .zip(predicted.diagnostic_rms_db)
                    .is_some_and(|(a, b)| (a - b).abs() <= 1e-6)
        });
    if maximum <= 1e-8 && parity {
        let nominal = vec![1.; values.len()];
        result.candidate_document = Some(Box::new(without_campaign(
            &candidate_document(document, plan, &values, &nominal)?,
            study_id,
        )?));
        result.notes.push("Improved project passed independent same-fidelity BEM/network replay at every state and tolerance corner; physical qualification remains pending".into());
    } else {
        result.notes.push(
            "Independent finalist parity/feasibility failed; no candidate project is produced"
                .into(),
        );
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (ProjectDocument, CrossoverCampaignPlan) {
        let document = ProjectDocument::decode(include_str!(
            "../../../../reference/speaker/l150/crossover-campaign-demo.json"
        ))
        .unwrap();
        let Some(StudyInputs::PassiveRadiation {
            crossover_campaign: Some(plan),
            ..
        }) = &document.studies[1].inputs
        else {
            panic!("campaign fixture")
        };
        (document.clone(), plan.clone())
    }

    #[test]
    fn declared_catalogue_and_independent_corners_preserve_baseline_and_actual_values() {
        let (_, plan) = fixture();
        assert_eq!(
            catalogue(&plan, vec![0.0022]),
            vec![vec![0.0022], vec![0.0012], vec![0.0033]]
        );
        assert_eq!(scenarios(&plan), vec![vec![1.], vec![0.98], vec![1.02]]);
        let mut zero = plan;
        zero.variables[0].relative_tolerance = 0.;
        assert_eq!(scenarios(&zero), vec![vec![1.]]);
    }

    #[test]
    fn four_component_catalogues_enumerate_all_independent_tolerance_corners() {
        use sonium_speaker_contract::crossover_campaign::{ComponentProperty, ComponentVariable};
        let (mut document, mut plan) = fixture();
        for (id, property, values) in [
            (
                "woofer-lowpass",
                ComponentProperty::InductanceH,
                vec![0.0027, 0.003],
            ),
            (
                "mid-highpass",
                ComponentProperty::CapacitanceF,
                vec![0.000082, 0.0001],
            ),
            (
                "hf-highpass",
                ComponentProperty::CapacitanceF,
                vec![0.0000068, 0.0000082],
            ),
        ] {
            plan.variables.push(ComponentVariable {
                component_id: id.into(),
                property,
                values,
                relative_tolerance: 0.01,
            });
        }
        if let Some(StudyInputs::PassiveRadiation {
            crossover_campaign, ..
        }) = &mut document.studies[1].inputs
        {
            *crossover_campaign = Some(plan.clone());
        }
        document.validate().unwrap();
        let original = plan
            .variables
            .iter()
            .map(|v| {
                component_value(document.product.passive_circuit.as_ref().unwrap(), v).unwrap()
            })
            .collect();
        assert_eq!(catalogue(&plan, original).len(), 24);
        let corners = scenarios(&plan);
        assert_eq!(corners.len(), 17);
        assert_eq!(
            corners
                .iter()
                .map(|row| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            17
        );
    }

    #[test]
    fn context_reuse_allows_only_circuit_changes_and_campaign_metadata() {
        let (document, plan) = fixture();
        let fixed = context(&document, "radiation-neutral").unwrap();
        let changed = candidate_document(&document, &plan, &[0.0033], &[1.02]).unwrap();
        assert_eq!(context(&changed, "radiation-neutral").unwrap(), fixed);
        let mut changed = document.clone();
        changed.product.cabinet.as_mut().unwrap().outer_size_m[0] += 0.001;
        assert_ne!(context(&changed, "radiation-neutral").unwrap(), fixed);
        let mut changed = document.clone();
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut changed.studies[0].inputs {
            drive.voltage_vrms *= 2.;
        }
        assert_ne!(context(&changed, "radiation-neutral").unwrap(), fixed);
    }

    #[test]
    fn perfect_acoustic_fit_cannot_hide_missing_metrics_or_invalid_geometry_domain() {
        let (document, mut plan) = fixture();
        let result: PassiveRadiationResult = serde_json::from_str(include_str!(
            "../../../../reference/speaker/validation/switch-sweep.result.json"
        ))
        .unwrap();
        let states = &result.switch_sweep.as_ref().unwrap().states;
        for (target, state) in plan.targets.iter_mut().zip(states) {
            if let PassiveSwitchOutcome::Completed { spinorama, .. } = &state.outcome {
                target.on_axis_db = spinorama.on_axis_db.clone();
                target.estimated_in_room_db = spinorama.estimated_in_room_db.clone();
            }
        }
        let scenario = diagnostic(&plan, &document, states, &result.frequencies_hz, vec![1.]);
        assert_eq!(scenario.diagnostic_rms_db, Some(0.));
        assert!(scenario.violation_count > 0);
        assert!(scenario.violations.iter().any(|r| r.contains("geometry")));
        let mut corrupt = states.clone();
        if let PassiveSwitchOutcome::Completed { network, .. } = &mut corrupt[0].outcome {
            network.points[0].components.pop();
            network.points[0].drivers[0].peak_excursion_m = f64::NAN;
        }
        let scenario = diagnostic(&plan, &document, &corrupt, &result.frequencies_hz, vec![1.]);
        assert!(
            scenario
                .violations
                .iter()
                .any(|r| r.contains("missing/mismatched"))
        );
        assert!(
            scenario
                .violations
                .iter()
                .any(|r| r.contains("peak excursion"))
        );
    }
}
