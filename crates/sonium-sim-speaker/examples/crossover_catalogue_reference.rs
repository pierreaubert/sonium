//! Emits independent raw candidate/corner evaluations through the public reuse API.

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker::crossover_campaign::CrossoverEvaluator;
use sonium_sim_speaker::simulation::SimulationControl;
use sonium_speaker_contract::crossover_campaign::set_component_value;
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = std::env::args().nth(1).ok_or("expected project path")?;
    let document = ProjectDocument::decode(&std::fs::read_to_string(source)?)?;
    let study = "radiation-neutral";
    let Some(StudyInputs::PassiveRadiation {
        crossover_campaign: Some(plan),
        ..
    }) = &document.studies[1].inputs
    else {
        return Err("expected catalogue campaign".into());
    };
    if plan.variables.len() != 1 {
        return Err("reference fixture expects one variable".into());
    }
    let evaluator = CrossoverEvaluator::prepare(&document, study, None)?;
    let mut evaluations = Vec::new();
    let variable = &plan.variables[0];
    for value in &variable.values {
        for multiplier in [
            1.,
            1. - variable.relative_tolerance,
            1. + variable.relative_tolerance,
        ] {
            let mut candidate = document.clone();
            set_component_value(
                candidate
                    .product
                    .passive_circuit
                    .as_mut()
                    .ok_or("missing circuit")?,
                variable,
                value * multiplier,
            )?;
            evaluations.push(serde_json::json!({"value":value,"multiplier":multiplier,"states":evaluator.evaluate(&candidate,study,None)?}));
        }
    }
    let mut changed = document.clone();
    changed
        .product
        .cabinet
        .as_mut()
        .ok_or("missing cabinet")?
        .outer_size_m[0] += 0.001;
    let geometry_rejection = evaluator
        .evaluate(&changed, study, None)
        .err()
        .ok_or("geometry change was accepted")?;
    let mut changed = document.clone();
    if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut changed.studies[0].inputs {
        drive.voltage_vrms *= 2.;
    }
    let acquisition_rejection = evaluator
        .evaluate(&changed, study, None)
        .err()
        .ok_or("drive change was accepted")?;
    let control = SimulationControl::new(0);
    control.cancel();
    let cancellation = evaluator
        .evaluate(&document, study, Some(&control))
        .err()
        .ok_or("cancelled evaluator was accepted")?;
    println!(
        "{}",
        serde_json::json!({"operator_identity":evaluator.baseline().switch_sweep.as_ref().ok_or("missing basis")?.operator_identity,
        "geometry_rejection":geometry_rejection,"acquisition_rejection":acquisition_rejection,"cancellation":cancellation,"evaluations":evaluations})
    );
    Ok(())
}
