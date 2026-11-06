//! Original TYPE7 topology and complete quad/triangle contact force epochs.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell diagnostics share stateless kernels."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared mechanics exposes independent source-controlled diagnostics."
)]
#[path = "../bin/support/leak_shell_dynamics.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};
#[derive(Deserialize)]
struct Face {
    nodes: [i64; 4],
    triangle: bool,
    stiffness: f64,
}
#[derive(Deserialize)]
struct Node {
    position: [f64; 3],
    velocity: [f64; 3],
    mass: f64,
}
#[derive(Deserialize)]
struct Load {
    force: [f64; 6],
    stiffness: f64,
}
#[derive(Deserialize)]
struct Epoch {
    cycle: usize,
    time: f64,
    completed_dt: f64,
    nodes: BTreeMap<i64, Node>,
    loads: BTreeMap<i64, Load>,
    pairs: BTreeSet<(i64, usize)>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    source_history_values_unchanged: usize,
    faces: Vec<Face>,
    secondaries: BTreeSet<i64>,
    epochs: Vec<Epoch>,
}
type Initialization = (
    native::Dynamics,
    RadDeck,
    native::assembly::initial::InitialState,
);
fn model() -> Result<Initialization, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
    let deck = RadDeck::parse_file(&path).map_err(|e| e.to_string())?;
    let initial = native::assembly::initial::initialize(&path)?;
    let mut state = native::Dynamics::new(&initial)?;
    state.enable_original_faces(&deck, &initial)?;
    Ok((state, deck, initial))
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/type7_assembly_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let (mut state, _, _) = model()?;
    let data = fixture()?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.source_history_values_unchanged != 136382
        || data.faces.len() != 612
        || data.secondaries.len() != 602
        || data.epochs.len() != 3
    {
        return Err("invalid TYPE7 full-mesh source scope".into());
    }
    let mut contact = state.face_contact.clone().ok_or("missing TYPE7 model")?;
    if contact.secondaries != data.secondaries
        || state.face_loads.as_ref().unwrap().active_pairs != 0
    {
        return Err("TYPE7 secondary group or initial impacts mismatch".into());
    }
    let mut worst: f64 = 0.;
    let mut mass_error: f64 = 0.;
    for (actual, expected) in contact.faces.iter().zip(&data.faces) {
        if actual.nodes != expected.nodes || actual.triangle != expected.triangle {
            return Err("TYPE7 ordered face topology mismatch".into());
        }
        worst = worst.max((actual.stiffness - expected.stiffness).abs());
    }
    let mut counts = Vec::new();
    for epoch in &data.epochs {
        if epoch.nodes.keys().ne(state.nodes.keys()) || epoch.loads.keys().ne(state.nodes.keys()) {
            return Err("incomplete TYPE7 source mesh state".into());
        }
        for (&id, n) in &mut state.nodes {
            n.state.position = epoch.nodes[&id].position;
            n.state.velocity = epoch.nodes[&id].velocity;
            mass_error = mass_error
                .max((n.parameters.mass - epoch.nodes[&id].mass).abs() / epoch.nodes[&id].mass);
        }
        let result = contact.evaluate(&state.nodes, epoch.completed_dt)?;
        if result.pairs != epoch.pairs {
            return Err(format!(
                "TYPE7 pair set differs at cycle{}:native{} source{};native-only{:?};source-only{:?}",
                epoch.cycle,
                result.pairs.len(),
                epoch.pairs.len(),
                result
                    .pairs
                    .difference(&epoch.pairs)
                    .take(4)
                    .collect::<Vec<_>>(),
                epoch
                    .pairs
                    .difference(&result.pairs)
                    .take(4)
                    .collect::<Vec<_>>()
            ));
        }
        counts.push(result.active_pairs);
        for (&id, n) in &result.nodes {
            let expected = &epoch.loads[&id];
            for (a, b) in n
                .force
                .into_iter()
                .zip(expected.force)
                .chain([(n.stiffness, expected.stiffness)])
            {
                worst = worst.max((a - b).abs() / b.abs().max(1.));
            }
        }
    }
    if worst > 2e-12 || mass_error > 2e-15 {
        return Err(format!(
            "TYPE7 full force/stiffness source mismatch:{worst}"
        ));
    }
    Ok(
        serde_json::json!({"faces":612,"quads":588,"triangles":24,"secondaries":602,"initial_impacts":0,"source_epochs":3,"accepted_pair_counts":counts,"source_epoch_times":data.epochs.iter().map(|e|e.time).collect::<Vec<_>>(),"worst_scaled_component_error":worst,"worst_relative_nodal_mass_error":mass_error,"source_history_values_unchanged":data.source_history_values_unchanged,"full_case_qualified":false,"physical_work_certified":false,"scope":"All original TYPE7 topology/secondaries and complete accepted-pair sets plus nodal force/stiffness scatter at cycles119-121. Combined native END40 histories remain unqualified."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: complete original TYPE7 topology/search/force epochs;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_original_type7_search_and_force_epochs_match() {
        validate().unwrap();
    }
    #[test]
    fn changed_source_controls_and_invalid_assembly_are_rejected() {
        let (state, mut deck, initial) = model().unwrap();
        let card = deck
            .cards
            .iter_mut()
            .find(|c| c.kind == sonium_qa::rad_parse::CardKind::InterType7)
            .unwrap();
        card.fields[3][1] = "0.1".into();
        assert!(native::type7::Contact::from_deck(&deck, &initial).is_err());
        let mut contact = state.face_contact.unwrap();
        let before = format!("{contact:?}");
        let mut nodes = state.nodes;
        nodes.pop_first();
        assert!(contact.evaluate(&nodes, 0.001).is_err());
        assert_eq!(format!("{contact:?}"), before);
    }
    #[test]
    fn captured_type7_forces_reach_the_nodal_update() {
        let (mut state, _, _) = model().unwrap();
        let data = fixture().unwrap();
        let e = &data.epochs[0];
        for (&id, n) in &mut state.nodes {
            n.state.position = e.nodes[&id].position;
            n.state.velocity = e.nodes[&id].velocity;
            assert!((n.parameters.mass - e.nodes[&id].mass).abs() < 2e-15 * e.nodes[&id].mass);
        }
        state.time = e.time;
        state.previous_dt = e.completed_dt;
        state.face_loads = Some(
            state
                .face_contact
                .as_mut()
                .unwrap()
                .evaluate(&state.nodes, e.completed_dt)
                .unwrap(),
        );
        let expected = state.face_loads.clone().unwrap();
        assert!(expected.active_pairs > 0);
        let external = state
            .shell_loads
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.force))
            .collect();
        let r = state.advance(&external, 1e-6).unwrap();
        for (&id, n) in &r.nodes {
            for axis in 0..3 {
                let p = state.nodes[&id].parameters;
                let acceleration = if p.translation_fixed {
                    0.
                } else {
                    e.loads[&id].force[axis] * (1. / p.mass)
                };
                // Compare against the compiled per-interface control; actual
                // PARITH/ON sorts individual slots before adding the force.
                assert!(
                    (n.acceleration[axis] - acceleration).abs() < 1e-12 * (1. + acceleration.abs())
                );
            }
        }
    }
    #[test]
    fn later_contact_failure_rolls_back_all_mechanical_state() {
        let (mut state, _, _) = model().unwrap();
        state.face_contact.as_mut().unwrap().gap = f64::NAN;
        let before = format!("{state:?}");
        let external = state.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        assert!(state.advance(&external, 0.0001).is_err());
        assert_eq!(format!("{state:?}"), before);
    }
}
