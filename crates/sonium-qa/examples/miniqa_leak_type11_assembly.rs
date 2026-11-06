//! Original TYPE11 topology and complete contact-epoch force assembly diagnostics.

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
struct InitialNode {
    position: [f64; 3],
    mass: f64,
}
#[derive(Deserialize)]
struct Edge {
    nodes: [i64; 2],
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
    pairs: BTreeSet<(usize, usize)>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    history_values_unchanged: usize,
    initial_nodes: BTreeMap<i64, InitialNode>,
    edges: Vec<Edge>,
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
    state.enable_original_edges(&deck, &initial)?;
    Ok((state, deck, initial))
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/type11_assembly_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let (mut state, _, _) = model()?;
    let fixture = fixture()?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.history_values_unchanged != 136382
        || fixture.edges.len() != 1212
        || fixture.initial_nodes.len() != 602
        || fixture.epochs.len() != 3
    {
        return Err("invalid complete TYPE11 source scope".into());
    }
    let mut contact = state
        .edge_contact
        .clone()
        .ok_or("missing TYPE11 contact model")?;
    if contact.edges.len() != 1212
        || state
            .edge_loads
            .as_ref()
            .ok_or("missing initial edge forces")?
            .active_pairs
            != 0
    {
        return Err("original edge initialization differs from source".into());
    }
    let mut worst: f64 = 0.;
    let mut mass_error: f64 = 0.;
    for (&id, expected) in &fixture.initial_nodes {
        let actual = &state.nodes[&id];
        for (a, b) in actual.state.position.into_iter().zip(expected.position) {
            worst = worst.max((a - b).abs() / b.abs().max(1.));
        }
        mass_error = mass_error.max((actual.parameters.mass - expected.mass).abs() / expected.mass);
    }
    for (actual, expected) in contact.edges.iter().zip(&fixture.edges) {
        if actual.nodes != expected.nodes {
            return Err("original ordered edge topology mismatch".into());
        }
        worst = worst.max((actual.stiffness - expected.stiffness).abs());
    }
    let mut counts = Vec::new();
    for epoch in &fixture.epochs {
        if epoch.nodes.keys().ne(state.nodes.keys()) || epoch.loads.keys().ne(state.nodes.keys()) {
            return Err("incomplete source force-epoch mesh".into());
        }
        for (&id, node) in &mut state.nodes {
            node.state.position = epoch.nodes[&id].position;
            node.state.velocity = epoch.nodes[&id].velocity;
            mass_error = mass_error
                .max((node.parameters.mass - epoch.nodes[&id].mass).abs() / epoch.nodes[&id].mass);
        }
        let r = contact.evaluate(&state.nodes, epoch.completed_dt)?;
        if r.pairs != epoch.pairs {
            return Err(format!(
                "TYPE11 accepted pair set mismatch at cycle{}:native{} vs source{};native-only{:?};source-only{:?}",
                epoch.cycle,
                r.pairs.len(),
                epoch.pairs.len(),
                r.pairs.difference(&epoch.pairs).take(5).collect::<Vec<_>>(),
                epoch.pairs.difference(&r.pairs).take(5).collect::<Vec<_>>()
            ));
        }
        counts.push(r.active_pairs);
        for (&id, load) in &r.nodes {
            let expected = &epoch.loads[&id];
            for (a, b) in load
                .force
                .into_iter()
                .zip(expected.force)
                .chain([(load.stiffness, expected.stiffness)])
            {
                worst = worst.max((a - b).abs() / b.abs().max(1.));
            }
        }
    }
    if worst > 2e-12 || mass_error > 2e-15 {
        return Err(format!(
            "TYPE11 assembly mismatch:force{worst},mass{mass_error}"
        ));
    }
    Ok(
        serde_json::json!({"edges":1212,"nodes":602,"source_epochs":3,"source_epoch_times":fixture.epochs.iter().map(|e|e.time).collect::<Vec<_>>(),"accepted_pair_counts":counts,"initial_impacts":0,"worst_scaled_component_error":worst,"worst_relative_nodal_mass_error":mass_error,"source_history_values_unchanged":fixture.history_values_unchanged,"full_case_qualified":false,"physical_work_certified":false,"scope":"Original ordered LINE/SURF edges and stiffness,nodal mass/position fields,all accepted TYPE11 pair sets and complete nodal force/stiffness scatter at cycles119-121. TYPE7 and full native END40 strict histories remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: complete original TYPE11 topology/search/force epochs;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_edges_and_complete_source_force_epochs_match() {
        validate().unwrap();
    }
    #[test]
    fn failed_edge_assembly_preserves_deactivation_state() {
        let (mut state, _, _) = model().unwrap();
        let mut contact = state.edge_contact.take().unwrap();
        contact.inactive.insert(0);
        let before = format!("{contact:?}");
        state.nodes.values_mut().next().unwrap().state.velocity[1] = f64::NAN;
        assert!(contact.evaluate(&state.nodes, 0.001).is_err());
        assert_eq!(format!("{contact:?}"), before);
    }
    #[test]
    fn changed_original_contact_controls_are_rejected() {
        let (_, mut deck, initial) = model().unwrap();
        let c = deck
            .cards
            .iter_mut()
            .find(|c| c.kind == sonium_qa::rad_parse::CardKind::InterType11)
            .unwrap();
        c.fields[1][1] = "0.1".into();
        assert!(native::type11::Contact::from_deck(&deck, &initial).is_err());
    }
    #[test]
    fn deactivated_secondary_stays_removed_and_can_still_serve_as_main() {
        let (mut state, _, _) = model().unwrap();
        let mut contact = native::type11::Contact {
            edges: vec![
                native::type11::Edge {
                    nodes: [1, 2],
                    stiffness: 0.13,
                },
                native::type11::Edge {
                    nodes: [3, 4],
                    stiffness: 0.13,
                },
                native::type11::Edge {
                    nodes: [5, 6],
                    stiffness: 0.13,
                },
            ],
            inactive: BTreeSet::new(),
            gap: 2.,
        };
        for (id, point) in [
            (1, [-2., 100., 1.]),
            (2, [2., 100., 1.]),
            (3, [-2., 0., 0.05]),
            (4, [2., 0., 0.05]),
            (5, [0., -2., 0.]),
            (6, [0., 2., 0.]),
        ] {
            state.nodes.get_mut(&id).unwrap().state.position = point;
        }
        let first = contact.evaluate(&state.nodes, 0.001).unwrap();
        assert_eq!(first.deactivated_edges, 1);
        assert_eq!(contact.inactive, BTreeSet::from([1]));
        for (id, point) in [
            (1, [-2., 0., 1.05]),
            (2, [2., 0., 1.05]),
            (5, [0., -2., 100.]),
            (6, [0., 2., 100.]),
        ] {
            state.nodes.get_mut(&id).unwrap().state.position = point;
        }
        let next = contact.evaluate(&state.nodes, 0.001).unwrap();
        assert_eq!(next.pairs, BTreeSet::from([(0, 1)]));
        assert!(next.nodes[&1].force[2] + next.nodes[&2].force[2] > 0.);
    }
    #[test]
    fn contact_failure_after_drift_preserves_the_entire_mechanical_state() {
        let (mut state, _, _) = model().unwrap();
        state.edge_contact.as_mut().unwrap().gap = f64::NAN;
        let before = format!("{state:?}");
        let loads = state.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        assert!(state.advance(&loads, 0.0001).is_err());
        assert_eq!(format!("{state:?}"), before);
    }
    #[test]
    fn captured_nonzero_edge_forces_reach_the_nodal_kick_and_drift() {
        let (mut state, _, _) = model().unwrap();
        let data = fixture().unwrap();
        let epoch = &data.epochs[0];
        for (&id, n) in &mut state.nodes {
            n.state.position = epoch.nodes[&id].position;
            n.state.velocity = epoch.nodes[&id].velocity;
        }
        state.time = epoch.time;
        state.previous_dt = epoch.completed_dt;
        state.edge_loads = Some(
            state
                .edge_contact
                .as_mut()
                .unwrap()
                .evaluate(&state.nodes, epoch.completed_dt)
                .unwrap(),
        );
        let expected = state.edge_loads.clone().unwrap();
        assert!(
            expected
                .nodes
                .values()
                .any(|n| n.force.iter().any(|&x| x != 0.))
        );
        // Cancel the stored shell force to isolate the actual captured contact
        // forces in the full nodal driver. This is an integration control.
        let external = state
            .shell_loads
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.force))
            .collect();
        let r = state.advance(&external, 1e-6).unwrap();
        for (&id, n) in &r.nodes {
            let p = state.nodes[&id].parameters;
            for axis in 0..3 {
                let acceleration = if p.translation_fixed {
                    0.
                } else {
                    epoch.loads[&id].force[axis] * (1. / p.mass)
                };
                // The compiled source fixture's per-interface force sum and
                // ASSPAR4's sorted individual slots can differ in rounding.
                assert!(
                    (n.acceleration[axis] - acceleration).abs() < 1e-12 * (1. + acceleration.abs())
                );
                if !p.translation_fixed {
                    let velocity =
                        epoch.nodes[&id].velocity[axis] + r.velocity_dt * n.acceleration[axis];
                    assert_eq!(n.state.velocity[axis], velocity);
                    assert_eq!(
                        n.state.position[axis],
                        epoch.nodes[&id].position[axis] + 1e-6 * velocity
                    );
                }
            }
        }
    }
}
