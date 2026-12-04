//! Checks original TYPE7 initialization and native virgin self-contact search.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_contact.rs"]
mod native;
use serde::Deserialize;
#[derive(Deserialize)]
struct Secondary {
    id: i64,
    stiffness: f64,
    gap: f64,
}
#[derive(Deserialize)]
struct Face {
    nodes: [i64; 4],
    stiffness: f64,
    gap: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    secondary: Vec<Secondary>,
    main: Vec<Face>,
}
fn validate() -> Result<serde_json::Value, String> {
    let f:Fixture=serde_json::from_reader(flate2::read::GzDecoder::new(include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/contact_initial_runtime_source.json.gz"
    ).as_slice())).map_err(|e|e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 26400
        || f.secondary.len() != 384
        || f.main.len() != 322
    {
        return Err("changed original TYPE7 initialization fixture".into());
    }
    let m = model::Model::original()?;
    let c = native::Contact::original(&m)?;
    let ids = c
        .secondary
        .iter()
        .map(|i| c.node_ids[*i])
        .collect::<std::collections::BTreeSet<_>>();
    let faces = c
        .main
        .iter()
        .map(|n| {
            let mut ids = n.map(|i| c.node_ids[i]);
            ids.sort();
            ids
        })
        .collect::<std::collections::BTreeSet<_>>();
    let mut expected_faces = std::collections::BTreeSet::new();
    let mut expected_ids = std::collections::BTreeSet::new();
    for n in f.secondary {
        if !expected_ids.insert(n.id) || n.stiffness != c.stiffness || n.gap != c.half_gap {
            return Err("TYPE7 secondary initialization differs from source".into());
        }
    }
    for n in f.main {
        let mut nodes = n.nodes;
        nodes.sort();
        if !expected_faces.insert(nodes) || n.stiffness != c.stiffness || n.gap != c.half_gap {
            return Err("TYPE7 main initialization differs from source".into());
        }
    }
    if expected_ids != ids || expected_faces != faces {
        return Err("incomplete original TYPE7 physical scope".into());
    }
    let p = c
        .node_ids
        .iter()
        .map(|id| m.nodes[id].position)
        .collect::<Vec<_>>();
    let a = c.evaluate(&p, &vec![[0.; 6]; 786], 0., 3e-7, 0.7)?;
    if a.active_pairs != 0
        || a.force.iter().flatten().any(|v| *v != 0.)
        || a.elastic_energy != 0.
        || a.normal_dissipation != 0.
        || a.friction_work != 0.
    {
        return Err("nonzero original virgin TYPE7 interaction".into());
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","secondary_nodes":ids.len(),"main_faces":faces.len(),
        "initial_candidates":a.candidates,"initial_active_pairs":a.active_pairs,"source_values_preserved":26400,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Processed native TYPE7 topology, half-gaps/stiffness and virgin geometric search. Complete coupled evolution/refinement and transient work remain outstanding."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_initial_contact_data_and_search_match_source() {
        validate().unwrap();
    }
}
