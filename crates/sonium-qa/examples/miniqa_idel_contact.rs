//! Original IDEL two-interface initialization and independent contact search.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_contact.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Controls {
    commit: String,
    full_case_qualified: bool,
    records: Vec<Vec<f64>>,
    node_identity: String,
}
fn validate() -> Result<serde_json::Value, String> {
    let s = native::State::original()?;
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/contact_controls_source.json.gz");
    let f: Controls =
        serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.records.len() != 164
        || !f
            .node_identity
            .starts_with("Original physical deck node IDs")
    {
        return Err("original IDEL contact evidence scope changed".into());
    }
    let mut worst = 0_f64;
    for r in &f.records {
        let nodes = [r[8] as usize, r[9] as usize, r[10] as usize, r[11] as usize];
        let face = s
            .interfaces
            .iter()
            .find(|i| i.id == r[2] as usize)
            .ok_or("missing original interface")?
            .faces
            .iter()
            .find(|f| f.nodes == nodes)
            .ok_or_else(|| format!("original processed face orientation missing {nodes:?}"))?;
        let error = (face.stiffness - r[18]).abs() / r[18].abs().max(1.);
        worst = worst.max(error);
        if error > 3e-12 {
            return Err(format!(
                "IDEL face{} penalty native{},source{},error{}",
                face.id, face.stiffness, r[18], error
            ));
        }
    }
    // Before the first force, original free plate motion is analytical.
    // The observed constant timestep is an operator-control input here, not
    // a native timestep/controller result or a full coupled trajectory.
    let dt = f
        .records
        .iter()
        .find(|r| r[0] == 0. && r[1] == 8. && r[2] == 2.)
        .ok_or("missing first original contact")?[4];
    let mut expected = std::collections::BTreeSet::new();
    for r in f.records.iter().filter(|r| r[0] == 0. && r[1] == 8.) {
        let nodes = [r[8] as usize, r[9] as usize, r[10] as usize, r[11] as usize];
        let face = s
            .interfaces
            .iter()
            .find(|i| i.id == r[2] as usize)
            .ok_or("missing first interface")?
            .faces
            .iter()
            .find(|f| f.nodes == nodes)
            .ok_or("missing first face")?;
        expected.insert((r[2] as usize, face.id, r[7] as usize));
    }
    let velocity = s
        .model
        .nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                [n.velocity[0], n.velocity[1], n.velocity[2], 0., 0., 0.],
            )
        })
        .collect();
    for cycle in 0..=8 {
        let position = s
            .model
            .nodes
            .iter()
            .map(|(&id, n)| {
                let mut p = n.position;
                if s.model.plate.secondary.contains(&id) || id == s.model.plate.master {
                    p[0] += 1000. * cycle as f64 * dt;
                }
                (id, p)
            })
            .collect();
        let r = s.evaluate(&position, &velocity, dt)?;
        if cycle < 8 && !r.pairs.is_empty() {
            return Err(format!(
                "premature original contact at{cycle}:{:?}",
                r.pairs
            ));
        }
        if cycle == 8 && r.pairs != expected {
            return Err(format!(
                "first-contact search mismatch: native{:?},source{:?}",
                r.pairs, expected
            ));
        }
    }
    let position = s
        .model
        .nodes
        .iter()
        .map(|(&id, n)| (id, n.position))
        .collect();
    let velocity = s
        .model
        .nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                [n.velocity[0], n.velocity[1], n.velocity[2], 0., 0., 0.],
            )
        })
        .collect();
    let r = s.evaluate(&position, &velocity, 0.)?;
    if !r.pairs.is_empty() || !s.inactive.is_empty() {
        return Err("unexpected original IDEL initial penetration".into());
    }
    Ok(
        serde_json::json!({"interfaces":s.interfaces.len(),"main_faces":s.interfaces.iter().map(|i|i.faces.len()).sum::<usize>(),"secondary_groups":s.interfaces.iter().map(|i|i.secondaries.len()).collect::<Vec<_>>(),"initial_pairs":r.pairs.len(),"initially_inactive_nodes":s.inactive.len(),"actual_source_penalty_controls":164,"first_contact_cycle":8,"first_contact_pairs":expected.len(),"worst_scaled_penalty_error":worst,"full_case_qualified":false,"physical_work_certified":false}),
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
    #[test]
    fn original_interface_groups_faces_penalties_and_initial_search_match() {
        super::validate().unwrap();
    }
}
