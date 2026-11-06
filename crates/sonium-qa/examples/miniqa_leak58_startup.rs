//! Diagnose independently integrated LAW58 startup against observation-only source epochs.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_type7_runtime_fixture.rs"]
mod contact_fixture;
#[path = "../bin/support/leak58_gas_mechanics.rs"]
mod native;

use flate2::read::GzDecoder;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

fn contact_epochs(mut model: native::Coupled, path: &Path) -> Result<Value, String> {
    let mut source = BTreeMap::<usize, Vec<Vec<f64>>>::new();
    for row in contact_fixture::read(path)? {
        source.entry(row[0] as usize).or_default().push(row);
    }
    let end = *source.last_key_value().ok_or("empty contact trace")?.0;
    let mut result = Vec::new();
    for cycle in 0..=end {
        if let Some(rows) = source.get(&cycle) {
            let faces = model
                .mechanics
                .face_contact
                .as_ref()
                .ok_or("missing contact")?;
            let loads = model.mechanics.face_loads.as_ref().ok_or("missing loads")?;
            let source_pairs: BTreeSet<_> = rows
                .iter()
                .map(|r| {
                    (
                        r[3] as i64,
                        std::array::from_fn::<_, 4, _>(|i| r[4 + i] as i64),
                    )
                })
                .collect();
            let native_pairs: BTreeSet<_> = loads
                .pairs
                .iter()
                .map(|&(id, face)| (id, faces.faces[face].nodes))
                .collect();
            let mut position_error: f64 = 0.;
            let mut velocity_error: f64 = 0.;
            for r in rows {
                for slot in 0..5 {
                    let (id, offset, v_offset) = if slot == 4 {
                        (r[3] as i64, 48, 63)
                    } else {
                        (r[4 + slot] as i64, 36 + 3 * slot, 51 + 3 * slot)
                    };
                    let node = &model.mechanics.nodes[&id];
                    for d in 0..3 {
                        position_error =
                            position_error.max((node.state.position[d] - r[offset + d]).abs());
                        velocity_error =
                            velocity_error.max((node.state.velocity[d] - r[v_offset + d]).abs());
                    }
                }
            }
            let mut all_node_dt = (f64::INFINITY, 0, false);
            for (&id, node) in &model.mechanics.nodes {
                let stiffness = model.mechanics.shell_loads.nodes[&id].translation_stiffness
                    + model
                        .mechanics
                        .face_loads
                        .as_ref()
                        .map_or(0., |r| r.nodes[&id].stiffness)
                    + model
                        .mechanics
                        .edge_loads
                        .as_ref()
                        .map_or(0., |r| r.nodes[&id].stiffness);
                if stiffness > 0. {
                    let dt = (0.9_f32 as f64) * (2. * node.parameters.mass / stiffness).sqrt();
                    if dt < all_node_dt.0 {
                        all_node_dt = (dt, id, node.parameters.translation_fixed);
                    }
                }
            }
            result.push(json!({"cycle":cycle,"native_time":model.mechanics.time,"source_time":rows[0][1],"native_completed_dt":model.mechanics.previous_dt,"source_completed_dt":rows[0][2],"native_next_dt":model.timestep_limit(),"all_node_dt":all_node_dt,"winner_stiffness":[model.mechanics.shell_loads.nodes[&all_node_dt.1].translation_stiffness,model.mechanics.face_loads.as_ref().unwrap().nodes[&all_node_dt.1].stiffness,model.mechanics.edge_loads.as_ref().unwrap().nodes[&all_node_dt.1].stiffness],"mechanical_next_dt":model.mechanics.timestep_limit(),"face_kinematic_dt":loads.kinematic_dt,"native_pairs":native_pairs.len(),"source_pairs":source_pairs.len(),"missing_pairs":source_pairs.difference(&native_pairs).collect::<Vec<_>>(),"extra_pairs":native_pairs.difference(&source_pairs).collect::<Vec<_>>(),"position_error":position_error,"velocity_error":velocity_error}));
        }
        if cycle < end {
            model.advance_original_porous(model.timestep_limit())?;
        }
    }
    Ok(json!(result))
}

fn main() -> Result<(), String> {
    let fixture = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_adaptive_quad_runtime.json.gz"
    ));
    let observed: Value = serde_json::from_reader(GzDecoder::new(
        File::open(fixture).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    let inputs: Value = serde_json::from_str(include_str!(
        "../../sonium-fem/tests/fixtures/fabric58_reference_inputs.json"
    ))
    .map_err(|e| e.to_string())?;
    let topology: BTreeMap<_, _> = inputs["quads"]
        .as_array()
        .ok_or("missing topology")?
        .iter()
        .map(|q| (q["element"].as_u64().unwrap(), q))
        .collect();
    let deck = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/decks/leak_mat_original/run2_LAW58_quads/RBPLI_0000.rad"
    ));
    let mut model = native::Coupled::new(deck, 0.9_f32 as f64)?;
    let mut epochs = Vec::new();
    for cycle in 0..6 {
        let mut position_error: f64 = 0.;
        let mut velocity_error: f64 = 0.;
        let mut angular_error: f64 = 0.;
        let mut worst_node = 0;
        for c in observed["controls"].as_array().ok_or("missing controls")? {
            let q = topology[&c["element"].as_u64().ok_or("invalid element")?];
            let s = &c["steps"][cycle];
            for corner in 0..4 {
                let id = q["nodes"][corner].as_i64().ok_or("invalid node")?;
                let n = model
                    .mechanics
                    .nodes
                    .get(&id)
                    .ok_or("missing native node")?;
                for axis in 0..3 {
                    let expected = s["corners"][corner][axis]
                        .as_f64()
                        .ok_or("invalid source position")?;
                    let error = (n.state.position[axis] - expected).abs();
                    if error > position_error {
                        position_error = error;
                        worst_node = id;
                    }
                    velocity_error = velocity_error.max(
                        (n.state.velocity[axis]
                            - s["velocity"][corner][axis]
                                .as_f64()
                                .ok_or("invalid source velocity")?)
                        .abs(),
                    );
                    angular_error = angular_error.max(
                        (n.state.angular[axis]
                            - s["angular"][corner][axis]
                                .as_f64()
                                .ok_or("invalid source rotation")?)
                        .abs(),
                    );
                }
            }
        }
        let source_time = observed["controls"][0]["steps"][cycle]["time"]
            .as_f64()
            .ok_or("invalid source time")?;
        epochs.push(json!({"cycle":cycle,"native_time":model.mechanics.time,"source_time":source_time,"position_error":position_error,"velocity_error":velocity_error,"angular_error":angular_error,"worst_node":worst_node,"next_dt":model.timestep_limit()}));
        if cycle < 5 {
            model.advance_original_porous(model.timestep_limit())?;
        }
    }
    let contact = std::env::args_os()
        .nth(1)
        .map(|p| contact_epochs(native::Coupled::new(deck, 0.9_f32 as f64)?, Path::new(&p)))
        .transpose()?;
    println!("{}", serde_json::to_string_pretty(&json!({"epochs":epochs,"contact_epochs":contact,"full_case_qualified":false,"scope":"Native initialization and own adaptive timestep; source nodal observations used only for diagnostics."})).map_err(|e| e.to_string())?);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn independent_contact_startup_preserves_pairs_and_the_source_timestep_bound() {
        let deck = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/decks/leak_mat_original/run2_LAW58_quads/RBPLI_0000.rad"
        ));
        let result = super::contact_epochs(
            super::native::Coupled::new(deck, 0.9_f32 as f64).unwrap(),
            super::contact_fixture::default_path(),
        )
        .unwrap();
        for epoch in result.as_array().unwrap() {
            assert!(epoch["missing_pairs"].as_array().unwrap().is_empty());
            assert!(epoch["extra_pairs"].as_array().unwrap().is_empty());
            assert!(epoch["position_error"].as_f64().unwrap() < 1e-6);
            assert!(
                (epoch["native_time"].as_f64().unwrap() - epoch["source_time"].as_f64().unwrap())
                    .abs()
                    < 1e-8
            );
        }
        // Independent DTNODA/MVOLUDT source observation at cycle100, not a
        // recomputation from the native pair tangent or nodal stiffness.
        let source_path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_global_timestep_runtime.json.gz"
        ));
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(source_path).unwrap(),
        ))
        .unwrap();
        assert_eq!(source["commit"], "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(source["volume_rows"].as_array().unwrap().len(), 3332);
        let expected = &source["volume_rows"][100];
        let next = result[0]["native_next_dt"].as_f64().unwrap();
        assert!((next - expected[1].as_f64().unwrap()).abs() < 1e-8);
        assert!(
            (result[0]["all_node_dt"][0].as_f64().unwrap() - expected[0].as_f64().unwrap()).abs()
                < 1e-8
        );
    }
}
