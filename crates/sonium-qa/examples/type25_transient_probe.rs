//! Short original-mesh TYPE25 transient diagnostic; not a parity gate.

// Rust guideline compliant 2026-02-21
#[allow(dead_code)]
#[path = "../bin/support/type25_tetra_material.rs"]
mod tetra_material;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let steps: usize = args
        .get(1)
        .map_or(Ok(16), |v| v.parse())
        .map_err(|e| format!("steps: {e}"))?;
    let dt: f64 = args
        .get(2)
        .map_or(Ok(1e-5), |v| v.parse())
        .map_err(|e| format!("dt: {e}"))?;
    let mut simulation = tetra_material::OriginalTetraTransient::new()?;
    let initial_positions = simulation.assembly.position.clone();
    for cycle in 0..steps {
        let output = simulation.step(dt)?;
        println!(
            "{}",
            serde_json::json!({
                "cycle": cycle + 1, "time": simulation.time,
            "force_time": output.force_time,
            "force_time_kinetic": output.force_time_kinetic,
            "force_time_external_work": output.force_time_external_work,
            "force_time_contact_elastic_energy": output.contact.forces.elastic_energy,
            "force_time_contact_friction_work": output.contact_friction_work,
            "force_time_contact_damping_work": output.contact_damping_work,
            "elements": ([162usize,163,165,168].into_iter().map(|id| {
                let state = simulation.assembly.material_state(id).expect("original tetrahedron");
                (id.to_string(), serde_json::json!({"stress": state.stress, "BULK": state.bulk_pressure}))
            }).collect::<std::collections::BTreeMap<_,_>>()),
            "nodes": ([13usize, 14, 170].into_iter().map(|node| {
                let position = simulation.assembly.position[&node];
                let velocity = simulation.assembly.velocity[&node];
                (node.to_string(), serde_json::json!({
                    "DX": position[0]-initial_positions[&node][0],
                    "DY": position[1]-initial_positions[&node][1],
                    "DZ": position[2]-initial_positions[&node][2],
                    "VX": velocity[0], "VY": velocity[1], "VZ": velocity[2],
                }))
            }).collect::<std::collections::BTreeMap<_, _>>()),
                "kinetic": output.motion.kinetic_after,
                "internal_work": output.internal_work,
            "max_plastic_strain": simulation.assembly.states.iter().map(|s| s.plastic_strain).fold(0_f64, f64::max),
            "failed_material_elements": simulation.assembly.states.iter().filter(|s| s.failure.activity() == 0.).count(),
                "constraint_work_increment": output.motion.constraint_work,
                "contacts": output.contact.selected.len(),
                "retired_secondaries": simulation.contact.shooting_secondaries.len(),
                "free_node_max_speed": simulation.assembly.velocity.iter()
                    .filter(|(node, _)| simulation.assembly.solid_contact_stiffness.contains_key(node)
                        && !simulation.assembly.prescribed_translation.slaves.contains(node))
                    .map(|(_, v)| v.iter().map(|x| x*x).sum::<f64>().sqrt())
                    .fold(0_f64, f64::max),
                "verified": false,
            })
        );
    }
    Ok(())
}
