//! Replays external kinematics to isolate original TYPE25 force assembly errors.
//!
//! This diagnostic prescribes every node from the external trace; it is not
//! an independent native trajectory and cannot establish transient parity.

// Rust guideline compliant 2026-02-21
#[allow(dead_code)]
#[path = "../bin/support/type25_tetra_material.rs"]
mod tetra_material;

use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("expected reference.json")?;
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let dt = reference["meta"]["dt"].as_f64().ok_or("missing dt")?;
    let samples = reference["samples"].as_array().ok_or("missing samples")?;
    let mut assembly = tetra_material::TetraMaterialAssembly::original()?;
    let mut state = assembly.initialize_original_contact_state()?;
    let initial = assembly.position.clone();
    let queries: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .flat_map(|interface| {
            interface
                .secondary
                .keys()
                .map(|&secondary_node| tetra_material::ContactCycleQuery {
                    interface_id: interface.id,
                    secondary_node,
                    maximum_gap: 1e30,
                })
        })
        .collect();
    let mut friction_work = 0.;
    let mut damping_work = 0.;
    for (index, pair) in samples.windows(2).enumerate().skip(1) {
        let time = pair[0]["time"].as_f64().ok_or("missing time")?;
        let next_time = pair[1]["time"].as_f64().ok_or("missing next time")?;
        if (time - index as f64 * dt).abs() > 1e-12 || (next_time - time - dt).abs() > 1e-12 {
            return Err("nonuniform replay history".into());
        }
        for (&node, origin) in &initial {
            let values = &pair[0]["nodes"][node.to_string()];
            let mut position = *origin;
            let mut velocity = [0.; 3];
            for (d, field) in ["DX", "DY", "DZ"].into_iter().enumerate() {
                position[d] += values[field].as_f64().ok_or("missing displacement")?;
            }
            for (d, field) in ["VX", "VY", "VZ"].into_iter().enumerate() {
                velocity[d] = values[field].as_f64().ok_or("missing velocity")?;
            }
            assembly.position.insert(node, position);
            assembly.velocity.insert(node, velocity);
        }
        // The actual reference has no contact before 0.0944. Begin search
        // earlier so the first impact and every subsequent rollover execute.
        let contact = if time >= 0.094 - 1e-12 {
            Some(assembly.contact_cycle(
                &queries,
                tetra_material::ContactStep {
                    dt,
                    velocity_dt: dt,
                    startup: false,
                },
                dt,
                &mut state,
            )?)
        } else {
            if pair[0]["global_values"][10]
                .as_f64()
                .ok_or("missing energy")?
                .abs()
                > 1e-15
            {
                return Err("contact precedes diagnostic search window".into());
            }
            None
        };
        let material_forces = assembly.assemble(dt, time)?;
        let Some(contact) = contact else { continue };
        friction_work += contact.forces.friction_source_work;
        damping_work += contact.forces.normal_source_work;
        let mut force_comparison = BTreeMap::new();
        let mut max_force_error = 0_f64;
        for (&node, &mass) in &assembly.mass {
            if assembly.prescribed_translation.slaves.contains(&node)
                || mass == 0.
                || assembly.fixed_shells.nodal_mass.contains_key(&node)
            {
                continue;
            }
            let mut expected = [0.; 3];
            let mut computed = material_forces.get(&node).copied().unwrap_or([0.; 3]);
            let contact_force = contact.forces.nodal.get(&node).copied().unwrap_or([0.; 3]);
            for (d, field) in ["VX", "VY", "VZ"].into_iter().enumerate() {
                let next = pair[1]["nodes"][node.to_string()][field]
                    .as_f64()
                    .ok_or("missing next velocity")?;
                expected[d] = mass * (next - assembly.velocity[&node][d]) / dt;
                computed[d] += contact_force[d];
                max_force_error = max_force_error.max((computed[d] - expected[d]).abs());
            }
            force_comparison.insert(
                node.to_string(),
                serde_json::json!({
                    "native": computed, "external": expected, "contact": contact_force,
                }),
            );
        }
        let owners: Vec<_> = contact
            .selected
            .iter()
            .enumerate()
            .map(|(index, selected)| {
                let s = selected.sample;
                let history = state.histories[&(s.interface_id, s.secondary_node)].history();
                let interface = assembly
                    .contact_interfaces
                    .iter()
                    .find(|interface| interface.id == s.interface_id)
                    .unwrap();
                let segment = &interface.segments[s.global_segment - 1];
                serde_json::json!({
                    "interface": s.interface_id, "secondary": s.secondary_node,
                    "segment": s.global_segment, "subtriangle": s.subtriangle,
                    "coordinates": s.projected_coordinates,
                    "impact": format!("{:?}", selected.impact),
                    "penetration": history.normal.current.penetration,
                    "stiffness": history.normal.current.stiffness,
                    "offset": history.normal.penetration_offset,
                    "friction": history.current_friction,
                    "main_nodes": segment.nodes,
                    "secondary_force": contact.forces.pairs[index].secondary_force,
                    "main_force": contact.forces.pairs[index].main_force,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "verified": false, "time": time, "max_force_error": max_force_error,
                "forces": force_comparison, "owners": owners,
                "contact_elastic_energy": contact.forces.elastic_energy,
            "contact_friction_work": friction_work,
            "contact_damping_work": damping_work,
            "external_contact_elastic_energy": pair[0]["global_values"][12],
            "external_contact_friction_work": pair[0]["global_values"][13],
            "external_contact_damping_work": pair[0]["global_values"][14],
                "internal_work": assembly.states.iter().map(|s| s.internal_work).sum::<f64>(),
                "external_internal_work": pair[0]["global_values"][0],
                "external_contact_energy": pair[0]["global_values"][10],
            })
        );
    }
    Ok(())
}
