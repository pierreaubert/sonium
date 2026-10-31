//! Inspects node-to-solid admission on an actual original-mesh nodal window.

// Rust guideline compliant 2026-02-21
#[allow(dead_code)]
#[path = "../bin/support/type25_tetra_material.rs"]
mod tetra_material;

use sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected reference.json [start end]")?;
    let start: f64 = args
        .next()
        .map_or(Ok(0.1064), |s| s.parse())
        .map_err(|e| format!("invalid start: {e}"))?;
    let end: f64 = args
        .next()
        .map_or(Ok(0.1072), |s| s.parse())
        .map_err(|e| format!("invalid end: {e}"))?;
    if !start.is_finite() || !end.is_finite() || start < 0. || start > end {
        return Err("invalid inspection window".into());
    }
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let dt = reference["meta"]["dt"].as_f64().ok_or("missing dt")?;
    let mut assembly = tetra_material::TetraMaterialAssembly::original()?;
    let initial = assembly.position.clone();
    for sample in reference["samples"].as_array().ok_or("missing samples")? {
        let time = sample["time"].as_f64().ok_or("missing time")?;
        if !(start..=end).contains(&time) {
            continue;
        }
        for (&node, origin) in &initial {
            let values = &sample["nodes"][node.to_string()];
            let mut position = *origin;
            let mut velocity = [0.; 3];
            for (d, name) in ["DX", "DY", "DZ"].into_iter().enumerate() {
                position[d] += values[name].as_f64().ok_or("missing displacement")?;
            }
            for (d, name) in ["VX", "VY", "VZ"].into_iter().enumerate() {
                velocity[d] = values[name].as_f64().ok_or("missing velocity")?;
            }
            assembly.position.insert(node, position);
            assembly.velocity.insert(node, velocity);
        }
        assembly.refresh_contact_boundaries()?;
        let interface = &assembly.contact_interfaces[1];
        for segment in &interface.segments {
            if segment.stiffness <= 0.
                || !segment.nodes.contains(&31)
                || !segment.nodes.contains(&123)
            {
                continue;
            }
            let id = segment.global_segment;
            let query = tetra_material::RetainedQuery {
                interface_id: 2,
                secondary_node: 687,
                maximum_gap: 1e30,
                retained: SlidingCandidate {
                    global_segment: id,
                    local_segment: id,
                    subtriangle: 1,
                    distance_squared: 1e20,
                },
                previous_vertices: [None; 4],
            };
            let previous = assembly.previous_owner(query)?;
            let prepared = assembly.prepare_previous_owner(query)?;
            let mut sliding_query = query;
            sliding_query.previous_vertices = prepared.vertices;
            sliding_query.retained.distance_squared = prepared.distance_squared;
            let sliding = assembly.sliding_owners(&[sliding_query])?;
            let force = previous
                .candidate
                .map(|c| assembly.sample_solid(2, id, 687, c.projection.closest_coordinates, 1e30))
                .transpose()?;
            let new_impact = assembly.new_solid_impact(2, id, 687, 1e30, dt, false)?;
            println!(
                "{}",
                serde_json::json!({"time":time,"segment":id,
                "nodes":segment.nodes,"previous":format!("{previous:?}"),
                "vertices":interface.contact_vertex_ids(id-1)?,
                "preparation":format!("{prepared:?}"),"sliding":format!("{sliding:?}"),
                "force_geometry":format!("{force:?}"),"new":format!("{new_impact:?}")})
            );
        }
    }
    Ok(())
}
