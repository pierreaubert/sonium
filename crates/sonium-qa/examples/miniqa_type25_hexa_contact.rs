//! Export original HA8 contact topology inputs for independent source replay.
//!
//! This diagnostic evaluates complete interfaces before and after scheduled
//! erosion. It does not stand in for full-duration transient qualification.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_contact.rs"]
#[expect(
    dead_code,
    reason = "Source replay uses geometry rather than the coupled material/contact API."
)]
mod contact;
#[path = "../bin/support/type25_ha8_frame.rs"]
#[expect(
    dead_code,
    reason = "Mesh initialization uses only the original frame constructor."
)]
mod frame;
#[path = "../bin/support/type25_ha8.rs"]
#[expect(
    dead_code,
    reason = "Mesh initialization uses only source geometry and quadrature."
)]
mod ha8;
#[path = "../bin/support/type25_hexa_model.rs"]
mod model;

use std::collections::BTreeMap;

fn snapshot(
    label: &str,
    topology: &mut contact::Topology,
    positions: &BTreeMap<usize, [f64; 3]>,
) -> Result<serde_json::Value, String> {
    let previous = topology.boundary_corners.clone();
    let geometry = topology.refresh_geometry(positions)?;
    Ok(serde_json::json!({"label":label,"positions":positions,
        "faces":topology.segments.iter().map(|s|s.nodes).collect::<Vec<_>>(),
        "solid":topology.segments.iter().map(|s|matches!(s.face,contact::Face::Solid(_))).collect::<Vec<_>>(),
        "internal":topology.vertex_marked,
        "neighbors":topology.neighbors.iter().map(|r|r.map(|n|n.map(|(j,_)|j))).collect::<Vec<_>>(),
        "neighbor_edges":topology.neighbors.iter().map(|r|r.map(|n|n.map(|(_,e)|e))).collect::<Vec<_>>(),
        "active":topology.segments.iter().map(|s|s.stiffness>0.).collect::<Vec<_>>(),
        "main_stiffness":topology.segments.iter().map(|s|s.stiffness).collect::<Vec<_>>(),
        "main_gaps":topology.segments.iter().map(|s|s.gap.nodal).collect::<Vec<_>>(),
        "secondary_stiffness":topology.secondary_stiffness,
        "secondary_gaps":topology.secondary_gaps,
        "vertices":geometry.faces.iter().map(|f|f.vertices).collect::<Vec<_>>(),
        "vertex_count":topology.vertices.count,
        "native_alternatives":topology.vertex_alternatives,
        "normals":geometry.faces.iter().map(|f|f.normals).collect::<Vec<_>>(),
        "free_edges":geometry.faces.iter().map(|f|f.free_edges).collect::<Vec<_>>(),
        "previous_corners":previous,
        "native_counts":geometry.boundary.counts,
        "native_corners":geometry.boundary.corners,
        "native_edges":geometry.boundary.edges,
        "native_final_edges":geometry.edge_normals}))
}

fn main() -> Result<(), String> {
    let model = model::original()?;
    let mut topology = contact::Topology::new(&model)?;
    let mut records = vec![snapshot("original", &mut topology, &model.positions)?];
    let warped = model
        .positions
        .iter()
        .map(|(&n, [x, y, z])| {
            (
                n,
                [
                    100000. + x + 0.0001 * y * z,
                    -100000. + 1.03 * y + 0.0003 * x * z,
                    z + 0.0002 * x * y + 0.1,
                ],
            )
        })
        .collect();
    records.push(snapshot("warped_large_offset", &mut topology, &warped)?);
    let middle: Vec<_> = model
        .bricks
        .iter()
        .filter(|b| b.part == 2)
        .map(|b| b.id)
        .collect();
    topology.erode(&middle, &warped)?;
    records.push(snapshot("eroded_middle_warped", &mut topology, &warped)?);
    let outer: Vec<_> = model
        .bricks
        .iter()
        .filter(|b| b.part != 2)
        .map(|b| b.id)
        .collect();
    topology.erode(&outer, &warped)?;
    records.push(snapshot("all_solids_removed", &mut topology, &warped)?);
    println!(
        "{}",
        serde_json::json!({"verified":false,
        "stage":"Complete original-interface topology/geometry source-replay inputs; no transient qualification",
            "scope":{"nodes":model.positions.len(),"bricks":model.bricks.len(),
                "rigid_bricks":model.bricks.iter().filter(|b|b.rigid).count(),
                "fixed_shells":model.shells.len(),"shell_area":model.shells.iter().map(|s|s.area).sum::<f64>(),
                "mass":model.mass.values().sum::<f64>(),"free_nodes":model.free.len(),
                "fixed_nodes":model.fixed.len(),"rigid_slaves":model.slaves.len(),
                "master":model.master,"rigid_mass":model.rigid_mass,"rigid_center":model.rigid_center},
            "records":records})
    );
    Ok(())
}
