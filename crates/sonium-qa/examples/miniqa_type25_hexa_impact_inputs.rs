//! Capture original-caller impact inputs at saved independent/source mesh states.
#![expect(
    dead_code,
    reason = "Input capture omits the independent transient and force-history APIs."
)]

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_assembly.rs"]
mod assembly;
#[path = "../bin/support/type25_hexa_contact.rs"]
mod contact;
#[path = "../bin/support/type25_ha8_failure.rs"]
mod failure;
#[path = "../bin/support/type25_hexa_forces.rs"]
mod forces;
#[path = "../bin/support/type25_ha8_frame.rs"]
mod frame;
#[path = "../bin/support/type25_ha8.rs"]
mod ha8;
#[path = "../bin/support/type25_ha8_material.rs"]
mod material;
#[path = "../bin/support/type25_hexa_model.rs"]
mod model;
#[path = "../bin/support/type25_hexa_search.rs"]
mod search;
#[path = "../bin/support/type25_hexa_stage.rs"]
mod stage;

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::contact::{
    type25_intersection::{ShellSweep, solid_intersection},
    type25_quad_impact::{ImpactBoundary, new_quadrilateral_impact},
    type25_quad_projection::QuadAdmissionInput,
    type25_selection::{ImpactSide, select_impact_side},
};
use std::{collections::BTreeMap, fs};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 2 {
        return Err("usage: miniqa_type25_hexa_impact_inputs SHARED_EDGE_STATES_JSON".into());
    }
    let raw = fs::read(&args[1]).map_err(|e| e.to_string())?;
    let data: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    if data["source_meta"]["normal_termination"] != true
        || data["source_meta"]["original_sha256"]
            != "6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335"
        || data["source_meta"]["executables"]["engine"]
            != "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
    {
        return Err("unverified original state fixture".into());
    }
    let dt = data["source_meta"]["dt"]
        .as_f64()
        .ok_or("missing source interval")?;
    let mut records = Vec::new();
    for state in data["states"].as_array().ok_or("missing mesh states")? {
        let mut model = model::original()?;
        let input = state["nodes"].as_object().ok_or("missing state nodes")?;
        if input.len() != model.positions.len() {
            return Err("incomplete original mesh state".into());
        }
        let mut velocity = BTreeMap::new();
        for (&node, position) in &mut model.positions {
            let values = &input[&node.to_string()];
            let read = |name: &str| {
                values[name]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or("missing/nonfinite state field")
            };
            *position = [read("X")?, read("Y")?, read("Z")?];
            velocity.insert(node, [read("VX")?, read("VY")?, read("VZ")?]);
        }
        let mut topology = contact::Topology::new(&model)?;
        let geometry = topology.refresh_geometry(&model.positions)?;
        let scene = forces::Scene {
            topology: &topology,
            geometry: &geometry,
            positions: &model.positions,
            velocity: &velocity,
            mass: &model.mass,
            slots: &[],
            pos_flat: &[],
            vel_flat: &[],
            mass_flat: &[],
        };
        for segment_id in [415, 417] {
            let index = segment_id - 1;
            let segment = &topology.segments[index];
            if !matches!(segment.face, contact::Face::Solid(_)) || segment.stiffness <= 0. {
                return Err("shared-edge diagnostic requires active original solid faces".into());
            }
            let vertices = segment.nodes.map(|n| model.positions[&n]);
            let point = model.positions[&585];
            let intersection = solid_intersection(
                ShellSweep {
                    current: vertices,
                    previous: std::array::from_fn(|j| {
                        std::array::from_fn(|d| {
                            vertices[j][d] - dt * velocity[&segment.nodes[j]][d]
                        })
                    }),
                    current_point: point,
                    previous_point: std::array::from_fn(|d| point[d] - dt * velocity[&585][d]),
                    triangle: false,
                },
                false,
            )?;
            let face = &geometry.faces[index];
            let boundary = ImpactBoundary {
                neighbors: topology.neighbors[index].map(|n| n.is_some()),
                normals: geometry.edge_normals[index].map(|n| n.map(f64::from)),
                corners: face.vertices.map(|v| {
                    (geometry.boundary.counts[v] != 0).then_some(geometry.boundary.corners[v])
                }),
            };
            let blank = ImpactBoundary {
                neighbors: [false; 4],
                normals: [[0.; 3]; 4],
                corners: [None; 4],
            };
            let input = QuadAdmissionInput {
                vertices,
                point,
                nodal_gaps: segment.gap.nodal,
                secondary_gap: topology.secondary_gaps[&585],
                maximum_gap: 1e30,
                minimum_radius: 0.,
                gap_increment: 0.,
                shell: false,
                positive_stiffness: true,
                negative_contact_status: false,
                intersections: [intersection.intersects, false],
            };
            let impact = new_quadrilateral_impact(input, [boundary, blank], intersection.repeated)?;
            let side = impact.admission.subtriangles[0].map(|i| ImpactSide {
                local_segment: segment_id,
                subtriangle: (i + 1) as u8,
                penetration: impact.penetration[0],
                coordinates: impact.admission.projection.triangles[i].closest_coordinates,
                far: impact.far[0],
            });
            let selected = select_impact_side(side, None)?;
            // Compare the captured inputs with the production scene constructor.
            let ordinary = scene.new_impact(
                search::Query {
                    secondary: 585,
                    maximum_gap: 1e30,
                    previous_dt: dt,
                    negative_contact_status: false,
                },
                segment_id,
            )?;
            if ordinary != selected {
                return Err("captured impact inputs differ from production caller".into());
            }
            let boundary_value = |b: ImpactBoundary| serde_json::json!({"neighbors":b.neighbors,"normals":b.normals,"corners":b.corners});
            records.push(serde_json::json!({"state_kind":state["state_kind"],"cycle":state["cycle"],"segment":segment_id,
                "vertices":vertices,"point":point,"nodal_gaps":input.nodal_gaps,"secondary_gap":input.secondary_gap,
                "maximum_gap":input.maximum_gap,"minimum_radius":0.,"gap_increment":0.,"shell":false,
                "positive_stiffness":true,"negative_contact_status":false,"intersections":input.intersections,
                "repeated_intersection":intersection.repeated,"boundaries":[boundary_value(boundary),boundary_value(blank)],
                "native_subtriangles":impact.admission.subtriangles,"native_penetration":impact.penetration,"native_far":impact.far}));
        }
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"full_case_qualified":false,
        "scope":"Original caller impact inputs at saved mesh states; no independent motion qualification",
        "input_sha256":format!("{:x}",Sha256::digest(&raw)),"records":records})
    );
    Ok(())
}
