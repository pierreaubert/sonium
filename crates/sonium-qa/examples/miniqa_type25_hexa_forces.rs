//! Export selected original HA8 face controls for independent force-source replay.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_contact.rs"]
#[expect(
    dead_code,
    reason = "Source replay does not exercise the full coupled topology API."
)]
mod contact;
#[path = "../bin/support/type25_hexa_forces.rs"]
mod forces;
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
#[expect(
    dead_code,
    reason = "This selected-pair diagnostic uses only mesh geometry and mass."
)]
mod model;

use sonium_fem::physics::solid::contact::{
    type25_normal::{CandidateHistory, ImpactKind, NormalHistory},
    type25_pair::{PairHistory, SecondaryHistory},
};
use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    let model = model::original()?;
    let mut records = Vec::new();
    for family in ["solid", "shell_front", "shell_reverse", "exposed_solid"] {
        for mode in ["closing", "opening", "new", "startup", "edge"] {
            let mut topology = contact::Topology::new(&model)?;
            let erased = if family == "exposed_solid" {
                model
                    .bricks
                    .iter()
                    .filter(|b| b.part == 2)
                    .map(|b| b.id)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let update = topology.erode(&erased, &model.positions)?;
            let index = topology
                .segments
                .iter()
                .position(|s| {
                    s.stiffness > 0.
                        && match family {
                            "solid" => matches!(s.face, contact::Face::Solid(_)),
                            "shell_front" => s.prepared.segment_type > 0,
                            "shell_reverse" => s.prepared.segment_type < 0,
                            _ => update.activated.contains(&s.id),
                        }
                })
                .ok_or("missing source-control face")?;
            let segment = &topology.segments[index];
            let secondary = if matches!(segment.face, contact::Face::Solid(_)) {
                *model
                    .fixed
                    .iter()
                    .next()
                    .ok_or("missing obstacle secondary")?
            } else {
                *model.free.iter().next().ok_or("missing solid secondary")?
            };
            let mut positions = model.positions.clone();
            let mut velocity: BTreeMap<_, _> =
                model.positions.keys().map(|&n| (n, [0.; 3])).collect();
            let coordinates = if mode == "edge" {
                [0.5, 0.5]
            } else {
                [0.21, 0.31]
            };
            let p = segment.nodes.map(|n| positions[&n]);
            let center: [f64; 3] =
                std::array::from_fn(|d| 0.25 * p.iter().map(|v| v[d]).sum::<f64>());
            let a: [f64; 3] = std::array::from_fn(|d| p[0][d] - center[d]);
            let b: [f64; 3] = std::array::from_fn(|d| p[1][d] - center[d]);
            let raw = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
            let normal = raw.map(|x| x / norm);
            let point = std::array::from_fn(|d| {
                (1. - coordinates[0] - coordinates[1]) * center[d]
                    + coordinates[0] * p[0][d]
                    + coordinates[1] * p[1][d]
                    + 0.12 * normal[d]
            });
            positions.insert(secondary, point);
            for (j, n) in segment.nodes.into_iter().enumerate() {
                velocity.insert(
                    n,
                    [0.01 * j as f64, 0.003 * (j + 1) as f64, -0.002 * j as f64],
                );
            }
            let speed = if mode == "opening" { 2. } else { -1. };
            velocity.insert(
                secondary,
                std::array::from_fn(|d| [0.3, -0.4, 0.2][d] + speed * normal[d]),
            );
            let selected = forces::Selected {
                secondary,
                segment: index + 1,
                subtriangle: 0,
                coordinates,
                maximum_gap: 1e30,
                impact: if mode == "new" {
                    ImpactKind::New
                } else {
                    ImpactKind::Existing
                },
            };
            let step = forces::Step {
                dt: 1e-4,
                velocity_dt: 7.5e-5,
                startup: mode == "startup",
            };
            let geometry = topology.refresh_geometry(&positions)?;
            let scene = forces::Scene {
                topology: &topology,
                geometry: &geometry,
                positions: &positions,
                velocity: &velocity,
                mass: &model.mass,
                slots: &[],
                pos_flat: &[],
                vel_flat: &[],
                mass_flat: &[],
            };
            let input = scene.pair_input(selected, step)?;
            let seed = PairHistory {
                normal: CandidateHistory {
                    previous: NormalHistory {
                        penetration: 0.15,
                        stiffness: 100.,
                    },
                    current: NormalHistory {
                        penetration: 0.03,
                        stiffness: 50.,
                    },
                    penetration_offset: 0.02,
                },
                previous_friction: [0.002, -0.003, 0.001],
                current_friction: [0.01, -0.02, 0.03],
                half_damping_force: 0.003,
            };
            let mut histories = BTreeMap::from([(secondary, SecondaryHistory::new(seed))]);
            let response = scene.forces(&[selected], step, &mut histories)?;
            let pair = response.pairs[0];
            let after = histories[&secondary].history();
            let f = &geometry.faces[index];
            let corners = f.vertices.map(|v| {
                if geometry.boundary.counts[v] > 0 {
                    Some(geometry.boundary.corners[v])
                } else {
                    None
                }
            });
            records.push(serde_json::json!({"label":format!("{family}_{mode}"),"erased":erased,
                "positions":positions,"velocity":velocity,"secondary_node":secondary,"segment":index+1,
                "subtriangle":0,"coordinates":coordinates,"startup":step.startup,"new_impact":mode=="new",
                "dt":step.dt,"velocity_dt":step.velocity_dt,
                "geometry":{"label":format!("{family}_{mode}"),"vertices":p,"secondary":point,
                    "subtriangle":0,"coordinates":coordinates,"nodal_gaps":topology.segments[index].gap.nodal,
                    "secondary_gap":topology.secondary_gaps[&secondary],"maximum_gap":1e30,
                    "shell":matches!(topology.segments[index].face,contact::Face::Shell(_)),
                    "neighbor":topology.neighbors[index][0].is_some(),
                    "bisector":geometry.edge_normals[index][0].map(f64::from),"shape":1,"corners":corners},
                "main_mass":input.main_mass,"secondary_mass":input.secondary_mass,
                "main_velocity":input.main_velocity,"secondary_velocity":input.secondary_velocity,
                "main_stiffness":topology.segments[index].stiffness,"secondary_stiffness":topology.secondary_stiffness[&secondary],
                "native_geometry":{"normal":input.normal,"weights":input.weights,"penetration":input.geometric_penetration},
                "native_pair":{"secondary_force":pair.secondary_force,"main_force":pair.main_force,
                    "elastic_energy":pair.elastic_energy,"normal_source_work":pair.normal_source_work,
                    "normal_dissipation_rate":pair.normal_dissipation_rate,"friction_source_work":pair.friction_source_work},
                "native_history":{"previous_penetration":after.normal.previous.penetration,
                    "previous_stiffness":after.normal.previous.stiffness,"current_penetration":after.normal.current.penetration,
                    "current_stiffness":after.normal.current.stiffness,"offset":after.normal.penetration_offset,
                    "current_friction":after.current_friction,"half_damping":after.half_damping_force}}));
        }
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"stage":"Selected-pair component controls; no transient owner/full-case claim","records":records})
    );
    Ok(())
}
