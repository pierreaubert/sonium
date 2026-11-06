//! Compares freely evolved LAW58 nodes with complete original force checkpoints.
//!
//! Source observations only measure errors after independent native force epochs.

// Rust guideline compliant 2026-10-09
#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell operators share stateless kernels."
)]
#[expect(
    dead_code,
    reason = "The full model exposes additional independent diagnostics."
)]
#[path = "../bin/support/leak58_gas_mechanics.rs"]
mod native;

use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Deserialize)]
struct Node {
    position: [f64; 3],
    velocity: [f64; 3],
    mass: f64,
    force: [f64; 6],
    acceleration: Option<[f64; 6]>,
}
#[derive(Debug, Deserialize)]
struct Epoch {
    cycle: usize,
    time: f64,
    completed_dt: f64,
    dt: f64,
    nodes: BTreeMap<i64, Node>,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    case: String,
    commit: String,
    full_case_qualified: bool,
    source_response_drives_motion: bool,
    epochs: Vec<Epoch>,
}

fn compare(path: &Path, last_cycle: Option<usize>) -> Result<serde_json::Value, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut fixture: Fixture = if path.extension().is_some_and(|e| e == "gz") {
        serde_json::from_reader(flate2::read::GzDecoder::new(bytes.as_slice()))
            .map_err(|e| e.to_string())?
    } else {
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?
    };
    if fixture.case != "LOIS/LEAK_MAT/run2_LAW58_quads"
        || fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.source_response_drives_motion
        || !(3..=64).contains(&fixture.epochs.len())
        || fixture.epochs.first().is_none_or(|e| e.cycle != 0)
        || fixture.epochs.windows(2).any(|e| e[0].cycle >= e[1].cycle)
        || fixture
            .epochs
            .iter()
            .any(|e| e.cycle > 5000 || e.nodes.len() != 602)
    {
        return Err("complete original LAW58 checkpoint scope required".into());
    }
    let mut state = native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("decks/leak_mat_original/law58/RBPLI_0000.rad"),
        0.9_f32 as f64,
    )?;
    if let Some(last_cycle) = last_cycle {
        fixture.epochs.retain(|epoch| epoch.cycle <= last_cycle);
    }
    let last = fixture
        .epochs
        .last()
        .ok_or("missing original epochs")?
        .cycle;
    let mut reports = Vec::new();
    let mut pressure_snapshot_written = false;
    for cycle in 0..=last {
        if let Some(epoch) = fixture.epochs.iter().find(|e| e.cycle == cycle) {
            let pressure = state.pressure_loads()?;
            let gathered = state.mechanical_loads(&pressure)?;
            let dt = state.timestep_limit();
            let preview = state.nodal_epoch(&pressure, dt)?;
            let mut maxima = [0_f64; 3];
            let mut force_errors = Vec::new();
            let mut acceleration_errors = Vec::new();
            let mut motion_errors = Vec::new();
            for (&id, expected) in &epoch.nodes {
                let node = state
                    .mechanics
                    .nodes
                    .get(&id)
                    .ok_or("missing native physical node")?;
                maxima[2] = maxima[2].max((node.parameters.mass - expected.mass).abs());
                for axis in 0..3 {
                    for (kind, actual, target) in [
                        (0, node.state.position[axis], expected.position[axis]),
                        (1, node.state.velocity[axis], expected.velocity[axis]),
                    ] {
                        let error = (actual - target).abs() / (1. + target.abs());
                        maxima[kind] = maxima[kind].max(error);
                        motion_errors.push((error, id, kind, axis, actual, target));
                    }
                }
                let force = state.mechanics.contact_force(id, gathered[&id]);
                for axis in 0..6 {
                    force_errors.push((
                        (force[axis] - expected.force[axis]).abs(),
                        id,
                        axis,
                        force[axis],
                        expected.force[axis],
                    ));
                    if let Some(acceleration) = expected.acceleration {
                        let actual = preview[&id].acceleration[axis];
                        acceleration_errors.push((
                            (actual - acceleration[axis]).abs(),
                            id,
                            axis,
                            actual,
                            acceleration[axis],
                        ));
                    }
                }
            }
            force_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            acceleration_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            motion_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            let effective_pressure = state.gas.state.pressure + state.gas.state.viscous_pressure
                - state.gas.configuration().external_pressure;
            let pressure_projection = if effective_pressure.abs() > 1e-30 {
                let (mut numerator, mut denominator) = (0., 0.);
                for &(_, id, axis, actual, expected) in &force_errors {
                    if axis < 3 {
                        let unit = pressure.forces[&id][axis] / effective_pressure;
                        numerator += unit * (actual - expected);
                        denominator += unit * unit;
                    }
                }
                let delta = numerator / denominator;
                let residual = force_errors
                    .iter()
                    .filter(|e| e.2 < 3)
                    .map(|&(_, id, axis, actual, expected)| {
                        (actual
                            - expected
                            - delta * pressure.forces[&id][axis] / effective_pressure)
                            .abs()
                    })
                    .fold(0_f64, f64::max);
                Some(serde_json::json!({"pressure_shaped_error":delta,"maximum_residual":residual}))
            } else {
                None
            };
            let pressure_faces = if !pressure_snapshot_written && force_errors[0].0 > 0. {
                pressure_snapshot_written = true;
                Some(
                    pressure
                        .faces
                        .iter()
                        .map(|(&id, face)| {
                            (
                                id,
                                serde_json::json!({"normal":face.normal,"force":face.force}),
                            )
                        })
                        .collect::<BTreeMap<_, _>>(),
                )
            } else {
                None
            };
            let load_components: Vec<_> = force_errors.iter().take(10)
                .filter(|row| row.0 > 0.)
                .map(|row| row.1)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .map(|id| serde_json::json!({"node":id,"mechanical_seed":gathered[&id],
                    "shell_resistance":state.mechanics.shell_loads.nodes[&id].force,
                    "pressure":pressure.forces[&id],
                    "type7_contributions":state.mechanics.face_loads.as_ref().and_then(|r|r.contributions.get(&id)),
                    "type11_contributions":state.mechanics.edge_loads.as_ref().and_then(|r|r.contributions.get(&id))}))
                .collect();
            let assembled_stiffness: BTreeMap<_, _> = state
                .mechanics
                .nodes
                .keys()
                .map(|&id| (id, state.mechanics.nodal_stiffness(id)))
                .collect();
            reports.push(serde_json::json!({"assembled_stiffness":assembled_stiffness,"pressure_faces":pressure_faces,"load_components":load_components,"cycle":cycle,"native_time":state.mechanics.time,
                "source_time":epoch.time,"native_completed_dt":state.mechanics.previous_dt,
                "source_completed_dt":epoch.completed_dt,"native_next_dt":dt,"source_next_dt":epoch.dt,
                "timestep_candidates":{"gas":state.gas_timestep,"mechanical":state.mechanics.timestep_limit(),
                    "shell":state.mechanics.shell_loads.minimum_dt,
                    "minimum_shell":state.mechanics.shell_loads.limits.iter().min_by(|a,b|a.1.dt.total_cmp(&b.1.dt)).map(|(&id,limit)|(id,limit.dt)),
                    "type7":state.mechanics.face_loads.as_ref().map(|r|r.kinematic_dt),
                    "type11":state.mechanics.edge_loads.as_ref().map(|r|r.kinematic_dt)},
                "maximum_scaled_position_error":maxima[0],"maximum_scaled_velocity_error":maxima[1],
                "maximum_absolute_mass_error":maxima[2],"worst_forces":&force_errors[..force_errors.len().min(10)],
                "worst_accelerations":&acceleration_errors[..acceleration_errors.len().min(10)],
                "worst_motion":&motion_errors[..motion_errors.len().min(10)],
                "pressure_projection":pressure_projection,
                "gas":{"pressure":state.gas.state.pressure,"viscous_pressure":state.gas.state.viscous_pressure,"mass":state.gas.state.mass,
                    "temperature":state.gas.state.temperature,"gamma":state.gas.state.gamma,
                    "working_volume":state.gas.working_volume(),"surface_density":state.surface_density}}));
        }
        if cycle < last {
            let dt = state.timestep_limit();
            state.advance_original_porous(dt)?;
        }
    }
    Ok(
        serde_json::json!({"case":fixture.case,"full_case_qualified":false,
        "physical_work_certified":false,"source_response_drives_motion":false,
        "scope":"Freely evolved full original LAW58 mesh;source data only measures state errors.",
        "epochs":reports}),
    )
}

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("goldens/miniqa-refined/LOIS/LEAK_MAT/law58_nodal_runtime_source_v1.json.gz")
        },
        Into::into,
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&compare(&path, None)?).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn original_law58_force_epochs_through_cycle3000_match_exactly() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/LOIS/LEAK_MAT/law58_nodal_runtime_source_v1.json.gz");
        let report = super::compare(&path, None).unwrap();
        let epochs = report["epochs"].as_array().unwrap();
        assert_eq!(epochs.len(), 23);
        for epoch in epochs {
            for field in [
                "maximum_scaled_position_error",
                "maximum_scaled_velocity_error",
                "maximum_absolute_mass_error",
            ] {
                assert_eq!(epoch[field], 0., "cycle{} {field}", epoch["cycle"]);
            }
            for field in ["worst_forces", "worst_accelerations"] {
                assert_eq!(epoch[field][0][0], 0., "cycle{} {field}", epoch["cycle"]);
            }
            for (actual, expected) in [
                ("native_time", "source_time"),
                ("native_completed_dt", "source_completed_dt"),
                ("native_next_dt", "source_next_dt"),
            ] {
                assert_eq!(
                    epoch[actual], epoch[expected],
                    "cycle{} {actual}",
                    epoch["cycle"]
                );
            }
        }
    }
}
