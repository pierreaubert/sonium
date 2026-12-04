//! Compares freely evolved LAW19 nodes with original startup and contact checkpoints.
//!
//! Source states are read only for diagnostics after each native force epoch.
//! They never initialize nodes, choose timesteps, or drive the native trajectory.

// Rust guideline compliant 2026-10-09
#![expect(
    clippy::duplicate_mod,
    reason = "Independent diagnostics share stateless shell helpers."
)]
#[expect(
    dead_code,
    reason = "The coupled model exposes additional physics diagnostics."
)]
#[path = "../bin/support/leak_gas_mechanics.rs"]
mod native;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Deserialize)]
struct Node {
    position: [f64; 3],
    velocity: [f64; 3],
    mass: f64,
    #[serde(default)]
    force: Option<[f64; 6]>,
    #[serde(default)]
    acceleration: Option<[f64; 6]>,
}
#[derive(Debug, Deserialize)]
struct Epoch {
    cycle: usize,
    time: f64,
    completed_dt: f64,
    nodes: BTreeMap<i64, Node>,
    #[serde(default)]
    pairs: Option<Vec<(i64, usize)>>,
    #[serde(default)]
    dt: Option<f64>,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    epochs: Vec<Epoch>,
}

fn validate(input: Option<&str>) -> Result<serde_json::Value, String> {
    let fixture: Fixture = if let Some(path) = input {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        if path.ends_with(".gz") {
            serde_json::from_reader(flate2::read::GzDecoder::new(data.as_slice()))
                .map_err(|e| e.to_string())?
        } else {
            serde_json::from_slice(&data).map_err(|e| e.to_string())?
        }
    } else {
        serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/type7_assembly_source.json.gz")
                .as_slice(),
        ))
        .map_err(|e| e.to_string())?
    };
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || if input.is_some() {
            !(3..=64).contains(&fixture.epochs.len())
                || fixture.epochs.first().is_none_or(|e| e.cycle != 0)
        } else {
            fixture.epochs.len() != 3
        }
        || fixture.epochs.iter().any(|e| e.cycle > 5000)
        || fixture.epochs.windows(2).any(|e| e[0].cycle >= e[1].cycle)
        || fixture.epochs.iter().any(|e| e.nodes.len() != 602)
    {
        return Err("incomplete original first-contact checkpoint scope".into());
    }
    let mut state = native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        0.9_f32 as f64,
    )?;
    let initial = native::mechanics::assembly::initial::initialize(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
    )?;
    let reference_local: BTreeMap<_, _> = initial
        .elements
        .iter()
        .filter_map(|(&id, element)| match element.geometry {
            native::mechanics::assembly::initial::ReferenceGeometry::Quad(geometry) => {
                Some((id, geometry.local[1..].to_vec()))
            }
            _ => None,
        })
        .collect();
    let end_cycle = fixture
        .epochs
        .iter()
        .map(|e| e.cycle)
        .max()
        .ok_or("missing source epochs")?;
    let mut reports = Vec::new();
    for cycle in 0..=end_cycle {
        if let Some(epoch) = fixture.epochs.iter().find(|e| e.cycle == cycle) {
            let mut maxima = [0_f64; 3];
            let mut errors = Vec::new();
            let dt = state.timestep_limit();
            let pressure = state.pressure_loads()?;
            let gas = state.gas.state;
            let (outflow, _) = state.original_porous_flow()?;
            let preview = state.nodal_epoch(&pressure, dt)?;
            let gathered = state.mechanical_loads(&pressure)?;
            let mut skyline_errors = Vec::new();
            let mut force_errors = Vec::new();
            let mut acceleration_errors = Vec::new();
            for (&id, expected) in &epoch.nodes {
                let node = state
                    .mechanics
                    .nodes
                    .get(&id)
                    .ok_or("missing native physical checkpoint node")?;
                maxima[2] = maxima[2].max((node.parameters.mass - expected.mass).abs());
                for axis in 0..3 {
                    for (kind, actual, target) in [
                        (0, node.state.position[axis], expected.position[axis]),
                        (1, node.state.velocity[axis], expected.velocity[axis]),
                    ] {
                        let scaled = (actual - target).abs() / (1. + target.abs());
                        maxima[kind] = maxima[kind].max(scaled);
                        errors.push((scaled, id, kind, axis, actual, target));
                    }
                }
                if let Some(expected_force) = expected.force {
                    for axis in 0..6 {
                        let value = state.mechanics.contact_force(id, gathered[&id])[axis];
                        skyline_errors.push((
                            (value - expected_force[axis]).abs(),
                            id,
                            axis,
                            value,
                            expected_force[axis],
                        ));
                        force_errors.push((
                            (value - expected_force[axis]).abs(),
                            id,
                            axis,
                            value,
                            expected_force[axis],
                        ));
                    }
                }
                if let Some(expected_acceleration) = expected.acceleration {
                    for axis in 0..6 {
                        let value = preview[&id].acceleration[axis];
                        acceleration_errors.push((
                            (value - expected_acceleration[axis]).abs(),
                            id,
                            axis,
                            value,
                            expected_acceleration[axis],
                        ));
                    }
                }
            }
            errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            force_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            skyline_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            acceleration_errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            let effective_pressure = state.gas.state.pressure + state.gas.state.viscous_pressure
                - state.gas.configuration().external_pressure;
            let pressure_fit = if effective_pressure.abs() > 1e-30 && !force_errors.is_empty() {
                let (mut numerator, mut denominator) = (0., 0.);
                for &(_, id, axis, actual, target) in &force_errors {
                    if axis < 3 {
                        let unit = pressure.forces[&id][axis] / effective_pressure;
                        numerator += (actual - target) * unit;
                        denominator += unit * unit;
                    }
                }
                let delta = numerator / denominator;
                let residual = force_errors
                    .iter()
                    .filter(|v| v.2 < 3)
                    .map(|&(_, id, axis, a, b)| {
                        (a - b - delta * pressure.forces[&id][axis] / effective_pressure).abs()
                    })
                    .fold(0_f64, f64::max);
                Some(
                    serde_json::json!({"pressure_shaped_force_difference":delta,"maximum_remaining_force_error":residual}),
                )
            } else {
                None
            };
            let quad_reference = (cycle <= 2).then(|| {
                state
                    .mechanics
                    .quad_material_states()
                    .into_iter()
                    .map(|(id, state)| (id, state.reference_stress))
                    .collect::<BTreeMap<_, _>>()
            });
            reports.push(serde_json::json!({"cycle":cycle,"native_time":state.mechanics.time,
                "source_time":epoch.time,"native_completed_dt":state.mechanics.previous_dt,
                "source_completed_dt":epoch.completed_dt,"maximum_scaled_position_error":maxima[0],
                "maximum_scaled_velocity_error":maxima[1],"maximum_absolute_mass_error":maxima[2],
                "source_pairs":epoch.pairs.as_ref().map(|p| p.len()),"native_pairs":state.mechanics.face_loads.as_ref().map_or(0,|v| v.active_pairs),
                "pressure":state.gas.state.pressure,"native_next_dt":dt,"source_next_dt":epoch.dt,
                "gas":{"temperature":gas.temperature,"mass":gas.mass,"gamma":gas.gamma,
                    "rnm":gas.rnm,"viscous_pressure":gas.viscous_pressure,
                    "initial_mass":gas.initial_mass,"stored":gas.stored,"law_levels":gas.law_levels,
                    "working_volume":state.gas.working_volume(),"area":pressure.area,
                    "surface_density":state.surface_density,"viscosity":state.gas.configuration().viscosity,
                    "timestep":state.gas_timestep,"out_mass_rate":outflow.mass_by_species,
                    "out_energy_rate":outflow.energy_by_species},
                "pressure_force_projection":pressure_fit,
                "quad_reference_stress":quad_reference,
                "worst_components":&errors[..errors.len().min(10)],
                "worst_skyline_forces":&skyline_errors[..skyline_errors.len().min(10)],
                "worst_forces":&force_errors[..force_errors.len().min(10)],
                "worst_accelerations":&acceleration_errors[..acceleration_errors.len().min(10)]}));
        }
        if cycle < end_cycle {
            let dt = state.timestep_limit();
            state.advance_original_porous(dt)?;
        }
    }
    Ok(serde_json::json!({"case":"LOIS/LEAK_MAT/run2_LAW19_quads",
        "full_case_qualified":false,"physical_work_certified":false,"source_response_drives_motion":false,
        "scope":"Freely evolved original adaptive native state against complete602-node source checkpoints;diagnostic only",
        "quad_directions":initial.elements.iter().map(|(&id,e)| (id,e.direction)).collect::<BTreeMap<_,_>>(),"quad_reference_local":reference_local,"epochs":reports}))
}

fn main() -> Result<(), String> {
    let input = std::env::args().nth(1);
    let report = validate(input.as_deref())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_three_original_force_epochs_are_exact_without_source_feedback() {
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_startup_source_v1.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let mut state = native::Coupled::new(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
            0.9_f32 as f64,
        )
        .unwrap();
        for cycle in 0..=2 {
            let epoch = &source["epochs"][cycle];
            assert_eq!(epoch["cycle"].as_u64(), Some(cycle as u64));
            assert_eq!(state.mechanics.time, epoch["time"].as_f64().unwrap());
            let pressure = state.pressure_loads().unwrap();
            let gathered = state.mechanical_loads(&pressure).unwrap();
            let nodes = epoch["nodes"].as_object().unwrap();
            assert_eq!(nodes.len(), 602);
            for (id, expected) in nodes {
                let id: i64 = id.parse().unwrap();
                let node = &state.mechanics.nodes[&id];
                for axis in 0..3 {
                    assert_eq!(
                        node.state.position[axis],
                        expected["position"][axis].as_f64().unwrap(),
                        "cycle {cycle}, node {id}, position {axis}"
                    );
                    assert_eq!(
                        node.state.velocity[axis],
                        expected["velocity"][axis].as_f64().unwrap(),
                        "cycle {cycle}, node {id}, velocity {axis}"
                    );
                }
                for axis in 0..6 {
                    let force = state.mechanics.contact_force(id, gathered[&id])[axis];
                    assert_eq!(
                        force,
                        expected["force"][axis].as_f64().unwrap(),
                        "cycle {cycle}, node {id}, force {axis}"
                    );
                }
            }
            if cycle < 2 {
                let dt = state.timestep_limit();
                state.advance_original_porous(dt).unwrap();
            }
        }
    }

    #[test]
    fn startup_material_reference_matches_all_original_quads() {
        let mut state = native::Coupled::new(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
            0.9_f32 as f64,
        )
        .unwrap();
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/quad_startup/controls.json.gz")
                .as_slice(),
        ))
        .unwrap();
        for cycle in 0..=2 {
            let states = state.mechanics.quad_material_states();
            let mut count = 0;
            for row in source["records"].as_array().unwrap() {
                if row[0].as_f64() != Some(1.) || row[2].as_f64() != Some(cycle as f64) {
                    continue;
                }
                let id = row[1].as_f64().unwrap() as i64;
                for axis in 0..3 {
                    let actual = states[&id].reference_stress[axis];
                    let expected = row[29 + axis].as_f64().unwrap();
                    assert_eq!(actual, expected, "cycle {cycle}, element {id}, axis {axis}");
                }
                count += 1;
            }
            assert_eq!(count, 588);
            if cycle < 2 {
                let dt = state.timestep_limit();
                state.advance_original_porous(dt).unwrap();
            }
        }
    }

    #[test]
    fn freely_evolved_runtime_matches_all_original_nodes_through_cycle_3000() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_runtime_source_v1.json.gz"
        );
        let report = validate(Some(path)).unwrap();
        let epochs = report["epochs"].as_array().unwrap();
        assert_eq!(epochs.len(), 23);
        for epoch in epochs {
            assert_eq!(epoch["maximum_scaled_position_error"].as_f64(), Some(0.));
            assert_eq!(epoch["maximum_scaled_velocity_error"].as_f64(), Some(0.));
            assert_eq!(epoch["maximum_absolute_mass_error"].as_f64(), Some(0.));
            assert_eq!(epoch["native_time"], epoch["source_time"]);
            assert_eq!(epoch["native_completed_dt"], epoch["source_completed_dt"]);
            assert_eq!(epoch["native_next_dt"], epoch["source_next_dt"]);
            for error in epoch["worst_accelerations"].as_array().unwrap() {
                assert_eq!(
                    error[0].as_f64(),
                    Some(0.),
                    "cycle{}: {error}",
                    epoch["cycle"]
                );
            }
            for error in epoch["worst_forces"].as_array().unwrap() {
                assert_eq!(
                    error[0].as_f64(),
                    Some(0.),
                    "cycle{}: {error}",
                    epoch["cycle"]
                );
            }
        }
    }

    #[test]
    fn freely_evolved_first_contact_matches_all_original_nodes() {
        // This fails if runtime six-bin geometry initializes the starter gas:
        // the resulting initial outflow error amplifies through first contact.
        let report = validate(None).unwrap();
        for epoch in report["epochs"].as_array().unwrap() {
            assert_eq!(epoch["maximum_scaled_position_error"].as_f64(), Some(0.));
            assert_eq!(epoch["maximum_scaled_velocity_error"].as_f64(), Some(0.));
            assert_eq!(epoch["maximum_absolute_mass_error"].as_f64(), Some(0.));
            assert_eq!(epoch["native_pairs"], epoch["source_pairs"]);
        }
    }
}
