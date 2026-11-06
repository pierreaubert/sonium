//! Original gas A/B porosity and mechanics with source-processed contact policy.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell diagnostics share the stateless viscosity helper."
)]

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_contact_work.rs"]
mod contact_work;
#[path = "../bin/support/leak_gas_work.rs"]
mod gas_work;
#[path = "../bin/support/leak_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "Shared source-validated kernels expose additional operator diagnostics."
)]
#[path = "../bin/support/leak58_gas_mechanics.rs"]
mod native;
#[path = "../bin/support/leak_pressure_work.rs"]
mod pressure_work;
#[path = "../bin/support/leak_shell_work.rs"]
mod shell_work;
#[path = "../bin/support/leak58_nodal_work.rs"]
mod work;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
};
fn model(factor: f64) -> Result<native::Coupled, String> {
    native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("decks/leak_mat_original/law58/RBPLI_0000.rad"),
        factor,
    )
}
fn observation(state: &native::Coupled, maximum_dt: f64) -> Result<serde_json::Value, String> {
    let geometry = state.pressure_loads()?;
    let (flow, area) = state.original_porous_flow()?;
    let mut kinetic_translation = 0.;
    let mut kinetic_rotation = 0.;
    let mut momentum = [0.; 3];
    let mut mass = 0.;
    for n in state.mechanics.nodes.values() {
        mass += n.parameters.mass;
        for (axis, total) in momentum.iter_mut().enumerate() {
            kinetic_translation +=
                0.5 * n.parameters.mass * n.state.velocity[axis] * n.state.velocity[axis];
            kinetic_rotation +=
                0.5 * n.parameters.inertia * n.state.angular[axis] * n.state.angular[axis];
            *total += n.parameters.mass * n.state.velocity[axis];
        }
    }
    let edge_energy = state
        .mechanics
        .edge_loads
        .as_ref()
        .map_or(0., |r| r.elastic_energy);
    if [mass, kinetic_translation, kinetic_rotation]
        .iter()
        .chain(momentum.iter())
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite native history observation".into());
    }
    let face_energy = state
        .mechanics
        .face_loads
        .as_ref()
        .map_or(0., |r| r.elastic_energy);
    Ok(
        serde_json::json!({"time":state.mechanics.time,"previous_dt":state.mechanics.previous_dt,"mass":mass,"momentum":momentum,"kinetic_translation":kinetic_translation,"kinetic_rotation":kinetic_rotation,"gas_mass":state.gas.state.mass,"gas_pressure":state.gas.state.pressure,"gas_viscous_pressure":state.gas.state.viscous_pressure,"gas_temperature":state.gas.state.temperature,"volume":geometry.volume,"area":geometry.area,"porous_open_area":area[0]+area[1],"exit_velocity":flow.velocity,"outflow_mass_rate":flow.mass_rate,"outflow_nominal_energy_rate":flow.nominal_energy_rate,"outflow_mass_by_species":flow.mass_by_species,"outflow_enthalpy_by_species":flow.energy_by_species,"gas_injected_mass":state.gas.state.law_levels.iter().sum::<f64>(),"injection_enthalpy":state.gas.state.injection_enthalpy,"gas_reported_work":state.gas.state.reported_work,"gas_pressure_work":state.gas.state.pressure_work,"initial_shell_energy":state.mechanics.initial_shell_energy,"material_caller_work":state.mechanics.shell_loads.material_caller_work,"hourglass_work":state.mechanics.shell_loads.hourglass_work,"type7_energy":face_energy,"type11_energy":edge_energy,"contact_energy":face_energy+edge_energy,"type7_pairs":state.mechanics.face_loads.as_ref().map_or(0,|r|r.active_pairs),"type11_pairs":state.mechanics.edge_loads.as_ref().map_or(0,|r|r.active_pairs),"wall_reported_work":state.mechanics.wall_reported_work,"wall_kinetic_loss":state.mechanics.wall_kinetic_loss,"wall_impulse":state.mechanics.wall_impulse,"consumed_outlet_mass":state.consumed_outlet_mass,"consumed_species_enthalpy":state.consumed_outlet_enthalpy,"vent_mass":state.vent_mass,"vent_nominal_enthalpy":state.vent_nominal_enthalpy,"full_case_qualified":false,"physical_work_certified":false,"original_histories":history::observe(state, maximum_dt.min(state.timestep_limit()))?}),
    )
}
fn write_observation(
    writer: &mut BufWriter<std::fs::File>,
    state: &native::Coupled,
    maximum_dt: f64,
) -> Result<(), String> {
    serde_json::to_writer(&mut *writer, &observation(state, maximum_dt)?)
        .map_err(|e| e.to_string())?;
    writer
        .write_all(b"\n")
        .and_then(|_| writer.flush())
        .map_err(|e| e.to_string())
}
fn validate(
    end: f64,
    maximum_dt: f64,
    history: Option<&Path>,
    audit_work: bool,
    factor: f64,
    output_interval: f64,
) -> Result<serde_json::Value, String> {
    if !maximum_dt.is_finite() || maximum_dt <= 0. {
        return Err("maximum timestep must be finite and positive".into());
    }
    if !end.is_finite() || end <= 0. || end > 40. {
        return Err("diagnostic end must lie in (0,40]".into());
    }
    if !output_interval.is_finite() || output_interval < 0. {
        return Err(
            "output interval must be finite and nonnegative;zero records every epoch".into(),
        );
    }
    let mut state = model(factor)?;
    if audit_work {
        state.mechanics.enable_shell_work_audit();
    }
    let mut writer = history
        .map(|p| {
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(p)
                .map(BufWriter::new)
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    if let Some(writer) = &mut writer {
        write_observation(writer, &state, maximum_dt)?;
    }
    let mut next_observation = output_interval;
    let initial_mass = state.gas.state.mass;
    let mut worst: f64 = 0.;
    let mut expected_enthalpy = 0.;
    let mut wall_projections = 0;
    let mut steps = 0;
    let mut maximum_edge_pairs = 0;
    let mut edge_pair_updates = 0;
    let mut maximum_face_pairs = 0;
    let mut face_pair_updates = 0;
    let mut nodal_work = audit_work.then(work::Ledger::default);
    let mut gas_work = audit_work.then(gas_work::Ledger::default);
    let mut pressure_work = audit_work.then(pressure_work::Ledger::default);
    let mut contact_work = audit_work.then(contact_work::Ledger::default);
    let mut shell_work = audit_work.then(shell_work::Ledger::default);
    while state.mechanics.time < end {
        let dt = maximum_dt
            .min(state.timestep_limit())
            .min(end - state.mechanics.time);
        let pending_work = nodal_work
            .map(|ledger| ledger.advance(&state, dt))
            .transpose()?;
        let contact_before = audit_work
            .then(|| contact_work::Snapshot::capture(&state))
            .transpose()?;
        let shell_before = audit_work.then(|| shell_work::Snapshot::capture(&state));
        let gas_before = audit_work.then(|| gas_work::Snapshot::capture(&state));
        let pressure_before = audit_work
            .then(|| pressure_work::Snapshot::capture(&state))
            .transpose()?;
        let (mechanics, flow) = state.advance_original_porous(dt)?;
        if let Some(before) = gas_before {
            gas_work = gas_work
                .map(|ledger| ledger.advance(before, &state, flow.energy_by_species, dt))
                .transpose()?;
        }
        if let Some(before) = pressure_before {
            pressure_work = pressure_work
                .map(|ledger| ledger.advance(before, &state))
                .transpose()?;
        }
        if let Some(before) = contact_before {
            contact_work = contact_work
                .map(|ledger| ledger.advance(before, &state))
                .transpose()?;
        }
        if let Some(before) = shell_before {
            shell_work = shell_work
                .map(|ledger| ledger.advance(before, &state))
                .transpose()?;
        }
        nodal_work = pending_work;
        steps += 1;
        let pairs = state
            .mechanics
            .edge_loads
            .as_ref()
            .map_or(0, |e| e.active_pairs);
        maximum_edge_pairs = maximum_edge_pairs.max(pairs);
        edge_pair_updates += pairs;
        let face_pairs = state
            .mechanics
            .face_loads
            .as_ref()
            .map_or(0, |r| r.active_pairs);
        maximum_face_pairs = maximum_face_pairs.max(face_pairs);
        face_pair_updates += face_pairs;
        if output_interval == 0.
            || state.mechanics.time + 1e-12 >= next_observation
            || state.mechanics.time >= end
        {
            if let Some(writer) = &mut writer {
                write_observation(writer, &state, maximum_dt)?;
            }
            while output_interval > 0. && next_observation <= state.mechanics.time + 1e-12 {
                next_observation += output_interval;
            }
        }
        wall_projections += mechanics
            .nodes
            .values()
            .filter(|n| n.wall.projected)
            .count();
        expected_enthalpy += flow.energy_by_species.iter().sum::<f64>() * dt;
        let inlet = state.gas.state.law_levels.iter().sum::<f64>();
        worst = worst
            .max((initial_mass + inlet - state.consumed_outlet_mass - state.gas.state.mass).abs());
    }
    let geometry = state.pressure_loads()?;
    let (flow, area) = state.original_porous_flow()?;
    if worst > 1e-14
        || state.consumed_outlet_mass <= 0.
        || state.consumed_outlet_enthalpy <= 0.
        || expected_enthalpy != state.consumed_outlet_enthalpy
        || wall_projections == 0
    {
        return Err("porous gas/mechanical mass or enthalpy history failed".into());
    }
    let mut summary = serde_json::json!({"wall_projections":wall_projections,"wall_impulse":state.mechanics.wall_impulse,"wall_reported_work":state.mechanics.wall_reported_work,"wall_kinetic_loss":state.mechanics.wall_kinetic_loss,"nodes":602,"shells":612,"steps":steps,"output_interval":output_interval,"every_force_epoch":output_interval==0.,"maximum_dt":maximum_dt,"maximum_face_pairs":maximum_face_pairs,"face_pair_updates":face_pair_updates,"maximum_edge_pairs":maximum_edge_pairs,"edge_pair_updates":edge_pair_updates,"end":state.mechanics.time,"final_gas_mass":state.gas.state.mass,"final_pressure":state.gas.state.pressure,"final_volume":geometry.volume,"porous_open_area":area[0]+area[1],"porous_mass_rate":flow.mass_rate,"consumed_outlet_mass":state.consumed_outlet_mass,"consumed_species_enthalpy":state.consumed_outlet_enthalpy,"vent_mass":state.vent_mass,"vent_nominal_enthalpy":state.vent_nominal_enthalpy,"worst_absolute_mass_balance_defect":worst,"full_case_qualified":false,"physical_work_certified":false,"scope":"Original LC*AC permeability,INTBAG=0 full area,full six-bucket A/B flow and computed-pressure mechanical coupling;original TYPE7/TYPE11/wall forces enabled;complete native/source convergence and physical-work qualification remain incomplete"});
    summary["pressure_work"] = serde_json::to_value(pressure_work).map_err(|e| e.to_string())?;
    summary["contact_work"] = serde_json::to_value(contact_work).map_err(|e| e.to_string())?;
    summary["shell_work"] = serde_json::to_value(shell_work).map_err(|e| e.to_string())?;
    summary["gas_work"] = serde_json::to_value(gas_work).map_err(|e| e.to_string())?;
    summary["nodal_work"] = serde_json::to_value(nodal_work).map_err(|e| e.to_string())?;
    summary["timestep_factor"] = serde_json::json!(factor);
    summary["nodal_work_components"] =
        serde_json::json!(["pressure", "shell", "type7", "type11", "support", "wall"]);
    Ok(summary)
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let end = args
        .next()
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.1);
    let maximum_dt = args
        .next()
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.0005);
    let history = args.next().map(std::path::PathBuf::from);
    let audit_work = args
        .next()
        .map(|v| v.parse::<bool>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(false);
    let factor = args
        .next()
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.9_f32 as f64);
    let output_interval = args
        .next()
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.01);
    if args.next().is_some() {
        return Err(
            "usage: miniqa_leak58_porous_mechanics [end [maximum_dt [new_history.jsonl [audit_work [timestep_factor [output_interval]]]]]]".into(),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&validate(
            end,
            maximum_dt,
            history.as_deref(),
            audit_work,
            factor,
            output_interval
        )?)
        .map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: original porous gas and TYPE7/TYPE11/wall mechanics;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn wall_impulse_accounts_for_projection_energy_without_drift_work() {
        let mut state = super::model(0.9_f32 as f64).unwrap();
        let wall = state.mechanics.wall.as_ref().unwrap();
        let id = *wall.candidates.iter().next().unwrap();
        let normal = wall.normal;
        let point = wall.point;
        let node = state.mechanics.nodes.get_mut(&id).unwrap();
        node.state.position = std::array::from_fn(|i| point[i] - 0.01 * normal[i]);
        node.state.velocity = normal.map(|v| -3. * v);
        let expected_loss = 0.5 * node.parameters.mass * 9.;
        let ledger = super::work::Ledger::default()
            .advance(&state, 0.0001)
            .unwrap();
        assert!((ledger.kick_work[5] + expected_loss).abs() < 1e-14);
        assert_eq!(ledger.drift_work[5], 0.);
        assert!(ledger.worst_local_kinetic_defect < 1e-14);
        assert!(ledger.worst_local_impulse_defect < 1e-14);
        assert_eq!(
            state.mechanics.nodes[&id].state.velocity,
            normal.map(|v| -3. * v)
        );
    }

    #[test]
    fn original_law58_gas_contact_and_shells_advance_together() {
        let r = super::validate(0.01, 0.0005, None, true, 0.9_f32 as f64, 0.01).unwrap();
        assert_eq!(r["full_case_qualified"], false);
        assert_eq!(r["gas_work"]["steps"], r["steps"]);
        assert!(
            r["gas_work"]["worst_scaled_component_closure"]
                .as_f64()
                .unwrap()
                < 1e-10
        );
        let work = &r["nodal_work"];
        assert_eq!(work["steps"], r["steps"]);
        assert!(work["worst_local_kinetic_defect"].as_f64().unwrap() < 1e-14);
        assert!(work["worst_local_impulse_defect"].as_f64().unwrap() < 1e-14);
    }

    #[test]
    fn complete_global_startup_limit_matches_original_engine_and_growth_bound() {
        let mut state = super::model(0.9_f32 as f64).unwrap();
        // Original PIN33 END40 engine, unmodified adaptive controls; its
        // seven-digit TIME STEP history at zero is0.01272613.
        assert!(
            (state.timestep_limit() - 0.01272613).abs() < 5.1e-9,
            "{}",
            state.timestep_limit()
        );
        state.mechanics.previous_dt = 0.0001;
        assert_eq!(state.timestep_limit(), (1.1_f32 as f64) * 0.0001);
        let refined = super::model(0.45).unwrap();
        assert!(refined.timestep_limit() < 0.007);
    }
}
