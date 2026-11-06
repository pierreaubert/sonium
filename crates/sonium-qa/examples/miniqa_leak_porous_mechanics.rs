//! Original gas A/B porosity and mechanics with source-processed contact policy.
//!
//! An optional zero output interval records every completed force epoch.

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
#[path = "../bin/support/leak_gas_mechanics.rs"]
mod native;
#[path = "../bin/support/leak_pressure_work.rs"]
mod pressure_work;
#[path = "../bin/support/leak_shell_work.rs"]
mod shell_work;
#[path = "../bin/support/leak58_nodal_work.rs"]
mod work;
#[cfg(test)]
use sonium_fem::physics::fluid::airbag::FabricContact;
#[cfg(test)]
use std::collections::BTreeMap;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
};
fn model() -> Result<native::Coupled, String> {
    native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        0.9_f32 as f64,
    )
}
#[cfg(test)]
fn coverage(state: &native::Coupled, fraction: f64) -> BTreeMap<i64, f64> {
    state
        .mechanics
        .shell_loads
        .limits
        .keys()
        .map(|&id| (id, fraction))
        .collect()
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
    output_interval: f64,
    audit_work: bool,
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
    let mut state = model()?;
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
    let output_interval = args
        .next()
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(0.01);
    let audit_work = args
        .next()
        .map(|v| v.parse::<bool>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(false);
    if args.next().is_some() {
        return Err(
            "usage: miniqa_leak_porous_mechanics [end [maximum_dt [new_history.jsonl [output_interval [audit_work]]]]]".into(),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&validate(
            end,
            maximum_dt,
            history.as_deref(),
            output_interval,
            audit_work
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
    use super::*;
    #[test]
    fn independent_nodal_work_preserves_motion_through_first_contact() {
        let mut audited = validate(1.4, 1., None, 0., true).unwrap();
        let mut plain = validate(1.4, 1., None, 0., false).unwrap();
        assert!(audited["maximum_face_pairs"].as_u64().unwrap() > 0);
        assert!(audited["maximum_edge_pairs"].as_u64().unwrap() > 0);
        assert_eq!(audited["nodal_work"]["steps"], audited["steps"]);
        assert!(
            audited["nodal_work"]["worst_local_kinetic_defect"]
                .as_f64()
                .unwrap()
                < 1e-12
        );
        assert!(
            audited["nodal_work"]["worst_local_impulse_defect"]
                .as_f64()
                .unwrap()
                < 1e-12
        );
        assert_eq!(audited["gas_work"]["steps"], audited["steps"]);
        assert!(
            audited["gas_work"]["worst_scaled_component_closure"]
                .as_f64()
                .unwrap()
                < 1e-10
        );
        assert_eq!(plain["gas_work"], serde_json::Value::Null);
        assert_eq!(audited["pressure_work"]["steps"], audited["steps"]);
        assert_eq!(plain["pressure_work"], serde_json::Value::Null);
        assert_eq!(audited["contact_work"]["steps"], audited["steps"]);
        assert_eq!(plain["contact_work"], serde_json::Value::Null);
        assert_eq!(audited["shell_work"]["steps"], audited["steps"]);
        assert_eq!(plain["shell_work"], serde_json::Value::Null);
        audited.as_object_mut().unwrap().remove("shell_work");
        plain.as_object_mut().unwrap().remove("shell_work");
        audited.as_object_mut().unwrap().remove("contact_work");
        plain.as_object_mut().unwrap().remove("contact_work");
        audited.as_object_mut().unwrap().remove("pressure_work");
        plain.as_object_mut().unwrap().remove("pressure_work");
        audited.as_object_mut().unwrap().remove("gas_work");
        plain.as_object_mut().unwrap().remove("gas_work");
        audited.as_object_mut().unwrap().remove("nodal_work");
        plain.as_object_mut().unwrap().remove("nodal_work");
        assert_eq!(audited, plain);
    }
    #[test]
    fn centered_globals_are_independent_of_the_next_interval_without_wall_projection() {
        let mut state = model().unwrap();
        for _ in 0..20 {
            state.advance_original_porous(0.0005).unwrap();
        }
        state.mechanics.wall = None;
        let before = format!("{state:?}");
        let coarse = history::observe(&state, 0.0005).unwrap();
        let fine = history::observe(&state, 0.00025).unwrap();
        assert!(coarse["KINETIC ENERGY"] > 0.);
        for name in [
            "KINETIC ENERGY",
            "ROTATION ENERGY",
            "X-MOMENTUM",
            "Y-MOMENTUM",
            "Z-MOMENTUM",
        ] {
            assert!((coarse[name] - fine[name]).abs() < 1e-14 * coarse[name].abs().max(1.));
        }
        let raw: f64 = state
            .mechanics
            .nodes
            .values()
            .map(|n| 0.5 * n.parameters.mass * n.state.velocity.iter().map(|v| v * v).sum::<f64>())
            .sum();
        assert!((coarse["KINETIC ENERGY"] - raw).abs() > 1e-14);
        assert_eq!(format!("{state:?}"), before);
    }
    #[test]
    fn original_history_coverage_and_initial_energy_are_complete_and_observation_is_read_only() {
        let mut state = model().unwrap();
        let before = format!("{state:?}");
        let observed = history::observe(&state, 0.0005).unwrap();
        assert_eq!(observed.len(), 36);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json");
        let original: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
        let names: std::collections::BTreeSet<_> = original["channels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
            .cloned()
            .collect();
        assert_eq!(
            observed
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            names
        );
        assert!((observed["INTERNAL ENERGY"] - 4.470748992290622).abs() < 1e-13);
        assert_eq!(observed["KINETIC ENERGY"], 0.);
        assert_eq!(observed["NO NAME"], observed["INTERNAL ENERGY"]);
        assert_eq!(format!("{state:?}"), before);
        let pressure = state.pressure_loads().unwrap();
        let preview = state
            .mechanics
            .nodal_epoch(&pressure.forces, 0.0005)
            .unwrap();
        state.advance_original_porous(0.0005).unwrap();
        for (id, response) in preview {
            assert_eq!(state.mechanics.nodes[&id].state, response.state);
        }
    }
    #[test]
    fn history_samples_are_monotone_finite_and_never_overwrite_prior_evidence() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sonium-leak-profile-{}-{stamp}.jsonl",
            std::process::id()
        ));
        let report = validate(0.02, 0.0005, Some(&path), 0.01, false).unwrap();
        assert_eq!(report["full_case_qualified"], false);
        let text = std::fs::read_to_string(&path).unwrap();
        let records: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(records.len() >= 3);
        assert!(
            records
                .windows(2)
                .all(|w| w[1]["time"].as_f64().unwrap() > w[0]["time"].as_f64().unwrap())
        );
        assert_eq!(records.last().unwrap()["time"], 0.02);
        for row in &records {
            for key in ["time", "gas_mass", "volume", "contact_energy"] {
                assert!(row[key].as_f64().unwrap().is_finite());
            }
        }
        assert!(validate(0.02, 0.0005, Some(&path), 0.01, false).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn original_porous_gas_and_mechanics_close_mass_and_enthalpy_histories() {
        validate(0.1, 0.0005, None, 0.01, false).unwrap();
    }
    #[test]
    fn conditional_contact_mode_blocks_area_while_original_ignores_coverage() {
        let state = model().unwrap();
        let blocked = coverage(&state, 1.);
        let (_, area) = state
            .porous_flow(&blocked, FabricContact::PermeableBlocked)
            .unwrap();
        assert_eq!(area, [0.; 2]);
        let (_, ignored) = state.porous_flow(&blocked, FabricContact::None).unwrap();
        assert_eq!(state.original_porous_flow().unwrap().1, ignored);
        // INTBAG=0 never reads contact fractions, even invalid/missing ones.
        assert_eq!(
            state
                .porous_flow(&coverage(&state, f64::NAN), FabricContact::None)
                .unwrap()
                .1,
            ignored
        );
        assert!(ignored[0] > 200000.);
        let (_, half) = state
            .porous_flow(&coverage(&state, 0.5), FabricContact::PermeableBlocked)
            .unwrap();
        assert_eq!(half[0], 0.5 * ignored[0]);
    }
    #[test]
    fn source_b_phase_rates_use_completed_dt_and_are_consumed_over_next_drift() {
        let mut state = model().unwrap();
        let c = coverage(&state, 0.);
        state
            .advance_porous(0.0005, &c, FabricContact::PermeableBlocked)
            .unwrap();
        let previous_vent_mass = state.vent_mass;
        let previous_vent_enthalpy = state.vent_nominal_enthalpy;
        let previous_consumed_mass = state.consumed_outlet_mass;
        let (before, _) = state
            .porous_flow(&c, FabricContact::PermeableBlocked)
            .unwrap();
        let (_, used) = state
            .advance_porous(0.00025, &c, FabricContact::PermeableBlocked)
            .unwrap();
        assert_eq!(before.mass_by_species, used.mass_by_species);
        assert_eq!(
            state.vent_mass,
            previous_vent_mass + used.mass_rate * 0.00025
        );
        assert_eq!(
            state.vent_nominal_enthalpy,
            previous_vent_enthalpy + used.nominal_energy_rate * 0.00025
        );
        let before_failure = format!("{state:?}");
        assert!(state.advance_original_porous(f64::NAN).is_err());
        assert_eq!(format!("{state:?}"), before_failure);
        let before_failure = format!("{state:?}");
        assert!(state.advance_original_porous(1.).is_err());
        assert_eq!(format!("{state:?}"), before_failure);

        assert_eq!(
            state.consumed_outlet_mass,
            previous_consumed_mass + used.mass_by_species.iter().sum::<f64>() * 0.00025
        );
    }
    #[test]
    fn missing_or_invalid_contact_coverage_is_rejected_atomically() {
        let mut state = model().unwrap();
        let before = format!("{state:?}");
        let mut c = coverage(&state, 0.);
        c.pop_last();
        assert!(
            state
                .advance_porous(0.0005, &c, FabricContact::PermeableBlocked)
                .is_err()
        );
        let mut c = coverage(&state, 0.);
        *c.last_entry().unwrap().get_mut() = 1.1;
        assert!(
            state
                .advance_porous(0.0005, &c, FabricContact::PermeableBlocked)
                .is_err()
        );
        assert_eq!(format!("{state:?}"), before);
    }
}
