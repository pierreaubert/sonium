//! Prescribed-source-kinematics HA8 force replay; never a full native trajectory gate.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_assembly.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod assembly;
#[path = "../bin/support/type25_hexa_contact.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod contact;
#[path = "../bin/support/type25_ha8_failure.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod failure;
#[path = "../bin/support/type25_hexa_force_probe.rs"]
mod force_probe;
#[path = "../bin/support/type25_hexa_forces.rs"]
mod forces;
#[path = "../bin/support/type25_ha8_frame.rs"]
mod frame;
#[path = "../bin/support/type25_ha8.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod ha8;
#[path = "../bin/support/type25_ha8_material.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod material;
#[path = "../bin/support/type25_hexa_material_trace.rs"]
mod material_trace;
#[path = "../bin/support/type25_hexa_model.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod model;
#[path = "../bin/support/type25_hexa_search.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Force replay omits independent motion and component-only APIs."
    )
)]
mod search;
#[path = "../bin/support/type25_hexa_stage.rs"]
mod stage;

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, BufReader, Write},
};

fn number(value: &serde_json::Value) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("missing/nonfinite source replay value".into())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if !(args.len() == 2
        || (args.len() == 3 && matches!(args[2].as_str(), "--owners" | "--material-trace")))
    {
        return Err(
            "usage: miniqa_type25_hexa_forced_state SOURCE_REFERENCE_JSONL [--owners|--material-trace]".into(),
        );
    }
    let owners = args.get(2).is_some_and(|flag| flag == "--owners");
    let trace_material = args.get(2).is_some_and(|flag| flag == "--material-trace");
    let mut lines = BufReader::new(File::open(&args[1]).map_err(|e| e.to_string())?).lines();
    let header: serde_json::Value = serde_json::from_str(
        &lines
            .next()
            .ok_or("missing replay metadata")?
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let meta = &header["meta"];
    if meta["normal_termination"] != true
        || meta["original_sha256"]
            != "6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335"
        || meta["executables"]["engine"]
            != "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
    {
        return Err("unverified original source replay identity".into());
    }
    let dt = number(&meta["dt"])?;
    let end = number(&meta["end_time"])?;
    if dt <= 0. || end <= 0. || end > 5. {
        return Err("invalid replay grid".into());
    }
    if trace_material && end > 0.02 {
        return Err("material trace is limited to the initial0.02 interval".into());
    }
    let steps = (end / dt).round() as usize;
    let clock_tolerance = 1e-12_f64.max(8. * steps as f64 * f64::EPSILON * end);
    let mut assembly = assembly::Assembly::original()?;
    let mut stage = stage::ContactStage::default();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    writeln!(out,"{}",serde_json::json!({"verified":false,"full_case_qualified":false,
        "scope":"Prescribed exact source nodal positions/velocities; force and constitutive replay only, no native motion solve",
        "dt":dt,"end":end,"nodes":assembly.model.positions.len(),"bricks":assembly.model.bricks.len()})).map_err(|e|e.to_string())?;
    let mut count = 0;
    for (cycle, line) in lines.enumerate() {
        let row: serde_json::Value =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let time = number(&row["time"])?;
        if (time - cycle as f64 * dt).abs() > clock_tolerance {
            return Err("source replay clock mismatch".into());
        }
        let nodes = row["nodes"].as_object().ok_or("missing replay nodes")?;
        if nodes.len() != assembly.model.positions.len()
            || row["elements"]
                .as_object()
                .is_none_or(|e| e.len() != assembly.model.bricks.len())
        {
            return Err("replay must include every original node and brick".into());
        }
        for (&node, position) in &mut assembly.model.positions {
            let input = nodes.get(&node.to_string()).ok_or("unknown replay node")?;
            *position = [
                number(&input["X"])?,
                number(&input["Y"])?,
                number(&input["Z"])?,
            ];
            assembly.velocity.insert(
                node,
                [
                    number(&input["VX"])?,
                    number(&input["VY"])?,
                    number(&input["VZ"])?,
                ],
            );
        }
        let previous_dt = if cycle == 0 { 0. } else { dt };
        let velocity_dt = if cycle == 0 {
            0.
        } else if cycle == 1 {
            0.5 * dt
        } else {
            dt
        };
        let queries: Vec<_> = assembly
            .contact
            .secondary_stiffness
            .keys()
            .map(|&secondary| search::Query {
                secondary,
                maximum_gap: 1e30,
                previous_dt,
                negative_contact_status: false,
            })
            .collect();
        let active_at_gather: Vec<_> = assembly.failure.iter().map(|f| f.activity() > 0.).collect();
        let contact = stage.cycle(
            &mut assembly,
            &queries,
            forces::Step {
                dt,
                velocity_dt,
                startup: cycle == 0,
            },
        )?;
        let mut nodal = BTreeMap::new();
        let mut internal = 0.;
        let poisson = if trace_material {
            assembly
                .material
                .iter()
                .map(|state| {
                    ha8::effective_poisson(
                        state.averages.stress,
                        state.averages.plastic_strain,
                        70.,
                        0.,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        if cycle > 0 {
            let result = assembly.assemble(dt, time)?;
            nodal = result.nodal;
            internal = result.internal_energy;
            stage.schedule(&result.contact_erosion);
        }
        contact.forces.add_to(&mut nodal)?;
        let mut max_force = 0.;
        let mut squared_error = 0.;
        let mut squared_source = 0.;
        let mut worst_node = 0;
        let mut kinetic_from_source_acceleration = 0.;
        for (&node, &mass) in &assembly.model.mass {
            let input = &nodes[&node.to_string()];
            let velocity = assembly.velocity[&node];
            let acceleration = [
                number(&input["AX"])?,
                number(&input["AY"])?,
                number(&input["AZ"])?,
            ];
            let mut centered = velocity;
            if assembly.model.free.contains(&node) {
                let f = nodal.get(&node).copied().unwrap_or([0.; 3]);
                for d in 0..3 {
                    let expected = mass * acceleration[d];
                    let error = f[d] - expected;
                    squared_error += error * error;
                    squared_source += expected * expected;
                    if error.abs() > max_force {
                        max_force = error.abs();
                        worst_node = node;
                    }
                    centered[d] += 0.5 * previous_dt * acceleration[d];
                }
            }
            kinetic_from_source_acceleration +=
                0.5 * mass * centered.iter().map(|v| v * v).sum::<f64>();
        }
        let mut max_material = 0.;
        let mut max_rigid = 0.;
        let mut worst_brick = 0;
        let mut worst_field = "";
        for (i, brick) in assembly.model.bricks.iter().enumerate() {
            let state = &assembly.material[i];
            let coords = brick.nodes.map(|n| assembly.model.positions[&n]);
            let stress = if active_at_gather[i] {
                frame::Frame::new(&coords)?.global_stress(state.averages.stress)
            } else {
                [0.; 6]
            };
            let reference = &row["elements"][brick.id.to_string()];
            let volume = if state.averages.density > 0. {
                brick.geometry.volume * 2.7e-6 / state.averages.density
            } else {
                brick.geometry.volume
            };
            for (name, actual) in ["SX", "SY", "SZ", "SXY", "SYZ", "SXZ", "DENS", "BULK", "VOL"]
                .into_iter()
                .zip(stress.into_iter().chain([
                    state.averages.density,
                    state.averages.bulk_pressure,
                    volume,
                ]))
            {
                let expected = number(&reference[name])?;
                let error = (actual - expected).abs() / (1. + expected.abs());
                if brick.rigid {
                    if error > max_rigid {
                        max_rigid = error;
                    }
                } else if error > max_material {
                    max_material = error;
                    worst_brick = brick.id;
                    worst_field = name;
                }
            }
        }
        let kinetic = assembly.kinetic_at_force_time(&nodal, previous_dt)?;
        let mut record = serde_json::json!({"cycle":cycle,"time":time,"free_force_max_abs_error":max_force,
            "free_force_relative_l2_error":squared_error.sqrt()/(squared_source.sqrt()+1e-30),"worst_force_node":worst_node,
            "deformable_field_max_scaled_error":max_material,"worst_brick":worst_brick,"worst_field":worst_field,
            "rigid_field_max_scaled_error":max_rigid,"internal_energy":internal,"source_internal_energy":row["global_values"][0],
            "kinetic_from_native_forces":kinetic,"kinetic_from_source_acceleration":kinetic_from_source_acceleration,
            "source_kinetic":row["global_values"][1],"contacts":contact.selected.len()});
        if owners {
            record["force_probe"] = force_probe::sample(
                &nodal,
                &contact.forces,
                &contact.selected,
                &assembly.contact,
            )?;
            record["contact_owners"] = serde_json::json!(
                contact
                    .selected
                    .iter()
                    .map(|s| {
                        (
                            s.secondary.to_string(),
                            serde_json::json!({"segment":s.segment,
                    "subtriangle":s.subtriangle,"impact":format!("{:?}",s.impact)}),
                        )
                    })
                    .collect::<BTreeMap<_, _>>()
            );
        }
        if trace_material {
            record["material_trace"] = material_trace::sample(&assembly, &poisson, dt)?;
        }
        writeln!(out, "{record}").map_err(|e| e.to_string())?;
        count += 1;
    }
    if count != steps + 1 {
        return Err("incomplete original source replay".into());
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}
