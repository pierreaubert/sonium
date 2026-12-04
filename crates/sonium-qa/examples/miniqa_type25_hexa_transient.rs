//! Full original HA8 physical transient diagnostic; qualification uses independent audits.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/type25_hexa_assembly.rs"]
mod assembly;
#[path = "../bin/support/type25_hexa_contact.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Diagnostic exports the full trajectory but not every component control API."
    )
)]
mod contact;
#[path = "../bin/support/type25_ha8_failure.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Diagnostic does not call every component control API."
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
        reason = "Diagnostic exports the full trajectory but not every component control API."
    )
)]
mod ha8;
#[path = "../bin/support/type25_ha8_material.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Diagnostic does not call every component control API."
    )
)]
mod material;
#[path = "../bin/support/type25_hexa_model.rs"]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Diagnostic does not call every component control API."
    )
)]
mod model;
#[path = "../bin/support/type25_hexa_search.rs"]
mod search;
#[path = "../bin/support/type25_hexa_stage.rs"]
mod stage;
#[path = "../bin/support/type25_hexa_transient.rs"]
mod transient;
#[path = "../bin/support/type25_hexa_work.rs"]
mod work;

use std::{
    collections::BTreeMap,
    io::{self, Write},
};

fn element_values(
    material: &material::ElementState,
    reference_volume: f64,
    coords: &[[f64; 3]; 8],
    active_at_gather: bool,
) -> Result<serde_json::Value, String> {
    if !active_at_gather {
        // Original THSOL keeps reference volume for a zero-density deleted solid.
        // Free debris coordinates can invert and must not enter this observer.
        return Ok(
            serde_json::json!({"SX":0.,"SY":0.,"SZ":0.,"SXY":0.,"SYZ":0.,"SXZ":0.,"DENS":0.,"BULK":0.,"VOL":reference_volume}),
        );
    }
    let frame = frame::Frame::new(coords)?;
    let stress = frame.global_stress(material.averages.stress);
    // THSOL uses original Lagrangian reference mass and reported density.
    // Original aluminum initial density is2.7e-6 kg/mm^3.
    let volume = if material.averages.density > 0. {
        reference_volume * 2.7e-6 / material.averages.density
    } else {
        reference_volume
    };
    let bulk = material.averages.bulk_pressure;

    Ok(
        serde_json::json!({"SX":stress[0],"SY":stress[1],"SZ":stress[2],"SXY":stress[3],"SYZ":stress[4],"SXZ":stress[5],"DENS":material.averages.density,"BULK":bulk,"VOL":volume}),
    )
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3
        || args[3..].iter().any(|s| {
            !s.starts_with("--damage-step=")
                && !matches!(
                    s.as_str(),
                    "--all-state" | "--failure-adaptive" | "--audit-work"
                )
        })
        || args[3..]
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != args.len() - 3
        || args[3..]
            .iter()
            .filter(|s| s.starts_with("--damage-step="))
            .count()
            > 1
    {
        return Err("usage: miniqa_type25_hexa_transient DT END [--all-state] [--failure-adaptive [--damage-step=LIMIT]] [--audit-work] (END<=5)".into());
    }
    let all_state = args.iter().any(|s| s == "--all-state");
    let adaptive = args.iter().any(|s| s == "--failure-adaptive");
    let audit_work = args.iter().any(|s| s == "--audit-work");
    let damage = args[3..]
        .iter()
        .find_map(|s| s.strip_prefix("--damage-step="))
        .map(|s| {
            s.parse::<f64>()
                .map_err(|e| format!("damage increment: {e}"))
        })
        .transpose()?;
    if damage.is_some_and(|value| !adaptive || !value.is_finite() || value <= 0. || value > 1.) {
        return Err(
            "damage resolution requires adaptive mode and a finite increment in (0,1]".into(),
        );
    }
    let dt: f64 = args[1].parse().map_err(|e| format!("dt: {e}"))?;
    let end: f64 = args[2].parse().map_err(|e| format!("end: {e}"))?;
    if !dt.is_finite() || dt <= 0. || !end.is_finite() || end <= 0. || end > 5. {
        return Err("invalid HA8 transient time grid".into());
    }
    let ratio = end / dt;
    if (ratio - ratio.round()).abs() > 1e-8 || ratio.round() < 1. {
        return Err("END must be a positive integral number of intervals".into());
    }
    let steps = ratio.round() as usize;
    let mut driver = transient::Transient::original()?;
    let mut ledger = audit_work.then(|| work::Ledger::new(&driver)).transpose()?;
    let initial = driver.assembly.model.positions.clone();
    let node_ids: Vec<_> = if all_state {
        initial.keys().copied().collect()
    } else {
        vec![13, 14, 170]
    };
    let brick_ids: Vec<_> = if all_state {
        driver.assembly.model.bricks.iter().map(|b| b.id).collect()
    } else {
        vec![81, 79, 41, 277]
    };
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut cycle = 0;
    loop {
        let finished = if adaptive {
            driver.time >= end
        } else {
            cycle == steps
        };
        let positions: BTreeMap<_, _> = node_ids
            .iter()
            .copied()
            .map(|n| (n, driver.assembly.model.positions[&n]))
            .collect();
        let velocities: BTreeMap<_, _> = node_ids
            .iter()
            .copied()
            .map(|n| (n, driver.assembly.velocity[&n]))
            .collect();
        let element_coords: BTreeMap<_, _> = brick_ids
            .iter()
            .copied()
            .map(|id| {
                let brick = driver
                    .assembly
                    .model
                    .bricks
                    .iter()
                    .find(|b| b.id == id)
                    .expect("original brick");
                (id, brick.nodes.map(|n| driver.assembly.model.positions[&n]))
            })
            .collect();
        let active_at_gather: BTreeMap<_, _> = brick_ids
            .iter()
            .copied()
            .map(|id| {
                let i = driver
                    .assembly
                    .model
                    .bricks
                    .iter()
                    .position(|b| b.id == id)
                    .expect("original brick");
                (id, driver.assembly.failure[i].activity() > 0.)
            })
            .collect();
        let capture = ledger.as_ref().map(|l| l.capture(&driver)).transpose()?;
        let output = if finished {
            driver.finish()?
        } else if adaptive {
            if let Some(damage) = damage {
                driver.step_adaptive_damage(dt, end, damage)?
            } else {
                driver.step_adaptive(dt, end)?
            }
        } else {
            // Close END exactly; only the final drift may differ by accumulated roundoff.
            driver.step(if cycle + 1 == steps {
                end - driver.time
            } else {
                dt
            })?
        };
        if let (Some(ledger), Some(capture)) = (&mut ledger, capture) {
            ledger.record(capture, &driver, &output, finished)?;
        }
        let nodes: BTreeMap<_, _> = node_ids.iter().copied().map(|n| {
            let displacement: [f64;3] = std::array::from_fn(|k| positions[&n][k]-initial[&n][k]);
            let v = velocities[&n];
            let mut value = serde_json::json!({"DX":displacement[0],"DY":displacement[1],"DZ":displacement[2],"VX":v[0],"VY":v[1],"VZ":v[2]});
            if all_state {
                for (axis, position) in ["X", "Y", "Z"].into_iter().zip(positions[&n]) {
                    value[axis] = serde_json::json!(position);
                }
                value["MASS"] = serde_json::json!(driver.assembly.model.mass[&n]);
            }
            (n, value)
        }).collect();
        let mut elements = BTreeMap::new();
        for (&id, coords) in &element_coords {
            let i = driver
                .assembly
                .model
                .bricks
                .iter()
                .position(|b| b.id == id)
                .expect("original brick");
            elements.insert(
                id,
                element_values(
                    &driver.assembly.material[i],
                    driver.assembly.model.bricks[i].geometry.volume,
                    coords,
                    active_at_gather[&id],
                )?,
            );
        }
        let momentum: [f64; 3] = std::array::from_fn(|k| {
            driver
                .assembly
                .model
                .mass
                .iter()
                .map(|(n, m)| m * driver.assembly.velocity[n][k])
                .sum()
        });
        let mut row = serde_json::json!({"verified":false,"case":"INTERF/INT_25/hexa8","cycle":cycle,"dt":dt,"end":end,
            "time":output.force_time,"nodes":nodes,"elements":elements,
            "internal_energy":output.internal_energy,"kinetic":output.kinetic,"external_work":output.external_work,
            "friction_work":output.friction_work,"damping_work":output.damping_work,
            "interface_history":output.interface_history,"rigid_history":output.rigid_history,
            "contact_elastic_energy":output.contact.forces.elastic_energy,"contacts":output.contact.selected.len(),
            "contact_deleted":output.contact.deleted,"contact_released":output.contact.released,
            "newly_deleted":output.newly_deleted,"shooting_nodes":driver.contact.state.shooting.len(),
            "contact_removed_elements":driver.assembly.contact.deleted.len(),
            "momentum_after_motion":momentum,
            "motion":{"kinetic_before":output.motion.kinetic_before,"kinetic_after":output.motion.kinetic_after,
                "force_work":output.motion.force_work,"constraint_work":output.motion.constraint_work,
                "constraint_impulses":output.motion.constraint_impulses}});
        if adaptive {
            row["adaptive_failure_timestep"] = serde_json::json!(true);
            row["actual_next_dt"] = serde_json::json!(driver.time - output.force_time);
            if let Some(damage) = damage {
                row["adaptive_damage_increment_limit"] = serde_json::json!(damage);
            }
        }
        if finished && let Some(ledger) = &ledger {
            row["independent_coupled_work"] = ledger.summary(end)?;
        }
        if all_state {
            row["force_probe"] = force_probe::sample(
                &output.nodal_forces,
                &output.contact.forces,
                &output.contact.selected,
                &driver.assembly.contact,
            )?;
            row["contact_owners"] = serde_json::json!(
                output
                    .contact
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
        serde_json::to_writer(&mut out, &row).map_err(|e| e.to_string())?;
        writeln!(out).map_err(|e| e.to_string())?;
        if cycle % 100 == 0 {
            out.flush().map_err(|e| e.to_string())?;
        }
        if finished {
            break;
        }
        cycle += 1;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod observation_tests {
    use super::*;
    #[test]
    fn solid_volume_and_bulk_follow_reported_source_averages() {
        let model = model::original().unwrap();
        let brick = model.bricks.iter().find(|b| b.id == 81).unwrap();
        let mut state = material::ElementState::new(&brick.geometry.coords).unwrap();
        // Source THSOL uses V0*rho0/RHOM even when the density average is
        // reduced by outgoing OFF. QM is separately accumulated with that OFF.
        state.averages.density = 1.35e-6;
        state.averages.bulk_pressure = 0.012;
        let out =
            element_values(&state, brick.geometry.volume, &brick.geometry.coords, true).unwrap();
        assert!((out["VOL"].as_f64().unwrap() - 250.).abs() < 1e-12);
        assert_eq!(out["BULK"].as_f64().unwrap(), 0.012);
        state.averages.density = 0.;
        let out =
            element_values(&state, brick.geometry.volume, &brick.geometry.coords, true).unwrap();
        assert_eq!(out["VOL"].as_f64().unwrap(), 125.);
    }

    #[test]
    fn deleted_observer_uses_original_reference_volume_for_inverted_debris() {
        let model = model::original().unwrap();
        let brick = model.bricks.iter().find(|b| b.id == 81).unwrap();
        let material = material::ElementState::new(&brick.geometry.coords).unwrap();
        let collapsed = [[0.; 3]; 8];
        assert!(element_values(&material, brick.geometry.volume, &collapsed, true).is_err());
        let value = element_values(&material, brick.geometry.volume, &collapsed, false).unwrap();
        assert_eq!(
            value,
            serde_json::json!({"SX":0.,"SY":0.,"SZ":0.,"SXY":0.,"SYZ":0.,"SXZ":0.,"DENS":0.,"BULK":0.,"VOL":125.})
        );
        let source: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_deleted_observer_reference.json"
        ))
        .unwrap();
        let mut controls = 0;
        for sample in source["samples"].as_array().unwrap() {
            for (id, expected) in sample["elements"].as_object().unwrap() {
                if expected["DENS"].as_f64().unwrap() != 0. {
                    continue;
                }
                let id: usize = id.parse().unwrap();
                let brick = model.bricks.iter().find(|b| b.id == id).unwrap();
                let state = material::ElementState::new(&brick.geometry.coords).unwrap();
                let actual =
                    element_values(&state, brick.geometry.volume, &collapsed, false).unwrap();
                for (field, want) in expected.as_object().unwrap() {
                    assert!(
                        (actual[field].as_f64().unwrap() - want.as_f64().unwrap()).abs() < 1e-10,
                        "time{} brick{id} {field}",
                        sample["time"]
                    );
                }
                controls += 1;
            }
        }
        assert_eq!(controls, 2);
    }
}
