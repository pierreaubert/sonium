//! Small-boule TYPE7 ball-impact diagnostic.
//!
//! Usage: `miniqa_small_boule [dt] [output_interval] [--histories]`
//! prints one JSON object with mapped native histories for comparison
//! against the retained refined references, or sample JSONL by default.
//! `--operators` exports the original mesh's strain and force operators.
//! `--igsti` selects the separate original IGSTI fixture.
//! `--dtmin` selects the distinct original short timestep-deletion impact.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/small_boule.rs"]
mod native;

use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let case = if let Some(index) = args.iter().position(|arg| arg == "--dtmin") {
        args.remove(index);
        if args.iter().any(|arg| arg == "--igsti") {
            return Err("select exactly one original ball fixture".into());
        }
        native::Case::Dtmin
    } else if let Some(index) = args.iter().position(|arg| arg == "--igsti") {
        args.remove(index);
        native::Case::Igsti
    } else {
        native::Case::Original
    };
    if args.first().is_some_and(|arg| arg == "--operators") {
        return operators(case);
    }
    let dt: f64 = args
        .first()
        .map(|a| {
            a.parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())
        })
        .transpose()?
        .unwrap_or(5e-6);
    let interval: f64 = args
        .get(1)
        .map(|a| {
            a.parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())
        })
        .transpose()?
        .unwrap_or(0.001);
    let model = if case == native::Case::Original {
        native::Model::original()?
    } else {
        native::Model::for_case(case)?
    };
    let samples = if case == native::Case::Original {
        native::solve(dt, interval)?
    } else {
        native::solve_case(case, dt, interval)?
    };
    if args.iter().any(|a| a == "--histories") {
        let golden_text = match case {
            native::Case::Original => {
                include_str!("../goldens/miniqa/INTERF/INT_7/small_boule.json")
            }
            native::Case::Igsti => {
                include_str!("../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti.json")
            }
            native::Case::Dtmin => {
                include_str!("../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02.json")
            }
        };
        let golden: serde_json::Value =
            serde_json::from_str(golden_text).map_err(|e| e.to_string())?;
        let names: Vec<String> = golden["channels"]
            .as_object()
            .ok_or("golden channels missing")?
            .keys()
            .filter(|n| n.as_str() != "TIME STEP")
            .cloned()
            .collect();
        let mut channels = BTreeMap::new();
        for name in &names {
            let values: Vec<f64> = samples
                .iter()
                .map(|s| {
                    s.channel(name, &model)
                        .ok_or_else(|| format!("unmapped channel {name}"))
                })
                .collect::<Result<_, _>>()?;
            channels.insert(name.clone(), values);
        }
        println!(
            "{}",
            serde_json::json!({
                "verified": false,
                "case":model.case.key(),"nodes":model.node_ids.len(),"shells":model.shells.len(),"end":case.end(),
                "dt": dt,
                "time": samples.iter().map(|s| s.time).collect::<Vec<_>>(),
                "channels": channels,
            })
        );
        return Ok(());
    }
    for sample in &samples {
        println!(
            "{}",
            serde_json::to_string(sample).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}

fn operators(case: native::Case) -> Result<(), String> {
    use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;
    let model = native::Model::for_case(case)?;
    let mut elements = Vec::new();
    for shell in &model.shells {
        let corners = shell.nodes.map(|node| model.reference[node]);
        let g = Q4CrashGeom::from_corners_convected_v4(corners, native::THICKNESS)
            .map_err(|error| error.to_string())?;
        // The driver assembles each physical resultant with these same B
        // matrices, then resolves local force and moment to global axes.
        let mut forces = Vec::new();
        for basis in 0..8 {
            let mut force = [0.; 24];
            for node in 0..4 {
                let mut local = [0.; 6];
                match basis {
                    0..=2 => {
                        local[0] = g.area * g.membrane_b[8 * basis + 2 * node];
                        local[1] = g.area * g.membrane_b[8 * basis + 2 * node + 1];
                    }
                    3..=5 => {
                        for d in 0..3 {
                            local[d + 2] = g.area * g.bending_b[12 * (basis - 3) + 3 * node + d];
                        }
                    }
                    _ => {
                        for d in 0..3 {
                            local[d + 2] = g.area * g.shear_b[12 * (basis - 6) + 3 * node + d];
                        }
                    }
                }
                for block in 0..2 {
                    for d in 0..3 {
                        force[6 * node + 3 * block + d] = g.ex[d] * local[3 * block]
                            + g.ey[d] * local[3 * block + 1]
                            + g.ez[d] * local[3 * block + 2];
                    }
                }
            }
            forces.push(force.to_vec());
        }
        elements.push(serde_json::json!({
            "id": shell.id, "corners": corners, "area": g.area,
            "frame": [g.ex,g.ey,g.ez], "local": g.local,
            "membrane_b": g.membrane_b.to_vec(),
            "bending_b": g.bending_b.to_vec(), "shear_b": g.shear_b.to_vec(),
            "resultant_force_operator": forces,
        }));
    }
    println!(
        "{}",
        serde_json::json!({"case":model.case.key(),
        "verified":false,"elements":elements,
        "stiffness_combinations":(0..=5).map(|flag|native::pair_stiffness(flag,100.,if flag<=1 {1.} else {-400.})).collect::<Vec<_>>()})
    );
    Ok(())
}
