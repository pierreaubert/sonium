//! Runs independent BOXBEAM dynamics and compares original motion diagnostics.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The complete history/work observer consumes the other candidate diagnostics."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
use flate2::read::GzDecoder;
use native::rotation;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Node {
    position: [f64; 3],
    velocity: [f64; 6],
    force: [f64; 6],
    mass: f64,
    inertia: f64,
    rotational_stiffness: f64,
    relative_inertia: f64,
    new_inertia: f64,
    new_relative_inertia: f64,
    acceleration: [f64; 6],
    next_velocity: [f64; 6],
}
#[derive(Deserialize)]
struct Epoch {
    cycle: usize,
    time: f64,
    nodes: BTreeMap<i64, Node>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    epochs: Vec<Epoch>,
}

fn load() -> Result<Fixture, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/motion_runtime_source.json.gz");
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 30438
        || f.epochs.iter().map(|e| e.cycle).collect::<Vec<_>>() != [0, 1, 2, 3, 100, 1000, 4000]
        || f.epochs.iter().any(|e| e.nodes.len() != 979)
    {
        return Err("original full BOXBEAM motion control scope changed".into());
    }
    Ok(f)
}

fn rotation_controls(fixture: &Fixture) -> Result<(usize, usize, f64), String> {
    let mut count = 0;
    let mut changed = 0;
    let mut worst = 0_f64;
    for epoch in &fixture.epochs {
        for node in epoch.nodes.values() {
            let step = rotation::update(
                rotation::Node {
                    inertia: node.inertia,
                    stiffness: node.rotational_stiffness,
                    relative_added: node.relative_inertia,
                },
                0.0015,
                0.67,
            )?;
            if step.added < 0. || !step.timestep.is_finite() || step.timestep <= 0. {
                return Err("invalid source rotational stability/increment".into());
            }
            worst =
                worst.max((step.inertia - node.new_inertia).abs() / node.new_inertia.abs().max(1.));
            worst = worst.max(
                (step.relative_added - node.new_relative_inertia).abs()
                    / node.new_relative_inertia.abs().max(1.),
            );
            count += 1;
            changed += usize::from(node.inertia != node.new_inertia);
        }
    }
    if count != 6853 || changed != 1989 || worst > 2e-14 || !worst.is_finite() {
        return Err(format!(
            "rotational AMS source mismatch:{count}/{changed}/{worst}"
        ));
    }
    Ok((count, changed, worst))
}

fn run(steps: usize) -> Result<serde_json::Value, String> {
    if steps == 0 {
        return Err("at least one independent native step required".into());
    }
    let fixture = load()?;
    let rotation = rotation_controls(&fixture)?;
    let mut state = native::State::original()?;
    let controls = native::Controls {
        maximum_dt: 0.0015,
        target: 0.0015,
        factor: 0.67,
        tolerance: 1e-11,
    };
    let mut worst = [0_f64; 7];
    let mut squared = [[0_f64; 2]; 7];
    let mut epochs = Vec::new();
    let mut contacts = 0;
    let mut pcg_iterations = 0;
    let mut startup_residuals = [0_f64; 2];
    for _ in 0..steps {
        let step = state
            .evaluate(controls)
            .map_err(|e| format!("native BOXBEAM cycle{} time{}:{e}", state.cycle, state.time))?;
        if let Some(epoch) = fixture.epochs.iter().find(|e| e.cycle == state.cycle) {
            if state.cycle == 0 {
                let prescribed = |id: i64, axis: usize| {
                    state.shells.model.fixed.contains(&(id, axis))
                        || (axis == 2 && state.shells.model.driven.contains(&id))
                };
                let source_acceleration = epoch
                    .nodes
                    .iter()
                    .map(|(&id, n)| {
                        (
                            id,
                            [n.acceleration[0], n.acceleration[1], n.acceleration[2]],
                        )
                    })
                    .collect();
                let fixed_acceleration = epoch
                    .nodes
                    .iter()
                    .map(|(&id, n)| {
                        (
                            id,
                            std::array::from_fn(|i| {
                                if prescribed(id, i) {
                                    n.acceleration[i]
                                } else {
                                    0.
                                }
                            }),
                        )
                    })
                    .collect();
                let product = step.mass.apply(&source_acceleration)?;
                let boundary = step.mass.apply(&fixed_acceleration)?;
                let mut error = 0.;
                let mut rhs = 0.;
                for (&id, node) in &epoch.nodes {
                    for axis in 0..3 {
                        if !prescribed(id, axis) {
                            error += (product[&id][axis] - node.force[axis]).powi(2);
                            rhs += (node.force[axis] - boundary[&id][axis]).powi(2);
                        }
                    }
                }
                startup_residuals = [
                    (error / rhs.max(1e-30)).sqrt(),
                    step.solution.relative_free_residual,
                ];
            }
            if (state.time - epoch.time).abs() > 1e-8 {
                return Err("native original-AMS diagnostic time grid differs".into());
            }
            epochs.push(state.cycle);
            for (&id, node) in &epoch.nodes {
                if (state.shells.model.nodes[&id].mass - node.mass).abs() > 2e-14 * node.mass {
                    return Err("native physical mass differs".into());
                }
                let values = [
                    (state.position[&id].to_vec(), node.position.to_vec()),
                    (state.velocity[&id].to_vec(), node.velocity.to_vec()),
                    (step.force[&id].to_vec(), node.force.to_vec()),
                    (
                        vec![step.nodal_stiffness[&id][1]],
                        vec![node.rotational_stiffness],
                    ),
                    (vec![step.inertia[&id]], vec![node.new_inertia]),
                    (step.acceleration[&id].to_vec(), node.acceleration.to_vec()),
                    (step.velocity[&id].to_vec(), node.next_velocity.to_vec()),
                ];
                for (field, (a, b)) in values.iter().enumerate() {
                    for (a, b) in a.iter().zip(b) {
                        worst[field] = worst[field].max((a - b).abs() / b.abs().max(1.));
                        squared[field][0] += (a - b).powi(2);
                        squared[field][1] += b.powi(2);
                    }
                }
            }
        }
        contacts += step.contact.pairs.len();
        pcg_iterations += step.solution.iterations;
        for &(id, axis) in &state.shells.model.fixed {
            if step.velocity[&id][axis].abs() > 1e-12 {
                return Err("native fixed DOF acquired velocity".into());
            }
        }
        for &id in &state.shells.model.driven {
            if (step.velocity[&id][2] - state.shells.model.imposed_velocity).abs() > 1e-12 {
                return Err("native imposed velocity differs".into());
            }
        }
        state.commit(step);
    }
    if worst.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite native trajectory diagnostic".into());
    }
    let relative_l2: Vec<_> = squared
        .iter()
        .map(|v| (v[0] / v[1].max(1e-30)).sqrt())
        .collect();
    Ok(
        serde_json::json!({"steps":state.cycle,"time":state.time,"original_end":state.shells.model.end,"target":controls.target,
        "compared_epochs":epochs,"contact_pair_evaluations":contacts,"pcg_iterations":pcg_iterations,
        "startup_free_residual_source_native":startup_residuals,
        "rotational_controls":rotation.0,"scaled_rotational_states":rotation.1,"worst_rotational_kernel_error":rotation.2,
        "error_fields":["position","old_velocity","force","rotational_stiffness","scaled_inertia","acceleration","next_velocity"],
        "worst_scaled_errors":worst,"relative_l2_errors":relative_l2,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Independent full979-node897-shell native evolution from physical inputs only. Original source nodal states are comparisons after evolution,never trajectory inputs. Sparse original PCG tolerance.001 differs from tighter native solves. Motion diagnostics only;all37 full-duration history/convergence and independent work gates remain required."}),
    )
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let steps = if args.is_empty() {
        4
    } else if args.len() == 2 && args[0] == "--steps" {
        args[1].parse().map_err(|_| "invalid step count")?
    } else {
        return Err("usage:miniqa_boxbeam_dynamics [--steps N]".into());
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&run(steps)?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: independent native BOXBEAM motion diagnostic;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_rotational_inertia_controls_match() {
        rotation_controls(&load().unwrap()).unwrap();
    }
    #[test]
    fn unloading_retains_inertia_and_invalid_controls_cannot_update_it() {
        let n = rotation::Node {
            inertia: 0.01,
            stiffness: 250000.,
            relative_added: 0.,
        };
        let a = rotation::update(n, 0.0015, 0.67).unwrap();
        let b = rotation::update(
            rotation::Node {
                inertia: a.inertia,
                stiffness: n.stiffness * 0.25,
                relative_added: a.relative_added,
            },
            0.0015,
            0.67,
        )
        .unwrap();
        assert_eq!(a.inertia, b.inertia);
        assert_eq!(b.added, 0.);
        assert_eq!(a.relative_added, b.relative_added);
        assert!(rotation::update(n, f64::MAX, 0.67).is_err());
        assert!(
            rotation::update(
                rotation::Node {
                    stiffness: f64::NAN,
                    ..n
                },
                0.0015,
                0.67
            )
            .is_err()
        );
    }
    #[test]
    fn independent_startup_force_and_scaled_inertia_match_original() {
        let state = native::State::original().unwrap();
        let step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let fixture = load().unwrap();
        for (&id, node) in &fixture.epochs[0].nodes {
            assert!(
                (step.inertia[&id] - node.new_inertia).abs()
                    < 2e-12 * node.new_inertia.abs().max(1.)
            );
            assert!(
                (step.nodal_stiffness[&id][1] - node.rotational_stiffness).abs()
                    < 2e-12 * node.rotational_stiffness.abs().max(1.)
            );
            for (a, b) in step.force[&id].iter().zip(node.force) {
                assert!((a - b).abs() < 2e-12 * b.abs().max(1.));
            }
        }
    }
    #[test]
    fn native_free_solve_resolves_the_original_coarse_pcg_error() {
        let result = run(1).unwrap();
        let residual = &result["startup_free_residual_source_native"];
        assert!(residual[0].as_f64().unwrap() > 0.02);
        assert!(residual[0].as_f64().unwrap() < 0.032);
        assert!(residual[1].as_f64().unwrap() < 1e-9);
    }
}
