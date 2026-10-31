//! Full original tube spatial integration; diagnostic output is not a parity gate.

// Rust guideline compliant 2026-02-21
use super::{Model, element, failure, frame, mass_scaling, material};
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Default, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub momentum: [f64; 3],
    pub rigid_impulse: [[f64; 6]; 2],
    pub rigid_rotation: [[f64; 3]; 2],
    pub primary_displacement: [[f64; 3]; 2],
    pub primary_velocity: [[f64; 3]; 2],
    pub mass: f64,
    pub added_mass: f64,
    pub mass_injection_energy: f64,
    pub rigid_mass_injection_energy: f64,
    pub rigid_mass_inertia: [[f64; 2]; 2],
    pub kinetic: f64,
    pub rotation_energy: f64,
    pub internal: f64,
    pub plastic_work: f64,
    pub damping: f64,
    pub external_work: f64,
    pub energy_residual: f64,
    pub max_free_displacement: f64,
    pub deleted_shells: usize,
}
#[derive(Debug, serde::Serialize)]
pub struct Run {
    pub verified: bool,
    pub dt: f64,
    pub end: f64,
    pub steps: usize,
    pub shells: usize,
    pub free_spatial_dofs: usize,
    pub evaluated_shell_updates: usize,
    pub final_position: BTreeMap<usize, [f64; 3]>,
    pub final_velocity: BTreeMap<usize, [f64; 6]>,
    pub final_shell_state: BTreeMap<usize, element::State>,
    pub physical_history: Vec<BTreeMap<String, f64>>,
    pub history: Vec<Sample>,
}
/// Advances every original shell and free spatial degree of freedom.
///
/// # Errors
/// Rejects invalid run controls, constitutive failures or nonfinite dynamics.
pub fn run(model: &Model, dt: f64, end: f64) -> Result<Run, String> {
    if !dt.is_finite() || dt <= 0. || !end.is_finite() || end <= 0. || end > super::END {
        return Err("invalid tube transient controls".into());
    }
    let steps = (end / dt).round() as usize;
    if steps == 0 || (steps as f64 * dt - end).abs() > 1e-12 * end {
        return Err("tube end must be a whole number of steps".into());
    }
    let material = material::Material::original(model)?;
    let failure = failure::Failure::original(model)?;
    let count = model.nodes.keys().copied().max().unwrap_or(0) + 1;
    let mut position = vec![[0.; 3]; count];
    let mut initial = position.clone();
    let mut displacement = position.clone();
    let mut velocity = vec![[0.; 6]; count];
    let mut acceleration = velocity.clone();
    let mut force = velocity.clone();
    for (&n, &p) in &model.nodes {
        position[n] = p;
        initial[n] = p;
    }
    let shells: Vec<_> = model.shells.values().copied().collect();
    let mut states = vec![element::State::default(); shells.len()];
    let mut evaluated_shell_updates = 0;
    let lengths: Vec<_> = shells
        .iter()
        .map(|nodes| frame::Frame::new(nodes.map(|n| position[n])).map(|f| f.area.sqrt()))
        .collect::<Result<_, _>>()?;
    let (initial_stiffness, target_squared) = mass_scaling::original(model)?;
    let mut masses = vec![[0.; 2]; count];
    for &n in &model.free_nodes {
        let m = model.nodal_mass[&n];
        masses[n] = [
            mass_scaling::augment(m, initial_stiffness[n][0], target_squared),
            mass_scaling::augment(
                model.nodal_inertia[&n],
                initial_stiffness[n][1],
                target_squared,
            ),
        ];
    }
    let initial_rigid_stiffness =
        mass_scaling::rigid_stiffness(model, &position, &initial_stiffness);
    let mut rigid_mass_inertia: [[f64; 2]; 2] = std::array::from_fn(|body| {
        [
            mass_scaling::augment(
                model.rigid_mass[body],
                initial_rigid_stiffness[body][0],
                target_squared,
            ),
            mass_scaling::augment(
                model.rigid_inertia[body][2][2],
                initial_rigid_stiffness[body][1],
                target_squared,
            ),
        ]
    });
    let mut mass_injection_energy = 0.;
    let mut rigid_mass_injection_energy = 0.;
    let mut rigid_impulse = [[0.; 6]; 2];
    let mut work = 0.;
    let mut last_rigid_ke = 0.;
    let initial_mass = masses.iter().map(|m| m[0]).sum::<f64>()
        + rigid_mass_inertia.iter().map(|m| m[0]).sum::<f64>();
    let mut history = vec![Sample {
        mass: initial_mass,
        rigid_mass_inertia,
        added_mass: initial_mass - model.total_mass,
        ..Sample::default()
    }];
    let interval = (steps / 150).max(1);
    for step in 1..=steps {
        let time = step as f64 * dt;
        let old_position = position.clone();
        let old_force = force.clone();
        let old_boundary = model.boundary(time - dt)?;
        let boundary = model.boundary(time)?;
        let boundary_increment = model.boundary_increment(time - dt, time)?;
        let middle = model.boundary(time - 0.5 * dt)?;
        for &n in &model.free_nodes {
            for d in 0..6 {
                velocity[n][d] += 0.5 * dt * acceleration[n][d];
            }
            for d in 0..3 {
                // Keep small movements separate from the absolute mesh origin.
                // Repeatedly updating absolute coordinates loses increments at
                // the coordinate ULP and accumulates artificial asymmetry.
                displacement[n][d] += dt * velocity[n][d];
                position[n][d] = initial[n][d] + displacement[n][d];
            }
        }
        for (&n, &p) in &boundary.position {
            position[n] = p;
            for d in 0..3 {
                velocity[n][d] = boundary_increment[&n][d] / dt;
                velocity[n][d + 3] = middle.angular_velocity[&n][d];
            }
        }
        let contributions = states
            .par_iter_mut()
            .enumerate()
            .map(|(i, state)| {
                let nodes = shells[i];
                let frame = frame::Frame::new(nodes.map(|n| position[n]))?;
                let global = std::array::from_fn(|d| velocity[nodes[d / 6]][d % 6]);
                let local = frame.local_dofs(global);
                let thickness = state.section.thickness;
                let nodal = state
                    .advance(
                        &material,
                        &failure,
                        element::Increment {
                            local: frame.local,
                            velocity: local,
                            dt,
                            time,
                            characteristic_length: lengths[i],
                        },
                    )
                    .map_err(|e| format!("tube step {step} shell {}: {e}", i + 1))?;
                let stiffness = if state.section.deleted_at.is_some() {
                    [[0.; 2]; 4]
                } else {
                    mass_scaling::stiffness(frame.local, frame.area, thickness)?
                };
                Ok((frame.global_dofs(nodal), stiffness))
            })
            .collect::<Result<Vec<_>, String>>()?;
        evaluated_shell_updates += contributions.len();
        force.fill([0.; 6]);
        let mut stiffness = vec![[0.; 2]; count];
        for (nodes, (f, k)) in shells.iter().zip(contributions) {
            for i in 0..4 {
                for d in 0..2 {
                    stiffness[nodes[i]][d] += k[i][d];
                }
            }
            for i in 0..24 {
                force[nodes[i / 6]][i % 6] += f[i];
            }
        }
        let mut rigid_injection_step = 0.;
        for &n in &model.free_nodes {
            let old = masses[n];
            for d in 0..2 {
                masses[n][d] = mass_scaling::augment(masses[n][d], stiffness[n][d], target_squared);
            }
            mass_injection_energy +=
                0.5 * (masses[n][0] - old[0]) * velocity[n][..3].iter().map(|v| v * v).sum::<f64>()
                    + 0.5
                        * (masses[n][1] - old[1])
                        * velocity[n][3..].iter().map(|v| v * v).sum::<f64>();
        }
        let rigid_stiffness = mass_scaling::rigid_stiffness(model, &position, &stiffness);
        for body in 0..2 {
            let old = rigid_mass_inertia[body];
            for d in 0..2 {
                rigid_mass_inertia[body][d] =
                    mass_scaling::augment(old[d], rigid_stiffness[body][d], target_squared);
            }
            let primary = 1053 + body;
            // FIXVEL's force-times-velocity work excludes energy introduced
            // by growing the condensed primary mass and rotary inertia.
            rigid_injection_step += 0.5
                * (rigid_mass_inertia[body][0] - old[0])
                * middle.velocity[&primary].iter().map(|v| v * v).sum::<f64>()
                + 0.5
                    * (rigid_mass_inertia[body][1] - old[1])
                    * middle.angular_velocity[&primary][2].powi(2);
        }
        for &n in &model.free_nodes {
            for d in 0..6 {
                let mass = masses[n][usize::from(d >= 3)];
                acceleration[n][d] = -force[n][d] / mass;
                velocity[n][d] += 0.5 * dt * acceleration[n][d];
                if !velocity[n][d].is_finite() {
                    return Err(format!("nonfinite tube velocity at step {step} node {n}"));
                }
            }
        }
        for group in [1, 2] {
            // RGBODFP integrates nodal forces and their moments about the
            // moving primary. Native internal forces have the opposite sign.
            let primary = 1052 + group;
            let previous = rigid_resultant(
                &model.groups[&group],
                &old_position,
                &old_force,
                old_boundary.position[&primary],
            );
            let current = rigid_resultant(
                &model.groups[&group],
                &position,
                &force,
                boundary.position[&primary],
            );
            for d in 0..6 {
                rigid_impulse[group - 1][d] -= 0.5 * dt * (previous[d] + current[d]);
            }
            for &n in &model.groups[&group] {
                for d in 0..3 {
                    work += 0.5 * (old_force[n][d] + force[n][d]) * boundary_increment[&n][d];
                    work += 0.5
                        * (old_force[n][d + 3] + force[n][d + 3])
                        * (boundary.rotation[&n][d] - old_boundary.rotation[&n][d]);
                }
            }
        }
        let motion = super::motion(time)?;
        let rigid_translation = 0.5 * rigid_mass_inertia[0][0] * motion.velocity.powi(2);
        let rigid_rotation = 0.5 * rigid_mass_inertia[0][1] * motion.angular_velocity.powi(2);
        let rigid_ke = rigid_translation + rigid_rotation;
        work += rigid_ke - last_rigid_ke - rigid_injection_step;
        mass_injection_energy += rigid_injection_step;
        rigid_mass_injection_energy += rigid_injection_step;
        last_rigid_ke = rigid_ke;
        if step % interval == 0 || step == steps {
            let mut kinetic = rigid_translation;
            let mut rotation_energy = rigid_rotation;
            let mut max_free = 0_f64;
            for &n in &model.free_nodes {
                kinetic += 0.5 * masses[n][0] * velocity[n][..3].iter().map(|v| v * v).sum::<f64>();
                rotation_energy +=
                    0.5 * masses[n][1] * velocity[n][3..].iter().map(|v| v * v).sum::<f64>();
                max_free = max_free.max(
                    (0..3)
                        .map(|d| displacement[n][d].powi(2))
                        .sum::<f64>()
                        .sqrt(),
                );
            }
            let internal = states
                .iter()
                .map(|s| s.material_work + s.stabilization.internal_work.iter().sum::<f64>())
                .sum::<f64>();
            let damping = states
                .iter()
                .map(|s| s.stabilization.damping_work)
                .sum::<f64>();
            let mut momentum = [0.; 3];
            for &n in &model.free_nodes {
                for d in 0..3 {
                    momentum[d] += masses[n][0] * velocity[n][d];
                }
            }
            for body in 0..2 {
                for d in 0..3 {
                    momentum[d] +=
                        rigid_mass_inertia[body][0] * boundary.velocity[&(1053 + body)][d];
                }
            }
            let mass = masses.iter().map(|m| m[0]).sum::<f64>()
                + rigid_mass_inertia.iter().map(|m| m[0]).sum::<f64>();
            history.push(Sample {
                time,
                momentum,
                rigid_impulse,
                rigid_rotation: std::array::from_fn(|i| boundary.rotation[&(1053 + i)]),
                primary_displacement: std::array::from_fn(|i| {
                    std::array::from_fn(|d| {
                        boundary.position[&(1053 + i)][d] - model.rigid_center[i][d]
                    })
                }),
                primary_velocity: std::array::from_fn(|i| boundary.velocity[&(1053 + i)]),
                mass,
                added_mass: mass - model.total_mass,
                rigid_mass_inertia,
                mass_injection_energy,
                rigid_mass_injection_energy,
                kinetic,
                rotation_energy,
                internal,
                plastic_work: states.iter().map(|s| s.plastic_work).sum(),
                damping,
                external_work: work,
                energy_residual: work + mass_injection_energy
                    - kinetic
                    - rotation_energy
                    - internal
                    - damping,
                max_free_displacement: max_free,
                deleted_shells: states
                    .iter()
                    .filter(|s| s.section.deleted_at.is_some())
                    .count(),
            });
        }
    }
    let final_boundary = model.boundary(end)?;
    for &n in final_boundary.position.keys() {
        for d in 0..3 {
            velocity[n][d] = final_boundary.velocity[&n][d];
            velocity[n][d + 3] = final_boundary.angular_velocity[&n][d];
        }
    }
    let result = Run {
        verified: false,
        dt,
        end,
        steps,
        shells: shells.len(),
        free_spatial_dofs: model.free_nodes.len() * 6,
        evaluated_shell_updates,
        final_position: model.nodes.keys().map(|&n| (n, position[n])).collect(),
        final_velocity: model.nodes.keys().map(|&n| (n, velocity[n])).collect(),
        final_shell_state: model.shells.keys().copied().zip(states).collect(),
        physical_history: history.iter().map(super::observation::channels).collect(),
        history,
    };
    validate_final_state(model, &result)?;
    Ok(result)
}

/// Checks full spatial coverage and final prescribed constraints.
/// This is a state-integrity check; it does not establish temporal/parity success.
///
/// # Errors
/// Rejects incomplete, nonfinite or constraint-violating native states.
pub fn validate_final_state(model: &Model, run: &Run) -> Result<(), String> {
    if run.steps == 0
        || run.evaluated_shell_updates != run.steps * model.shells.len()
        || run.final_position.keys().ne(model.nodes.keys())
        || run.final_velocity.keys().ne(model.nodes.keys())
        || run.final_shell_state.keys().ne(model.shells.keys())
        || run
            .final_position
            .values()
            .flatten()
            .any(|v| !v.is_finite())
        || run
            .final_velocity
            .values()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("incomplete or nonfinite tube spatial state".into());
    }
    let boundary = model.boundary(run.end)?;
    for (&n, p) in &boundary.position {
        if run.final_position[&n] != *p {
            return Err(format!("tube final rigid position violated at node {n}"));
        }
        for d in 0..3 {
            if run.final_velocity[&n][d] != boundary.velocity[&n][d]
                || run.final_velocity[&n][d + 3] != boundary.angular_velocity[&n][d]
            {
                return Err(format!("tube final rigid velocity violated at node {n}"));
            }
        }
    }
    for state in run.final_shell_state.values() {
        let section = &state.section;
        if !state.material_work.is_finite()
            || !state.plastic_work.is_finite()
            || !section.thickness.is_finite()
            || section.thickness <= 0.
            || section
                .membrane
                .iter()
                .chain(&section.bending)
                .chain(&section.transverse)
                .chain(&state.stabilization.stress)
                .any(|x| !x.is_finite())
            || section.points.iter().any(|p| {
                !p.material.plastic_strain.is_finite()
                    || !p.material.filtered_rate.is_finite()
                    || p.material
                        .stress
                        .iter()
                        .chain(&p.material.strain)
                        .chain(&p.transverse)
                        .any(|x| !x.is_finite())
            })
        {
            return Err("nonfinite or collapsed tube final shell state".into());
        }
    }
    Ok(())
}

/// Sum internal nodal loads, including their lever arms about a rigid primary.
fn rigid_resultant<'a>(
    nodes: impl IntoIterator<Item = &'a usize>,
    position: &[[f64; 3]],
    force: &[[f64; 6]],
    center: [f64; 3],
) -> [f64; 6] {
    let mut result = [0.; 6];
    for &n in nodes {
        let r: [f64; 3] = std::array::from_fn(|d| position[n][d] - center[d]);
        for d in 0..3 {
            result[d] += force[n][d];
            let a = (d + 1) % 3;
            let b = (d + 2) % 3;
            result[d + 3] += force[n][d + 3] + r[a] * force[n][b] - r[b] * force[n][a];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_state_rejects_omitted_nodes_shells_and_broken_rigid_constraints() {
        let model = Model::original().unwrap();
        let mut result = run(&model, 1e-7, 1e-7).unwrap();
        assert_eq!(result.final_shell_state.len(), 1000);
        assert_eq!(result.evaluated_shell_updates, 1000);
        let n = model.free_nodes[0];
        let p = result.final_position.remove(&n).unwrap();
        assert!(validate_final_state(&model, &result).is_err());
        result.final_position.insert(n, p);
        result.final_velocity.get_mut(&n).unwrap()[0] = f64::NAN;
        assert!(validate_final_state(&model, &result).is_err());
        result.final_velocity.get_mut(&n).unwrap()[0] = 0.;
        let id = *model.shells.keys().next().unwrap();
        let state = result.final_shell_state.remove(&id).unwrap();
        assert!(validate_final_state(&model, &result).is_err());
        result.final_shell_state.insert(id, state);
        result.final_velocity.get_mut(&1053).unwrap()[2] = 0.;
        assert!(validate_final_state(&model, &result).is_err());
        result.final_velocity.get_mut(&1053).unwrap()[2] =
            model.boundary(1e-7).unwrap().velocity[&1053][2];
        validate_final_state(&model, &result).unwrap();
        result.evaluated_shell_updates -= 1;
        assert!(validate_final_state(&model, &result).is_err());
    }
    #[test]
    fn rigid_resultant_includes_lever_arm_and_nodal_couple() {
        let force = [[2., -3., 5., 7., 11., -13.]];
        assert_eq!(
            rigid_resultant(&[0], &[[4., 6., 8.]], &force, [3., 4., 5.]),
            [2., -3., 5., 26., 12., -20.]
        );
        // Translating both the load and its primary leaves the moment invariant.
        assert_eq!(
            rigid_resultant(&[0], &[[14., 16., 18.]], &force, [13., 14., 15.]),
            [2., -3., 5., 26., 12., -20.]
        );
    }
}
