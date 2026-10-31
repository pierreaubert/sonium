//! Original onefile mesh initialization; full transient parity remains pending.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/onefile_model.rs"]
mod model;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|v| v == "--run") {
        if args.len() > 3 {
            return Err("expected --run dt [output_interval]".into());
        }
        let dt = args
            .get(1)
            .ok_or("--run requires timestep")?
            .parse::<f64>()
            .map_err(|e| e.to_string())?;
        // Dense history output resolves transients between the original TH samples.
        let output_interval = args
            .get(2)
            .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
            .transpose()?
            .unwrap_or(0.001);
        return run(dt, output_interval);
    }
    if !args.is_empty() {
        return Err("expected no arguments or --run dt [output_interval]".into());
    }
    let mut s = model::State::original()?;
    let initial_acceleration = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
    let initial_observation = s.observe_centered_globals(&initial_acceleration, 0.)?;
    s.project_constraints()?;
    let mut force = s.shell_forces(1e-4)?;
    let contact = s.add_self_contact(&mut force)?;
    let mut acceleration = s.acceleration_with_wall_reaction(&force)?;
    let initial_wall_impulse = s.project_moving_wall(&mut acceleration, 1e-4, 1e-4, 1e-4, 10.)?;
    let stationary_impulses = s.project_stationary_walls(&mut acceleration, 1e-4, 1e-4)?;
    let peak_force = force
        .values()
        .flatten()
        .map(|v| v.abs())
        .fold(0_f64, f64::max);
    println!(
        "{}",
        serde_json::json!({"verified":false,"stage":"native initialization and initial shell assembly",
        "initial_peak_shell_force":peak_force,"evaluated_shell_updates":s.model.quads.len(),
        "acceleration_nodes":acceleration.len(),
        "initial_trial_wall_impulse":initial_wall_impulse,
        "initial_trial_stationary_impulses":stationary_impulses,
        "initial_self_contact_pairs":contact.active_pairs,
        "initial_observation":initial_observation,
        "nodes":s.model.nodes.len(),"shells":s.geometry.len(),"layer_states":s.layers.len(),"materials":s.materials.len(),
        "mass_nodes":s.acceleration_mass.len(),"velocity_nodes":s.velocity.len(),
        "independent_dofs":s.independent_dofs.len(),"rigid_mass":s.rigid_mass,"end":s.model.end})
    );
    Ok(())
}

fn run(dt: f64, output_interval: f64) -> Result<(), String> {
    let mut s = model::State::original()?;
    if !dt.is_finite() || dt <= 0. || dt > s.model.end {
        return Err("invalid full-duration timestep".into());
    }
    let count = (s.model.end / dt).round();
    if (count * dt - s.model.end).abs() > 1e-10 || count > usize::MAX as f64 {
        return Err("timestep must divide the original end time".into());
    }
    let sample_steps = (output_interval / dt).round();
    if !output_interval.is_finite()
        || output_interval < dt
        || output_interval > s.model.end
        || (sample_steps * dt - output_interval).abs() > 1e-10
    {
        return Err("output interval must be a positive integer multiple of dt within END".into());
    }
    let stride = sample_steps as usize;
    println!(
        "{}",
        serde_json::json!({"verified":false,"stage":"full-duration diagnostic; history parity pending",
        "end":s.model.end,"dt":dt,"steps":count,"startup_previous_dt":0.,
        "output_interval":output_interval,"output_stride":stride,
        "observation_phase":"after constrained acceleration, before motion",
        "part_observation_phase":"after constitutive update, before wall projection",
        "membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
        "shell_frame":"CNVEC3 ISHFRAM=2 /SHFRA/V4",
        "global_velocity_centering":"stored + previous_dt/2 * acceleration",
        "startup_source_traced":true,"startup_external_parity_verified":false,"nodes":s.model.nodes.len(),"shells":s.model.quads.len()})
    );
    let mut previous_wall_velocity = 10.;
    let mut time = 0.;
    let mut maximum_pairs = 0;
    let mut wall_impulses = [[0.; 3]; 4];
    for step in 0..=count as usize {
        let previous_dt = if step == 0 { 0. } else { dt };
        let write_history = step % stride == 0 || step == count as usize;
        let prepared = s
            .prepare_step(dt, previous_dt, previous_wall_velocity, write_history)
            .map_err(|e| format!("onefile cycle {step}, time {time}: {e}"))?;
        let report = &prepared.report;
        maximum_pairs = maximum_pairs.max(report.contact.active_pairs);
        for (total, impulse) in wall_impulses.iter_mut().zip(report.wall_impulses) {
            for d in 0..3 {
                total[d] += impulse[d];
            }
        }
        if write_history {
            let observation = s.observe_centered_globals(&prepared.acceleration, previous_dt)?;
            println!(
                "{}",
                serde_json::json!({"time":time,"step":step,
                "observation":observation,
                "wall_master_position":s.position[&850],"wall_master_velocity":s.velocity[&850],
                "rigid_master_position":s.position[&851],"rigid_master_velocity":s.velocity[&851],
                "internal_energy":s.internal_energy.iter().sum::<f64>(),
                "plastic_work":s.plastic_work.iter().sum::<f64>(),
                "hourglass_work":s.hourglass_work.iter().sum::<f64>(),
                "contact_energy":report.contact.elastic_energy,"active_pairs":report.contact.active_pairs,
                "contact_work_diagnostic":s.contact_work,
                "stationary_wall_reported_work":s.stationary_wall_reported_work,
                "stationary_wall_predicted_kinetic_loss":s.stationary_wall_predicted_kinetic_loss,
                "moving_wall_predicted_kinetic_work":s.moving_wall_predicted_kinetic_work,
                "moving_wall_reported_work":s.moving_wall_reported_work,
                "rigid_wall_reported_work":s.moving_wall_reported_work
                    + s.stationary_wall_reported_work.iter().sum::<f64>(),
                "maximum_pairs":maximum_pairs,"wall_impulses":wall_impulses})
            );
        }
        // Finish constitutive/output work at END without advancing beyond it.
        if step == count as usize {
            break;
        }
        previous_wall_velocity = s.complete_step(prepared)?.wall_predictor;
        time += dt;
    }
    Ok(())
}
