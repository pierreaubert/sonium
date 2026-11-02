//! Shared full-duration driver for original onefile diagnostics and qualification.

// Rust guideline compliant 2026-02-21
use super::model;
use std::io::Write;

pub(super) fn run(
    dt: f64,
    output_interval: f64,
    midpoint: bool,
    centered_contact: bool,
    centered_hourglass: bool,
    midpoint_hourglass: bool,
    output: &mut impl Write,
) -> Result<(), String> {
    let mut s = model::State::original()?;
    s.midpoint_material = midpoint;
    s.centered_contact_damping = centered_contact;
    s.centered_hourglass_damping = centered_hourglass;
    s.midpoint_hourglass_history = midpoint_hourglass;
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
    writeln!(
        output,
        "{}",
        serde_json::json!({"verified":false,"stage":"full-duration diagnostic; history parity pending",
        "end":s.model.end,"dt":dt,"material_strain_epoch":if midpoint {"completed drift midpoint"} else {"source endpoint correction"},"steps":count,"startup_previous_dt":0.,
        "output_interval":output_interval,"output_stride":stride,
        "type7_quadratic_damping_ratio":model::State::TYPE7_QUADRATIC_DAMPING_RATIO,
        "contact_velocity_epoch":if centered_contact {"predicted current time"} else {"stored previous halfstep"},
        "contact_velocity_constraints":"original fixed supports",
        "hourglass_velocity_epoch":if centered_hourglass {"predicted current time"} else {"stored previous halfstep"},
        "hourglass_velocity_constraints":"original fixed supports",
        "hourglass_elastic_history_epoch":if midpoint_hourglass {"completed drift midpoint"} else {"source endpoint"},
        "hourglass_physical_work_rule":if centered_hourglass {"elastic drift mean + trapezoidal current-time quadratic power"} else {"elastic drift mean + drift quadratic power"},
        "shell_npt3_rule":s.layers[0].points.iter().map(|p|[p.z,p.weight,p.moment_weight]).collect::<Vec<_>>(),
        "observation_phase":"after constrained acceleration, before motion",
        "part_observation_phase":"after constitutive update, before wall projection",
        "membrane_transverse_motion_correction":if midpoint {"none; strain evaluated at drift midpoint"} else {"CDEFO3 IHBE<=1"},
        "shell_frame":"CNVEC3 ISHFRAM=2 /SHFRA/V4",
        "global_velocity_centering":"stored + previous_dt/2 * acceleration",
        "startup_source_traced":true,"startup_external_parity_verified":false,"nodes":s.model.nodes.len(),"shells":s.model.quads.len()})
    ).map_err(|error|error.to_string())?;
    let mut previous_wall_velocity = 10.;
    let mut maximum_pairs = 0;
    let mut wall_impulses = [[0.; 3]; 4];
    for step in 0..=count as usize {
        // Fine validation runs contain millions of steps. Derive the output
        // clock from the integer count so accumulation cannot shift END.
        let time = step as f64 * dt;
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
            writeln!(
        output,
                "{}",
                serde_json::json!({"time":time,"step":step,
                "observation":observation,
                "wall_master_position":s.position[&850],"wall_master_velocity":s.velocity[&850],
                "rigid_master_position":s.position[&851],"rigid_master_velocity":s.velocity[&851],
                "internal_energy":s.internal_energy.iter().sum::<f64>(),
                "plastic_work":s.plastic_work.iter().sum::<f64>(),
                "hourglass_work":s.hourglass_work.iter().sum::<f64>(),
                "hourglass_physical_work":s.hourglass_physical_work.iter().sum::<f64>(),
                "hourglass_viscous_work":s.hourglass_viscous_work(),
                "contact_energy":report.contact.elastic_energy,"active_pairs":report.contact.active_pairs,
                "contact_work_diagnostic":s.contact_work,
                "stationary_wall_reported_work":s.stationary_wall_reported_work,
                "stationary_wall_predicted_kinetic_loss":s.stationary_wall_predicted_kinetic_loss,
                "moving_wall_predicted_kinetic_work":s.moving_wall_predicted_kinetic_work,
                "wall_constraint_predictor_work":s.wall_constraint_predictor_work,
                "constraint_physical_work":s.constraint_physical_work,
                "moving_wall_reported_work":s.moving_wall_reported_work,
                "rigid_wall_reported_work":s.moving_wall_reported_work
                    + s.stationary_wall_reported_work.iter().sum::<f64>(),
                "maximum_pairs":maximum_pairs,"wall_impulses":wall_impulses})
            ).map_err(|error|error.to_string())?;
        }
        // Finish constitutive/output work at END without advancing beyond it.
        if step == count as usize {
            break;
        }
        previous_wall_velocity = s.complete_step(prepared)?.wall_predictor;
    }
    Ok(())
}
