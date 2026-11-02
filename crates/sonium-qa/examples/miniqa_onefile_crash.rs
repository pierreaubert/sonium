//! Original onefile mesh initialization; full transient parity remains pending.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/onefile_model.rs"]
mod model;
#[path = "../bin/support/onefile_run.rs"]
mod simulation;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--contact-controls"] {
        return contact_controls();
    }
    if args.first().is_some_and(|v| v == "--run") {
        if args.len() > 7 {
            return Err("expected --run dt [output_interval] [midpoint] [centered-contact] [centered-hourglass] [midpoint-hourglass]".into());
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
        let mut midpoint = false;
        let mut centered_contact = false;
        let mut centered_hourglass = false;
        let mut midpoint_hourglass = false;
        for flag in args.iter().skip(3) {
            match flag.as_str() {
                "midpoint" if !midpoint => midpoint = true,
                "centered-contact" if !centered_contact => centered_contact = true,
                "centered-hourglass" if !centered_hourglass => centered_hourglass = true,
                "midpoint-hourglass" if !midpoint_hourglass => midpoint_hourglass = true,
                _ => return Err("unknown or repeated integration variant flag".into()),
            }
        }
        return run(
            dt,
            output_interval,
            midpoint,
            centered_contact,
            centered_hourglass,
            midpoint_hourglass,
        );
    }
    if !args.is_empty() {
        return Err("expected no arguments or --run dt [output_interval] [midpoint] [centered-contact] [centered-hourglass] [midpoint-hourglass]".into());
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

// Isolated operator controls are explicitly separate from the full-case run.
fn contact_controls() -> Result<(), String> {
    let mut controls = Vec::new();
    for (label, speed) in [
        ("rest", 0.),
        ("closing", -1.),
        ("opening", 1.),
        ("fast_closing", -10.),
    ] {
        let mut state = model::State::original()?;
        let nodes = state.model.quads[0].nodes;
        state.model.quads.truncate(1);
        for (_, velocity) in state.velocity.iter_mut() {
            *velocity = [0.; 6];
        }
        let secondary = [5., 80.75, 5.];
        state.position.insert(849, secondary);
        state.velocity.insert(849, [0., speed, 0., 0., 0., 0.]);
        let mut force = state
            .model
            .nodes
            .keys()
            .map(|&node| (node, [0.; 6]))
            .collect();
        let accounting = state.add_self_contact(&mut force)?;
        if accounting.active_pairs != 1 {
            return Err("contact control must isolate one active original pair".into());
        }
        controls.push(serde_json::json!({
            "label":label,
            "input":{
                "master":nodes.map(|node|state.position[&node]),
                "master_velocity":([[0.;3];4]),
                "secondary":secondary,"secondary_velocity":[0.,speed,0.],
                "secondary_mass":state.acceleration_mass[&849][0],
                "gap":1.5,"stiffness":1.5*199355.,
            },
            "native":{
                "secondary_force":[force[&849][0],force[&849][1],force[&849][2]],
                "master_forces":nodes.map(|node|[force[&node][0],force[&node][1],force[&node][2]]),
                "normal_dissipation":accounting.normal_dissipation,
            },
        }));
    }
    println!(
        "{}",
        serde_json::json!({
            "verified":false,"stage":"isolated original-face TYPE7 operator controls; not a full-case run",
            "case":"onefile_rad","quadratic_damping_ratio":model::State::TYPE7_QUADRATIC_DAMPING_RATIO,
            "controls":controls,
        })
    );
    Ok(())
}

fn run(
    dt: f64,
    output_interval: f64,
    midpoint: bool,
    centered_contact: bool,
    centered_hourglass: bool,
    midpoint_hourglass: bool,
) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut output = std::io::BufWriter::new(stdout.lock());
    simulation::run(
        dt,
        output_interval,
        midpoint,
        centered_contact,
        centered_hourglass,
        midpoint_hourglass,
        &mut output,
    )?;
    output.flush().map_err(|error| error.to_string())
}
