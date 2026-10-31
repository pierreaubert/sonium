//! Reports full spatial admission of the original Python-driven tube.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/python_tube.rs"]
mod native;
fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|s| s == "--gate") {
        let result = native::gate::run()?;
        println!(
            "QA_RESULT: {}",
            result.to_json_line().map_err(|e| e.to_string())?
        );
        return result.release_eligible().map_err(|e| e.to_string());
    }
    if args.get(1).is_some_and(|s| s == "--simulate") {
        let dt = args
            .get(2)
            .ok_or("missing dt")?
            .parse::<f64>()
            .map_err(|e| e.to_string())?;
        let end = args
            .get(3)
            .ok_or("missing end")?
            .parse::<f64>()
            .map_err(|e| e.to_string())?;
        let run = native::dynamics::run(&model, dt, end)?;
        println!(
            "{}",
            serde_json::to_string(&run).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let (initial_stiffness, target_squared) = native::mass_scaling::original(&model)?;
    let initial_added_mass: f64 = model
        .nodal_mass
        .iter()
        .map(|(&n, &m)| {
            native::mass_scaling::augment(m, initial_stiffness[n][0], target_squared) - m
        })
        .sum();
    let mut qeph_area = 0.;
    let mut warped_shells = 0;
    let mut projection_rest_error = 0_f64;
    for nodes in model.shells.values() {
        let frame = native::frame::Frame::new(nodes.map(|n| model.nodes[&n]))?;
        let local = frame.local;
        let rest = frame.global_dofs(frame.local_dofs([0.; 24]));
        for value in rest {
            projection_rest_error = projection_rest_error.max(value.abs());
        }
        if frame.center.iter().any(|v| !v.is_finite()) || frame.area <= 0. {
            return Err("invalid original tube frame".into());
        }
        let projection = native::projection::project(local, [0.; 24])?;
        warped_shells += usize::from(projection.warped);
        for value in projection.velocity.iter().chain(&projection.drilling) {
            projection_rest_error = projection_rest_error.max(value.abs());
        }
        let op = native::qeph::Operators::new(local)?;
        let rates = op.rates([0.; 24])?;
        let drilling = native::drilling::Operators::new(local)?.rates(
            projection.velocity,
            projection.drilling,
            rates.hourglass,
        )?;
        for value in drilling
            .membrane
            .iter()
            .chain(&drilling.ksi)
            .chain(&drilling.eta)
            .chain(std::iter::once(&drilling.spin))
        {
            projection_rest_error = projection_rest_error.max(value.abs());
        }
        let _forces = op.forces(rates.constant, rates.hourglass)?;
        let composed = native::kinematics::Operators::new(local)?;
        let composed_rates = composed.rates([0.; 24])?;
        let composed_forces = composed.forces([0.; 25])?;
        for value in composed_rates.iter().chain(&composed_forces) {
            projection_rest_error = projection_rest_error.max(value.abs());
        }
        let mut stabilization_state = native::stabilization::State::default();
        let stabilization = native::stabilization::Stabilization::original(local)?.advance(
            &mut stabilization_state,
            native::stabilization::Increment {
                rate: [0.; 6],
                dt: 1e-7,
                membrane: [0.; 3],
                bending: [0.; 3],
                yield_stress: 400.,
                plastic_factor: [1.; 2],
                active: true,
            },
        )?;
        for value in stabilization.elastic.iter().chain(&stabilization.damping) {
            projection_rest_error = projection_rest_error.max(value.abs());
        }
        qeph_area += composed.area;
    }
    let material = native::material::Material::original(&model)?;
    let mut rest_material = native::material::State::default();
    let rest_update = material.update(
        &mut rest_material,
        [0.; 3],
        native::material::shell_rate([0.; 3], [0.; 3], 3.)?,
        1e-7,
    )?;
    let final_boundary = model.boundary(native::END)?;
    let failure = native::failure::Failure::original(&model)?;
    let mut rest_section = native::section::Section::default();
    rest_section.advance(
        &material,
        &failure,
        native::section::Increment {
            membrane: [0.; 3],
            curvature: [0.; 3],
            transverse: [0.; 2],
            characteristic_length: 5.,
            time: 0.,
            dt: 1e-7,
        },
    )?;
    let mut rest_element = native::element::State::default();
    let rest_element_forces = rest_element.advance(
        &material,
        &failure,
        native::element::Increment {
            local: [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]],
            velocity: [0.; 24],
            dt: 1e-7,
            time: 0.,
            characteristic_length: 5.,
        },
    )?;
    let mut rest_state = native::failure::State::default();
    let rest_force_scale = failure.update(&mut rest_state, [0.; 3], [0.; 3], 5., 0., 1e-7)?;
    let motion = (0..=150)
        .map(|i| native::motion(native::END * i as f64 / 150.))
        .collect::<Result<Vec<_>, _>>()?;
    println!(
        "{}",
        serde_json::json!({"verified":false,"initial_added_mass":initial_added_mass,"mass_target_squared":target_squared,"end":native::END,"model":model,"motion":motion,"failure":failure,"rest_force_scale":rest_force_scale,"final_boundary":final_boundary,"rest_material":rest_material,"rest_update":rest_update,"rest_section":rest_section,"rest_element":rest_element,"rest_element_forces":rest_element_forces,"qeph_base_area":qeph_area,"warped_shells":warped_shells,"projection_rest_error":projection_rest_error})
    );
    Ok(())
}
