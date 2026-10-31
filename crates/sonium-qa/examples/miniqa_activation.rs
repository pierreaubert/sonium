//! Original ACTIV event admission; full spatial dynamics are not yet a parity gate.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/activation_contact.rs"]
mod contact;
#[path = "../bin/support/activation_contact_force.rs"]
mod contact_force;
#[path = "../bin/support/activation_contact_search.rs"]
mod contact_search;
#[path = "../bin/support/activation_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/activation_element.rs"]
mod element;
#[path = "../bin/support/activation_energy.rs"]
mod energy;
#[path = "../bin/support/activation_eos.rs"]
mod eos;
#[path = "../bin/support/activation_events.rs"]
mod events;
#[path = "../bin/support/activation_hourglass.rs"]
mod hourglass;
#[path = "../bin/support/activation_material.rs"]
mod material;
#[path = "../bin/support/activation_model.rs"]
mod model;
#[path = "../bin/support/activation_viscosity.rs"]
mod viscosity;
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|s| s == "--run") {
        if args.len() != 2 {
            return Err("usage: miniqa_activation --run <dt>".into());
        }
        let dt = args[1].parse::<f64>().map_err(|e| e.to_string())?;
        println!(
            "{}",
            serde_json::to_string(&dynamics::run(dt)?).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let spatial = model::Model::original()?;
    let contacts = contact::original(&spatial)?;
    let materials = (1..=3)
        .map(|part| material::Material::original(&spatial, part))
        .collect::<Result<Vec<_>, _>>()?;
    let rest = materials
        .iter()
        .map(|m| m.update(&material::State::default(), [0.; 6], 1e-3, true))
        .collect::<Result<Vec<_>, _>>()?;
    let eos = (1..=3)
        .map(|part| eos::Eos::original(&spatial, part))
        .collect::<Result<Vec<_>, _>>()?;
    let rest_eos = eos
        .iter()
        .map(|e| {
            Ok((
                e.predict(1., 1., 0., true)?,
                e.correct(1., 1., 0., 0., true)?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let viscosities = (1..=3)
        .map(|part| viscosity::Viscosity::original(&spatial, part))
        .collect::<Result<Vec<_>, _>>()?;
    let rest_coupled = materials
        .iter()
        .zip(&eos)
        .zip(&viscosities)
        .map(|((material, eos), viscosity)| {
            viscosity::update(
                material,
                eos,
                viscosity,
                &material::State::default(),
                &energy::Increment {
                    active: true,
                    dt: 1e-3,
                    reference_volume: 1.,
                    volume: 1.,
                    volume_change: 0.,
                    energy: 0.,
                    old_viscosity: 0.,
                    new_viscosity: 0.,
                    pressure_shift: eos.pressure_shift,
                    old_stress: [0.; 6],
                    new_deviator: [0.; 6],
                    strain_rate: [0.; 6],
                },
                [1., 1., 0.],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut controller = events::Controller::original()?;
    let dt = 0.001;
    let initial_contact = contact_search::initial(&spatial, &contacts, dt)?;
    let mut contact_state = contact_search::State::new(&spatial, &contacts)?;
    let coordinates = spatial
        .nodes
        .iter()
        .map(|(&n, p)| (n, [p[1], p[2]]))
        .collect();
    contact_state.advance(&contacts, &coordinates, &spatial.nodal_mass, 0., dt)?;
    let element_admission = spatial
        .quads
        .iter()
        .map(|quad| {
            let position = quad.nodes.map(|id| {
                let p = spatial.nodes[&id];
                [p[1], p[2]]
            });
            let velocity = quad.nodes.map(|id| spatial.initial_velocity[&id]);
            let old = element::State {
                material: material::State::default(),
                stress: [0.; 6],
                energy: 0.,
                volume: quad.volume_per_radian,
                bulk_pressure: 0.,
            };
            let part = quad.part - 1;
            let update = element::update(
                &materials[part],
                &eos[part],
                &viscosities[part],
                element::Step {
                    old: &old,
                    position,
                    velocity,
                    reference_volume: quad.volume_per_radian,
                    dt,
                    active: true,
                },
            )?;
            Ok((quad.id, update))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
    let mut transitions = Vec::new();
    for step in 0..=1017 {
        let time = step as f64 * dt;
        if let Some(event) = controller.apply(time)? {
            transitions.push(event);
        }
        controller.observe(time, dt)?;
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"event_only":true,"model":spatial,"contacts":contacts,"initial_contact":initial_contact,"contact_state":contact_state,"materials":materials,"eos":eos,"rest_eos":rest_eos,"rest_material":rest,"rest_coupled":rest_coupled,"element_admission":element_admission,"initial_kinetic_energy":spatial.initial_kinetic_energy(),"end":1.017,"dt":dt,"transitions":transitions,"unselected_element_remains_enabled":controller.element_enabled(905),"controller":controller})
    );
    Ok(())
}
