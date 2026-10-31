//! Admits the full original LAW49 axisymmetric ALE mesh without claiming parity.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/law49_damping.rs"]
mod damping;
#[path = "../bin/support/law49_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/law49_element.rs"]
mod element;
#[path = "../bin/support/law49_grid.rs"]
mod grid;
#[path = "../bin/support/law49_material.rs"]
mod material;
#[path = "../bin/support/law49_momentum.rs"]
mod momentum;
#[path = "../bin/support/law49_ale.rs"]
mod native;
#[path = "../bin/support/law49_state.rs"]
mod state;
#[path = "../bin/support/law49_transport.rs"]
mod transport;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let dt: f64 = dt.parse().map_err(|_| "invalid timestep")?;
        let compatible = match std::env::args().nth(3).as_deref() {
            None => false,
            Some("--compatible") => true,
            Some(_) => return Err("unknown force formulation argument".into()),
        };
        let solution = if compatible {
            dynamics::solve_compatible(&model, dt, 0.1)?
        } else {
            dynamics::solve(&model, dt, 0.1)?
        };
        // An optional second argument extracts one original physical history
        // from native samples without reading reference response values.
        let selected_history = std::env::args()
            .nth(2)
            .map(|name| {
                let values = solution
                    .samples
                    .iter()
                    .map(|sample| {
                        sample
                            .channel(&name)
                            .filter(|v| v.is_finite())
                            .map(|value| [sample.time, value])
                            .ok_or_else(|| format!("unmapped or nonfinite native history {name}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok::<_, String>(serde_json::json!({"name":name,"values":values}))
            })
            .transpose()?;
        println!(
            "{}",
            serde_json::to_string(
                &serde_json::json!({"verified":false,"dt":dt,"compatible_forces":compatible,"solution":solution,"selected_history":selected_history})
            )
            .map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let mesh = grid::Grid::new(&model)?;
    let mut velocity: Vec<_> = mesh
        .node_ids
        .iter()
        .map(|id| model.initial_velocity[id])
        .collect();
    mesh.constrain_material(&mut velocity)?;
    let mesh_velocity = mesh.velocity(&mesh.reference, &velocity, &mut velocity.clone(), 0.001)?;
    let convection = transport::Transport::new(&model)?;
    let volumes = convection.volumes(&mesh.reference)?;
    let fluxes = convection.fluxes(&mesh.reference, &velocity, &mesh_velocity)?;
    let densities: Vec<_> = model
        .elements
        .iter()
        .map(|e| if e.part == 4 { 8.93000031 } else { 8.93 })
        .collect();
    let masses: Vec<_> = volumes.iter().zip(&densities).map(|(v, d)| v * d).collect();
    let transported_mass = convection.advance(&masses, &densities, &fluxes, 0.001, 1.)?;
    let index: std::collections::BTreeMap<_, _> = mesh
        .node_ids
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i))
        .collect();
    let mut initial_momentum = Vec::new();
    let mut initial_elements = Vec::new();
    for (e, &density) in model.elements.iter().zip(&densities) {
        let x = e.nodes.map(|n| {
            let p = model.nodes[&n];
            [p[1], p[2]]
        });
        let v = e.nodes.map(|n| {
            let p = velocity[index[&n]];
            [p[1], p[2]]
        });
        let w = e.nodes.map(|n| {
            let p = mesh_velocity[index[&n]];
            [p[1], p[2]]
        });
        let g = element::Geometry::new(x)?;
        let k = element::kinematics(x, v, w, 0.001)?;
        let m = material::Material::original(&model, e.part)?;
        let zero = m.update(material::State::default(), [0.; 6], density)?;
        let damp = damping::evaluate(
            x,
            v,
            k.strain_increment.map(|e| e / 0.001),
            density,
            zero.sound_speed,
        )?;
        let rotated = element::rotate_stress([0.; 6], k.rotation_increment)?;
        initial_elements.push(serde_json::json!({"id":e.id,"geometry":g,"masses":g.nodal_masses(density)?,"kinematics":k,"zero_stress_residual":g.residual(rotated,[0.;6],0.)?,"damping":damp}));
        initial_momentum.push(momentum::residual(
            x,
            v,
            w,
            momentum::Parameters {
                density,
                viscosity: 0.,
                length: momentum::characteristic_length(x)?,
            },
        )?);
    }
    let materials = [
        material::Material::original(&model, 4)?,
        material::Material::original(&model, 5)?,
    ];
    let mut initial_material = Vec::new();
    for m in &materials {
        initial_material.push(m.update(
            material::State::default(),
            [0.; 6],
            m.reference_density,
        )?);
    }
    let cells = state::Cells {
        mass: masses.clone(),
        internal_energy: vec![0.; masses.len()],
        material: vec![material::State::default(); masses.len()],
    };
    let transported = cells.transport(&cells, &convection, &volumes, &volumes, &fluxes, 0.001)?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "verified": false,
            "stage": "model_admission_only",
            "end": native::END,
            "model": model,
        "initial_grid_velocity": mesh_velocity,
        "transport_element_ids": convection.element_ids,
        "initial_scalar_mass_transfer": transported_mass,
        "diagnostic_momentum_residual": initial_momentum,
        "materials": materials,
        "initial_material": initial_material,
        "initial_elements": initial_elements,
        "initial_transported_state": transported,
        }))
        .map_err(|e| e.to_string())?
    );
    Ok(())
}
