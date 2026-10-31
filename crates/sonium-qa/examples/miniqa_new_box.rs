//! Reports full model admission; this diagnostic never claims native parity.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/new_box.rs"]
mod new_box;

fn main() -> Result<(), String> {
    if let Some(value) = std::env::args().nth(1) {
        let dt = value.parse::<f64>().map_err(|_| "invalid time step")?;
        let case = match std::env::args().nth(2).as_deref() {
            None | Some("brick") => new_box::Case::Brick,
            Some("shell") => new_box::Case::Shell,
            _ => return Err("expected brick or shell".into()),
        };
        let result = new_box::dynamics::solve(case, dt)?;
        println!(
            "{}",
            serde_json::to_string(&result).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    for case in [new_box::Case::Brick, new_box::Case::Shell] {
        let model = new_box::Model::original(case)?;
        let mass = model.mass_properties()?;
        let conditions = model.conditions()?;
        let mut pair_state = new_box::contact::FrictionState::default();
        let separated_pair = new_box::contact::response(
            new_box::contact::PairInput {
                normal: [0., 1., 0.],
                relative_velocity: [0.; 3],
                secondary_mass: 1.,
                master_stiffness: 1.,
                secondary_stiffness: 1.,
                gap: 1.,
                overlap: -1.,
                friction: 0.4,
                formulation: 2,
                friction_dt: 0.000025,
            },
            &mut pair_state,
        )?;
        let initial_pairs = conditions
            .contacts
            .iter()
            .map(|contact| {
                new_box::search::Search::new(contact, &model.nodes)?
                    .pairs(contact, &model.nodes)
                    .map(|pairs| pairs.len())
            })
            .collect::<Result<Vec<_>, String>>()?;
        let foam = model.foam()?;
        let mut foam_state = foam.initial_state();
        let foam_rest_stress = foam.update(&mut foam_state, [0.; 6], 0.)?;
        let mut bricks = model.brick_system()?;
        let zero = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        let rest_force = bricks.update(&zero, &zero, 0.000025)?;
        let mut interfaces = model.interfaces()?;
        let assembled_contacts = interfaces
            .iter_mut()
            .map(|i| i.assemble(&model.nodes, &zero, 0.000025).map(|a| a.pairs))
            .collect::<Result<Vec<_>, _>>()?;
        println!(
            "{}",
            serde_json::json!({
                "initial_contact_pairs": initial_pairs,
                "assembled_contact_pairs": assembled_contacts,
                "separated_pair_force_check": separated_pair.force,
                "case": format!("{case:?}"), "verified": false,
                "box_groups": model.box_groups()?,
                "contact_facets": conditions.contacts.iter().map(|c| c.facets.len()).collect::<Vec<_>>(),
                "foam_densification_strain": foam.densification_strain,
                "foam_rest_stress": foam_rest_stress,
                "assembled_bricks": bricks.elements.len(),
                "first_brick_id": bricks.elements[0].id,
                "rest_force_nodes": rest_force.len(),
                "mass": mass.total_mass, "center": mass.center,
                "rigid_mass": mass.rigid_mass, "rigid_center": mass.rigid_center,
                "rigid_inertia": mass.rigid_inertia,
            "nodes": model.nodes.len(), "bricks": model.bricks.len(),
                "shells": model.shells.len(), "triangles": model.triangles.len(),
                "rigid_secondary_nodes": model.groups[&18].len(),
                "gravity_nodes": model.groups[&22].len(),
                "pending": ["full native transient", "parity gate"]
            })
        );
    }
    Ok(())
}
