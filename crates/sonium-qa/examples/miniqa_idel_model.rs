//! Original IDEL mesh and independently initialized rigid-plate mass diagnostic.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Cached shell and rigid fields are consumed by the developing transient driver."
)]
#[path = "../bin/support/idel_model.rs"]
mod native;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    println!(
        "{}",
        serde_json::json!({"nodes":model.nodes.len(),"bricks":model.bricks.len(),"quads":model.quads.len(),"triangles":model.triangles.len(),"mass":model.nodes.values().map(|n|n.mass).sum::<f64>(),"rigid_mass":model.plate.mass,"rigid_center":model.plate.center,"rigid_inertia":model.plate.inertia,"end":model.end,"full_case_qualified":false})
    );
    println!(
        "SUCCESS: original IDEL physical initialization; transient qualification remains incomplete"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn original_mesh_mass_momentum_and_energy_match_independent_source_startup() {
        let m = super::native::Model::original().unwrap();
        let source: serde_json::Value =
            serde_json::from_str(include_str!("../goldens/miniqa/INTERF/INT_7/idel7=2.json"))
                .unwrap();
        let expected = |name: &str| source["channels"][name]["values"][0].as_f64().unwrap();
        let mass = m.nodes.values().map(|n| n.mass).sum::<f64>();
        let momentum = m
            .nodes
            .values()
            .map(|n| n.mass * n.velocity[0])
            .sum::<f64>();
        let kinetic = m
            .nodes
            .values()
            .map(|n| 0.5 * n.mass * n.velocity.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>();
        assert!((mass - expected("MASS")).abs() < 1e-10, "mass {mass}");
        assert!(
            (momentum - expected("X-MOMENTUM")).abs() < 1e-7,
            "momentum {momentum}"
        );
        assert!(
            (kinetic - expected("KINETIC ENERGY")).abs() < 1e-5,
            "kinetic {kinetic}"
        );
        assert_eq!(m.plate.secondary.len(), 70);
        assert_eq!(m.nodes[&450].mass, 0.);
        assert_eq!(m.bricks.len() + m.quads.len() + m.triangles.len(), 382);
        assert!(m.nodes.iter().all(|(&id, n)| id == 450 || n.mass > 0.));
    }

    #[test]
    fn altered_original_physics_is_rejected() {
        let changed = super::native::STARTER.replacen("1000", "1001", 1);
        assert!(
            super::native::Model::from_decks(
                &changed,
                include_str!("../decks/idel_original/IDEL8_0001.rad")
            )
            .is_err()
        );
    }
}
