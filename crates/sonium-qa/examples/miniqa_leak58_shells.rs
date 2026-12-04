//! Complete original LAW58 shell mesh initialization and mechanical assembly.

// Rust guideline compliant 2026-10-09

#[path = "../bin/support/leak58_shell_assembly.rs"]
mod assembly;
use std::{collections::BTreeMap, path::Path};

fn validate() -> Result<serde_json::Value, String> {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/decks/leak_mat_original/law58/RBPLI_0000.rad"
    ));
    let initial = assembly::initial::initialize(path)?;
    let mass: f64 = initial.nodes.values().map(|n| n.mass).sum();
    let mut shells = assembly::ShellAssembly::new(&initial)?;
    let motion: BTreeMap<_, _> = initial
        .nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                assembly::Motion {
                    position: n.folded,
                    velocity: [0.; 3],
                    angular: [0.; 3],
                },
            )
        })
        .collect();
    let response = shells.advance(&motion, 0., 0., 0.)?;
    let max_force = response
        .nodes
        .values()
        .flat_map(|n| n.force)
        .map(f64::abs)
        .fold(0., f64::max);
    if (mass - 0.05778437).abs() > 1e-8
        || (shells.initial_energy - 0.9086841).abs() > 1e-8 + 1e-6 * 0.9086841
        || max_force > 1e-12
        || response.limits.len() != 612
        || response.nodes.len() != 602
        || response.minimum_dt <= 0.
    {
        return Err(format!(
            "LAW58 original startup: mass{mass},IE{},force{max_force}",
            shells.initial_energy
        ));
    }
    Ok(
        serde_json::json!({"nodes":initial.nodes.len(),"elements":initial.elements.len(),"mass":mass,"initial_reported_energy":shells.initial_energy,"maximum_startup_force":max_force,"minimum_dt":response.minimum_dt,"full_case_qualified":false,"physical_work_certified":false}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: complete LAW58 shell startup; full transient remains unqualified");
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn original_fabric_mesh_has_identical_nodal_mass_and_inertia() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/law58/RBPLI_0000.rad");
        let initial = super::assembly::initial::initialize(&path).unwrap();
        // Both original laws use the same physical mesh, density and thickness.
        // Position checks independently establish the common nodal geometry.
        let fixture: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_startup_source_v1.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let nodes = fixture["epochs"][0]["nodes"].as_object().unwrap();
        assert_eq!(initial.nodes.len(), nodes.len());
        for (id, expected) in nodes {
            let id: i64 = id.parse().unwrap();
            let node = &initial.nodes[&id];
            for axis in 0..3 {
                assert_eq!(
                    node.folded[axis],
                    expected["position"][axis].as_f64().unwrap(),
                    "node {id}, axis {axis}"
                );
            }
            assert_eq!(
                node.mass,
                expected["mass"].as_f64().unwrap(),
                "node {id} mass"
            );
            assert_eq!(
                node.inertia,
                expected["inertia"].as_f64().unwrap(),
                "node {id} inertia"
            );
        }
    }

    #[test]
    fn original_complete_shell_model_starts_from_physical_decks() {
        super::validate().unwrap();
    }
}
