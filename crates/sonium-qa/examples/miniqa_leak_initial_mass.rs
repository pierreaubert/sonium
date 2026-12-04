//! Full original LEAK LAW19 mesh mass assembly diagnostic; no transient qualification.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Reference preload fields are verified by the companion preload diagnostic."
)]
#[path = "../bin/support/leak_initial_mass.rs"]
mod native;

use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize)]
struct Control {
    element: i64,
    mass: Vec<f64>,
    inertia: Vec<f64>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    quad_ihbe: usize,
    controls: Vec<Control>,
}

fn validate() -> Result<serde_json::Value, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let state =
        native::initialize(&root.join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"))?;
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../sonium-fem/tests/fixtures/fabric_mass_selected_source.json"
    ))
    .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.controls.len() != 612
        || fixture.quad_ihbe != 4
    {
        return Err("mass fixture provenance".into());
    }
    let mut expected: BTreeMap<i64, [f64; 2]> = BTreeMap::new();
    let mut worst: f64 = 0.;
    for c in fixture.controls {
        let e = state
            .elements
            .get(&c.element)
            .ok_or("missing original shell")?;
        let expected_formulation = if e.nodes.len() == 4 {
            native::ShellFormulation::OrdinaryQuad4
        } else {
            native::ShellFormulation::Tr3
        };
        if e.formulation != expected_formulation {
            return Err("original shell formulation mismatch".into());
        }
        if e.nodes.len() != c.mass.len() || e.nodes.len() != c.inertia.len() {
            return Err("element mass arity".into());
        }
        for k in 0..e.nodes.len() {
            let sums = expected.entry(e.nodes[k]).or_default();
            sums[0] += c.mass[k];
            sums[1] += c.inertia[k];
            for (a, b) in [(e.mass[k], c.mass[k]), (e.inertia[k], c.inertia[k])] {
                worst = worst.max((a - b).abs() / b.abs().max(1e-20));
            }
        }
    }
    for (id, n) in &state.nodes {
        let e = expected
            .get(id)
            .ok_or("missing compiled mass contribution")?;
        for (a, b) in [(n.mass, e[0]), (n.inertia, e[1])] {
            worst = worst.max((a - b).abs() / b.abs().max(1e-20));
        }
    }
    if worst > 1e-12 {
        return Err(format!("mass/inertia mismatch {worst}"));
    }
    let fixed: Vec<_> = state
        .nodes
        .iter()
        .filter_map(|(id, n)| n.translation_fixed.then_some(*id))
        .collect();
    if fixed
        != [
            2, 11, 49, 50, 51, 52, 53, 54, 55, 56, 57, 67, 68, 69, 70, 71, 72, 73,
        ]
    {
        return Err("original translation constraints differ".into());
    }
    let triangles = state
        .elements
        .values()
        .filter(|e| e.nodes.len() == 3)
        .count();
    if triangles != 24 {
        return Err("original triangle count differs".into());
    }
    Ok(
        serde_json::json!({"scope":"Selected IHBE4 quad andTR3 elemental compiled-source rules assembled on all original nodes; not full engine nodal-vector proof or transient qualification", "nodes":state.nodes.len(),"quads":588,"triangles":triangles,"quad_inertia_divisor":9,"translation_fixed_nodes":fixed,"total_mass":state.nodes.values().map(|n|n.mass).sum::<f64>(),"total_rotational_inertia":state.nodes.values().map(|n|n.inertia).sum::<f64>(),"worst_relative_error":worst,"full_case_qualified":false,"initial_energy_admitted":false}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original LEAK mesh mass assembly controls");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn original_nodal_mass_and_inertia_match_all_startup_nodes() {
        let state = super::native::initialize(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        )
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_startup_source_v1.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let nodes = fixture["epochs"][0]["nodes"].as_object().unwrap();
        assert_eq!(nodes.len(), 602);
        for (id, expected) in nodes {
            let id: i64 = id.parse().unwrap();
            let node = &state.nodes[&id];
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
    fn ordinary_reference_coordinates_match_every_original_quad() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let state = super::native::initialize(
            &root.join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        )
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/quad_startup/controls.json.gz")
                .as_slice(),
        ))
        .unwrap();
        let mut count = 0;
        for row in fixture["records"].as_array().unwrap() {
            // CMAIN3 stage zero at cycle zero contains the untouched starter operators.
            if row[0].as_f64() != Some(0.) || row[2].as_f64() != Some(0.) {
                continue;
            }
            let id = row[1].as_f64().unwrap() as i64;
            let element = &state.elements[&id];
            let super::native::ReferenceGeometry::Quad(reference) = element.geometry else {
                panic!("source quad {id} initialized with a different formulation");
            };
            for i in 0..6 {
                assert_eq!(
                    reference.local[1 + i / 2][i % 2],
                    row[34 + i].as_f64().unwrap(),
                    "element {id}, reference component {i}"
                );
            }
            for i in 0..2 {
                assert_eq!(
                    element.direction[i],
                    row[32 + i].as_f64().unwrap(),
                    "element {id}, material direction {i}"
                );
            }
            count += 1;
        }
        assert_eq!(count, 588);
    }

    #[test]
    fn original_mesh_mass_assembly_matches_compiled_elemental_rules() {
        super::validate().unwrap();
    }
}
