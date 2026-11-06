//! Original BOXBEAM native initialization and source startup checks.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The complete transient driver also consumes the physical model fields."
)]
#[path = "../bin/support/boxbeam_model.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct ReferenceNode {
    position: [f64; 3],
    mass: f64,
    inertia: f64,
}
#[derive(Deserialize)]
struct Points {
    z: [f64; 5],
    weight: [f64; 5],
    moment: [f64; 5],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    source_history_values_unchanged: usize,
    nodes: BTreeMap<i64, ReferenceNode>,
    thickness_points: Points,
}
fn validate() -> Result<serde_json::Value, String> {
    let model = native::Model::original()?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/initial_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.source_history_values_unchanged != 30438
        || model.nodes.keys().ne(fixture.nodes.keys())
    {
        return Err("original BOXBEAM source startup scope changed".into());
    }
    let mut position_error = 0_f64;
    let mut mass_error = 0_f64;
    let mut inertia_error = 0_f64;
    let mut layer_error = 0_f64;
    for (&n, node) in &model.nodes {
        let reference = &fixture.nodes[&n];
        for (a, b) in node.position.iter().zip(reference.position) {
            position_error = position_error.max((a - b).abs());
        }
        mass_error = mass_error.max((node.mass - reference.mass).abs() / reference.mass);
        inertia_error =
            inertia_error.max((node.inertia - reference.inertia).abs() / reference.inertia);
    }
    for (&id, quad) in &model.quads {
        let layers = model.layers(id)?;
        let t = quad.geometry.thickness;
        for (i, p) in layers.points.iter().enumerate() {
            layer_error = layer_error.max((p.z - fixture.thickness_points.z[i] * t).abs());
            layer_error =
                layer_error.max((p.weight - fixture.thickness_points.weight[i] * t).abs());
            layer_error = layer_error
                .max((p.moment_weight - fixture.thickness_points.moment[i] * t * t).abs());
        }
    }
    if position_error != 0. || mass_error > 2e-14 || inertia_error > 2e-14 || layer_error > 2e-15 {
        return Err(format!(
            "BOXBEAM startup errors:position {position_error},mass {mass_error},inertia {inertia_error},layers {layer_error}"
        ));
    }
    Ok(
        serde_json::json!({"full_case_qualified":false,"physical_work_certified":false,"nodes":model.nodes.len(),"quads":model.quads.len(),"end":model.end,"thickness_points":model.thickness_points,
        "fixed_dofs":model.fixed.len(),"driven_nodes":model.driven.len(),"imposed_velocity":model.imposed_velocity,
        "worst_absolute_startup_position_error":position_error,"worst_relative_nodal_mass_error":mass_error,
        "total_physical_mass":model.nodes.values().map(|n|n.mass).sum::<f64>(),
        "interfaces":model.interfaces.iter().map(|(&id,c)|(id,serde_json::json!({"secondary_nodes":c.secondary.len(),"master_quads":c.masters.len()}))).collect::<BTreeMap<_,_>>(),
        "rotational_inertia_source_verified":true,"worst_relative_rotational_inertia_error":inertia_error,"worst_absolute_thickness_point_error":layer_error,
        "scope":"All original physical cards,deterministic zero-seed RANDOM perturbation in input order,native V4 geometry,positive nodal masses/inertias,original boundary masks,impactor targets and both complete TYPE7 groups. All979 source startup positions match exactly;979 masses/inertias and all five-point layer weights are checked. Transient,material/contact evolution and full-case qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: original BOXBEAM native geometry/mass/constraint initialization;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use sonium_qa::rad_parse::{RadDeck, TypedCard};
    fn deck() -> RadDeck {
        RadDeck::parse_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/ams_original/boxbeam/BOXBEAM_0000.rad"),
        )
        .unwrap()
    }
    #[test]
    fn every_original_startup_position_mass_inertia_and_layer_matches_source() {
        validate().unwrap();
    }
    #[test]
    fn original_root_symmetry_and_impactor_constraints_are_resolved() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.imposed_velocity, -13.3);
        assert_eq!(
            m.driven,
            std::collections::BTreeSet::from([987, 988, 989, 990])
        );
        for n in [1, 2, 3, 4, 5, 6, 7, 456, 457, 458, 459, 460, 461, 462, 463] {
            for axis in 0..6 {
                assert!(m.fixed.contains(&(n, axis)));
            }
        }
        for n in &m.driven {
            assert!(!m.fixed.contains(&(*n, 2)));
            for axis in [0, 1, 3, 4, 5] {
                assert!(m.fixed.contains(&(*n, axis)));
            }
        }
        assert_eq!(m.interfaces[&3].masters.len(), 1);
        assert_eq!(m.interfaces[&3].secondary.len(), 975);
        assert_eq!(m.material.hardening, [206., 450., 0.5]);
    }
    #[test]
    fn random_zero_amplitude_is_identity_and_invalid_points_are_rejected() {
        let points = [(2, [1., 2., 3.]), (1, [-3., 0., 7.])];
        assert_eq!(
            native::perturb(&points, 0.).unwrap(),
            points.into_iter().collect()
        );
        assert!(native::perturb(&points, f64::NAN).is_err());
        assert!(native::perturb(&[(1, [0.; 3]), (1, [1.; 3])], 1.).is_err());
        assert!(native::perturb(&[(1, [f64::INFINITY, 0., 0.])], 1.).is_err());
        let a = native::perturb(&points, 0.001).unwrap();
        let b = native::perturb(&points, 0.001).unwrap();
        assert_eq!(a, b);
        let reversed = native::perturb(&[points[1], points[0]], 0.001).unwrap();
        assert_ne!(a, reversed);
    }
    #[test]
    fn incomplete_mesh_and_unknown_boundary_groups_are_rejected() {
        let mut d = deck();
        for card in &mut d.cards {
            if let Some(TypedCard::Elems(e)) = &mut card.typed {
                e.elems.pop();
                break;
            }
        }
        assert!(native::Model::from_deck(&d).is_err());
        let mut d = deck();
        for card in &mut d.cards {
            if let Some(TypedCard::Bcs(b)) = &mut card.typed {
                b.grnod = Some(99999);
                break;
            }
        }
        assert!(native::Model::from_deck(&d).is_err());
    }
}
