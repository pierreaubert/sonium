//! Checks complete original automatic-selection physical initialization.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_model.rs"]
mod model;

fn validate() -> Result<serde_json::Value, String> {
    let m = model::Model::original()?;
    let mut parts = std::collections::BTreeMap::<i64, f64>::new();
    for q in &m.shells {
        *parts.entry(q.part).or_default() += q.area * m.thickness * m.density;
    }
    let total: f64 = m.nodes.values().map(|n| n.mass).sum();
    let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/original_reference.json.gz"
        )
        .as_slice(),
    ))
    .map_err(|e| e.to_string())?;
    let channels = source["channels"]
        .as_object()
        .ok_or("missing original source channels")?;
    let mut comparisons = std::collections::BTreeMap::new();
    for (name, native) in [
        ("MASS", total),
        ("SHELL_5mm_1 MASS", parts[&9]),
        ("SHELL_5mm_2 MASS", parts[&10]),
    ] {
        let (_, value) = channels
            .iter()
            .find(|(k, _)| k.split_whitespace().collect::<Vec<_>>().join(" ") == name)
            .ok_or("missing initial mass")?;
        let array = value
            .get("values")
            .unwrap_or(value)
            .as_array()
            .ok_or("missing mass values")?;
        let expected = array[0].as_f64().ok_or("nonfinite source mass")?;
        let error = (native - expected).abs() / expected.abs().max(1e-30);
        if error > 6e-7 {
            return Err(format!("original automatic-selection mass {name}: {error}"));
        }
        comparisons.insert(
            name,
            serde_json::json!({"native":native,"source":expected,"relative_error":error}),
        );
    }
    let orphans = m
        .nodes
        .iter()
        .filter(|(id, n)| n.mass == 0. && !m.grips.values().any(|g| g.master == **id))
        .count();
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","full_case_qualified":false,
        "physical_work_certified":false,"declared_nodes":m.nodes.len(),"orphan_nodes":orphans,
        "shells":m.shells.len(),"springs":m.springs.len(),"rigid_grips":m.grips,
        "fixed_dofs":m.fixed.len(),"driven_nodes":m.driven,"mass_comparisons":comparisons,
        "formulation":m.formulation,"thickness_points":m.thickness_points,"end":m.end,
        "scope":"Only virgin physical geometry, material, mass/inertia, original element order, groups and loading curves. No response inputs, force evolution, trajectory or qualification."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_declared_physical_nodes_and_initial_source_masses_are_retained() {
        let r = validate().unwrap();
        assert_eq!(r["declared_nodes"], 786);
        assert_eq!(r["orphan_nodes"], 386);
    }
    #[test]
    fn changed_physical_or_numerical_cards_are_rejected() {
        assert!(
            model::Model::from_decks(&model::STARTER.replace("210000", "210001"), model::ENGINE)
                .is_err()
        );
        assert!(
            model::Model::from_decks(model::STARTER, &model::ENGINE.replace("0.015", "0.014"))
                .is_err()
        );
    }
}
