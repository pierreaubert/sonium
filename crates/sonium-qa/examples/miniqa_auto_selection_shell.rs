//! Checks complete original QEPH element evolution from physical nodal inputs.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Shared section representation; IPLA0 updates belong to other cases."
)]
#[path = "../bin/support/boxbeam_material.rs"]
mod base_material;
#[path = "../bin/support/auto_selection_material.rs"]
mod material;
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_shell.rs"]
mod native;
#[path = "../bin/support/auto_selection_shells.rs"]
mod shells;
use native as shell;
#[expect(
    dead_code,
    reason = "Reuse QEPH geometry and operators; tube-specific dynamics remain separate."
)]
#[path = "../bin/support/python_tube.rs"]
mod tube;
use serde::Deserialize;
#[derive(Debug, Deserialize)]
struct Expected {
    section: material::State,
    hourglass: [f64; 12],
    plastic_work: f64,
    yield_stress: f64,
    plastic_factor: [f64; 2],
}
#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    increment: native::Increment,
    old: native::State,
    new: Expected,
    force: [f64; 24],
    rates: [f64; 14],
    area: f64,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/shell_runtime_source.json.gz"
        )
        .as_slice(),
    ))
    .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    validate_fixture(fixture()?)
}
fn validate_fixture(f: Fixture) -> Result<serde_json::Value, String> {
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 26400
        || f.controls.len() != 2898
    {
        return Err("changed original shell-composition scope".into());
    }
    let model = model::Model::original()?;
    let mut system = shells::System::virgin(&model)?;
    let positions = system
        .node_ids
        .iter()
        .map(|id| model.nodes[id].position)
        .collect::<Vec<_>>();
    let assembled = system.advance(&positions, &vec![[0.; 6]; 786], 0.)?;
    if assembled.evaluated_shells != 322
        || assembled.resisting.len() != 786
        || assembled.resisting.iter().flatten().any(|v| *v != 0.)
        || assembled
            .stiffness
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || *v < 0.)
        || assembled.energy != [0.; 2]
        || assembled.damping_work != 0.
        || assembled.plastic_work != 0.
    {
        return Err("changed original virgin shell assembly".into());
    }
    let law = material::Material::original(&model);
    let ids = model
        .shells
        .iter()
        .map(|q| q.id)
        .collect::<std::collections::BTreeSet<_>>();
    let mut seen = std::collections::BTreeSet::new();
    let cycles = [0, 1, 2, 100, 1000, 4000, 10000, 30000, 49000];
    let mut worst = [0_f64; 13];
    for (i, c) in f.controls.iter().enumerate() {
        if c.cycle != cycles[i / 322]
            || !ids.contains(&c.element)
            || !seen.insert((c.cycle, c.element))
        {
            return Err("missing or repeated original physical shell epoch".into());
        }
        if c.cycle == 0 {
            let virgin = native::State::virgin(model.thickness)?;
            if c.old.section != virgin.section
                || c.old.stabilization.stress != [0.; 12]
                || c.old.plastic_work != 0.
            {
                return Err("changed original virgin shell state".into());
            }
        }
        let result = native::advance(&c.old, law, c.increment)?;
        let state = &result.state;
        let actual = [
            result.rates[..14].to_vec(),
            state
                .section
                .points
                .iter()
                .flat_map(|p| p.stress)
                .collect::<Vec<_>>(),
            state.section.points.iter().map(|p| p.plastic).collect(),
            state.section.force.to_vec(),
            state.section.moment.to_vec(),
            vec![state.section.thickness],
            state.energy().to_vec(),
            state.stabilization.stress.to_vec(),
            vec![state.plastic_work],
            vec![result.yield_stress],
            result.plastic_factor.to_vec(),
            vec![result.area],
            result.force.to_vec(),
        ];
        let expected = [
            c.rates.to_vec(),
            c.new
                .section
                .points
                .iter()
                .flat_map(|p| p.stress)
                .collect::<Vec<_>>(),
            c.new.section.points.iter().map(|p| p.plastic).collect(),
            c.new.section.force.to_vec(),
            c.new.section.moment.to_vec(),
            vec![c.new.section.thickness],
            c.new.section.energy.to_vec(),
            c.new.hourglass.to_vec(),
            vec![c.new.plastic_work],
            vec![c.new.yield_stress],
            c.new.plastic_factor.to_vec(),
            vec![c.area],
            c.force.to_vec(),
        ];
        for (group, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            for (a, b) in actual.iter().zip(expected) {
                let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
                worst[group] = worst[group].max(error);
                if !error.is_finite() || error > 2e-11 {
                    return Err(format!(
                        "complete QEPH cycle{} shell{} group{group}: {a} != {b},error{error}",
                        c.cycle, c.element
                    ));
                }
            }
        }
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":2898,"material_point_updates":14490,
        "maximum_scaled_errors":worst,"source_values_preserved":26400,"virgin_shells_assembled":assembled.evaluated_shells,
        "declared_nodes_retained":assembled.resisting.len(),"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Complete CZFORC3 element composition from physical corners/velocities and prior histories. Full virgin coupled trajectory and independent transient-work gates remain separate."}),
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
    fn complete_original_shells_match_source() {
        validate().unwrap();
    }
    #[test]
    fn all_virgin_shells_assemble_on_every_declared_node() {
        let model = model::Model::original().unwrap();
        let mut system = shells::System::virgin(&model).unwrap();
        let positions = system
            .node_ids
            .iter()
            .map(|id| model.nodes[id].position)
            .collect::<Vec<_>>();
        let result = system.advance(&positions, &vec![[0.; 6]; 786], 0.).unwrap();
        assert_eq!(result.evaluated_shells, 322);
        assert_eq!(result.resisting.len(), 786);
        assert!(result.resisting.iter().flatten().all(|v| *v == 0.));
        assert_eq!(result.energy, [0.; 2]);
        assert_eq!(result.damping_work, 0.);
        assert_eq!(result.plastic_work, 0.);
    }
    #[test]
    fn assembled_resisting_loads_preserve_force_and_angular_balance() {
        let model = model::Model::original().unwrap();
        let mut system = shells::System::virgin(&model).unwrap();
        let velocity = system
            .node_ids
            .iter()
            .map(|id| std::array::from_fn(|d| 0.1 * ((*id as f64) * (d + 1) as f64 * 0.013).sin()))
            .collect::<Vec<[f64; 6]>>();
        let positions = system
            .node_ids
            .iter()
            .zip(&velocity)
            .map(|(id, v)| std::array::from_fn(|d| model.nodes[id].position[d] + 1e-7 * v[d]))
            .collect::<Vec<[f64; 3]>>();
        let result = system.advance(&positions, &velocity, 1e-7).unwrap();
        let mut total = [0_f64; 6];
        let mut scale = [1_f64; 6];
        for (p, f) in positions.iter().zip(&result.resisting) {
            let t = [
                p[1] * f[2] - p[2] * f[1] + f[3],
                p[2] * f[0] - p[0] * f[2] + f[4],
                p[0] * f[1] - p[1] * f[0] + f[5],
            ];
            for d in 0..3 {
                total[d] += f[d];
                total[3 + d] += t[d];
                scale[d] += f[d].abs();
                scale[3 + d] += t[d].abs();
            }
        }
        for (sum, scale) in total.into_iter().zip(scale) {
            assert!(
                sum.abs() / scale < 2e-11,
                "unbalanced complete shell assembly: {sum}/{scale}"
            );
        }
    }
    #[test]
    fn missing_or_nonfinite_declared_nodes_cannot_advance_histories() {
        let model = model::Model::original().unwrap();
        let mut system = shells::System::virgin(&model).unwrap();
        let mut positions = system
            .node_ids
            .iter()
            .map(|id| model.nodes[id].position)
            .collect::<Vec<_>>();
        let velocity = vec![[0.; 6]; 786];
        assert!(system.advance(&positions[..785], &velocity, 1e-7).is_err());
        positions[0][0] = f64::NAN;
        assert!(system.advance(&positions, &velocity, 1e-7).is_err());
        assert!(
            system
                .states
                .iter()
                .all(|s| s.energy() == [0.; 2] && s.stabilization.stress == [0.; 12])
        );
    }
    #[test]
    fn missing_physical_shell_is_rejected() {
        let mut f = fixture().unwrap();
        f.controls[1].element = f.controls[0].element;
        assert!(validate_fixture(f).is_err());
    }
    #[test]
    fn nonfinite_motion_does_not_mutate_prior_history() {
        let model = model::Model::original().unwrap();
        let c = fixture().unwrap().controls.remove(0);
        let mut input = c.increment;
        input.velocity[0] = f64::NAN;
        assert!(native::advance(&c.old, material::Material::original(&model), input).is_err());
        assert_eq!(
            c.old.section,
            material::State::new(model.thickness).unwrap()
        );
        assert_eq!(c.old.stabilization.stress, [0.; 12]);
    }
}
