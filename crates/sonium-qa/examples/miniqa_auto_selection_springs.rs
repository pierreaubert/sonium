//! Checks complete spring composition and all seven original spring assemblies.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_spring_frame.rs"]
mod frame;
#[path = "../bin/support/auto_selection_spring_loads.rs"]
mod loads;
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_spring.rs"]
mod spring;
#[path = "../bin/support/auto_selection_springs.rs"]
mod springs;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Fixture<T> {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<T>,
}
#[derive(Deserialize)]
struct FrameControl {
    cycle: usize,
    element: i64,
    increment: frame::Increment,
    new: frame::Frame,
}
#[derive(Deserialize)]
struct LawControl {
    cycle: usize,
    element: i64,
    old: spring::State,
    new: spring::State,
}
#[derive(Deserialize)]
struct LoadControl {
    cycle: usize,
    element: i64,
    pattern: usize,
    force: [[f64; 3]; 2],
    moment: [[f64; 3]; 2],
}
fn read<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<Fixture<T>, String> {
    let f: Fixture<T> =
        serde_json::from_reader(flate2::read::GzDecoder::new(bytes)).map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
    {
        return Err("changed original spring-composition fixture provenance".into());
    }
    Ok(f)
}
fn flatten(s: &spring::State) -> Vec<f64> {
    [s.active, s.energy, s.criterion]
        .into_iter()
        .chain(s.displacement)
        .chain(s.force)
        .chain(s.elastic_force)
        .chain(s.plastic)
        .chain(s.negative_plastic)
        .chain(s.work)
        .chain(s.reference)
        .collect()
}
fn validate() -> Result<serde_json::Value, String> {
    let frames: Fixture<FrameControl> = read(include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_frame_runtime_source.json.gz"
    ))?;
    let laws: Fixture<LawControl> = read(include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_runtime_source.json.gz"
    ))?;
    let load: Fixture<LoadControl> = read(include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_load_source.json.gz"
    ))?;
    if frames.controls.len() != 371 || laws.controls.len() != 371 || load.controls.len() != 1484 {
        return Err("incomplete original spring-composition fixture".into());
    }
    let mut law_map = BTreeMap::new();
    for c in laws.controls {
        if law_map.insert((c.cycle, c.element), c).is_some() {
            return Err("repeated original constitutive checkpoint".into());
        }
    }
    let mut load_map = BTreeMap::new();
    for c in load.controls.into_iter().filter(|c| c.pattern == 0) {
        if load_map.insert((c.cycle, c.element), c).is_some() {
            return Err("repeated original global-load checkpoint".into());
        }
    }
    let model = model::Model::original()?;
    let positions = model.nodes.values().map(|n| n.position).collect::<Vec<_>>();
    let mut system = springs::System::virgin(&model, &positions)?;
    let initial = system.advance(&positions, &vec![[0.; 6]; 786], 0.)?;
    if initial.evaluated_springs != 7
        || initial.acting.len() != 786
        || initial.acting.iter().flatten().any(|v| *v != 0.)
        || initial.stiffness.iter().map(|k| k[0]).sum::<f64>() != 7e6
        || initial.energy != 0.
        || initial.inactive_springs != 0
    {
        return Err("changed original virgin spring assembly".into());
    }
    let law = spring::Law::original(&model)?;
    let mut worst = [0_f64; 3];
    for c in frames.controls {
        let key = (c.cycle, c.element);
        let expected = law_map
            .remove(&key)
            .ok_or("missing original spring constitutive epoch")?;
        let load = load_map
            .remove(&key)
            .ok_or("missing original spring load epoch")?;
        let input = c.increment;
        let old = springs::State {
            constitutive: expected.old,
            y: input.previous_y,
            error: input.previous_error,
        };
        let v = std::array::from_fn(|n| {
            std::array::from_fn(|d| {
                if d < 3 {
                    input.velocity[n][d]
                } else {
                    input.angular[n][d - 3]
                }
            })
        });
        let result = springs::advance(&law, &old, input.nodes, v, input.dt)?;
        let actual = [
            flatten(&result.state.constitutive),
            result
                .state
                .y
                .into_iter()
                .chain(result.state.error)
                .collect(),
            result
                .loads
                .force
                .into_iter()
                .chain(result.loads.moment)
                .flatten()
                .collect(),
        ];
        let expected = [
            flatten(&expected.new),
            c.new.y.into_iter().chain(c.new.error).collect(),
            load.force
                .into_iter()
                .chain(load.moment)
                .flatten()
                .collect(),
        ];
        for (group, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            for (a, b) in a.into_iter().zip(b) {
                let e = (a - b).abs() / (1. + a.abs().max(b.abs()));
                worst[group] = worst[group].max(e);
                if !e.is_finite() || e > 2e-12 {
                    return Err(format!(
                        "spring{} cycle{} composition group{group}: {a} != {b}",
                        c.element, c.cycle
                    ));
                }
            }
        }
    }
    if !law_map.is_empty() || !load_map.is_empty() {
        return Err("unconsumed original spring-composition checkpoints".into());
    }
    Ok(serde_json::json!({
        "case":"AMS/auto_element_selection", "controls":371,
        "maximum_scaled_errors":worst, "virgin_springs_assembled":initial.evaluated_springs,
        "declared_nodes_retained":initial.acting.len(), "full_case_qualified":false,
        "physical_work_certified":false,
        "scope":"Complete R4EVEC3/R4DEF3/R4CUM3 composition and seven-spring assembly. Virgin coupled trajectory, refinement and independent transient work remain outstanding."
    }))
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
    fn complete_original_springs_match_source() {
        validate().unwrap();
    }
    #[test]
    fn all_spring_global_loads_balance_linear_and_angular_momentum() {
        let m = model::Model::original().unwrap();
        let mut positions = m.nodes.values().map(|n| n.position).collect::<Vec<_>>();
        let mut s = springs::System::virgin(&m, &positions).unwrap();
        let velocities = s
            .node_ids
            .iter()
            .map(|id| std::array::from_fn(|d| ((*id as f64) * (d + 1) as f64 * 0.017).sin()))
            .collect::<Vec<[f64; 6]>>();
        for (p, v) in positions.iter_mut().zip(&velocities) {
            for d in 0..3 {
                p[d] += 1e-5 * v[d];
            }
        }
        let a = s.advance(&positions, &velocities, 1e-5).unwrap();
        let mut total = [0_f64; 6];
        let mut scale = [1_f64; 6];
        for (p, f) in positions.iter().zip(&a.acting) {
            let torque = [
                p[1] * f[2] - p[2] * f[1] + f[3],
                p[2] * f[0] - p[0] * f[2] + f[4],
                p[0] * f[1] - p[1] * f[0] + f[5],
            ];
            for d in 0..3 {
                total[d] += f[d];
                scale[d] += f[d].abs();
                total[d + 3] += torque[d];
                scale[d + 3] += torque[d].abs();
            }
        }
        for (v, scale) in total.into_iter().zip(scale) {
            assert!(
                v.abs() / scale < 2e-12,
                "unbalanced spring assembly {v}/{scale}"
            );
        }
    }
    #[test]
    fn last_degenerate_spring_preserves_all_previous_states() {
        let m = model::Model::original().unwrap();
        let mut p = m.nodes.values().map(|n| n.position).collect::<Vec<_>>();
        let mut s = springs::System::virgin(&m, &p).unwrap();
        let old = s.states.clone();
        let last = m.springs.last().unwrap();
        let i = s
            .node_ids
            .iter()
            .position(|id| *id == last.nodes[0])
            .unwrap();
        let j = s
            .node_ids
            .iter()
            .position(|id| *id == last.nodes[1])
            .unwrap();
        p[j] = p[i];
        assert!(s.advance(&p, &vec![[0.1; 6]; 786], 1e-6).is_err());
        for (before, after) in old.iter().zip(&s.states) {
            assert_eq!(before.constitutive, after.constitutive);
            assert_eq!(before.y, after.y);
            assert_eq!(before.error, after.error);
        }
    }
}
