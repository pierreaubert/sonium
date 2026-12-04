//! Checks auto-selection QEPH stabilization histories, nodal forces and work.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[expect(
    dead_code,
    reason = "Reuse the tested QEPH operators; tube-specific dynamics remain separate."
)]
#[path = "../bin/support/python_tube.rs"]
mod tube;
use serde::Deserialize;
use tube::stabilization::{Increment, Parameters, Stabilization, State};
#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    part: i64,
    local: [[f64; 3]; 4],
    parameters: Parameters,
    increment: Increment,
    old: State,
    new: State,
    old_nodal: Vec<f64>,
    new_nodal: Vec<f64>,
}
#[derive(Debug, Deserialize)]
struct Part {
    part: i64,
    before: f64,
    after: f64,
}
#[derive(Debug, Deserialize)]
struct Group {
    start: usize,
    end: usize,
    parts: Vec<Part>,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
    groups: Vec<Group>,
}
fn fixture() -> Result<Fixture, String> {
    serde_json::from_reader(flate2::read::GzDecoder::new(include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/stabilization_runtime_source.json.gz").as_slice())).map_err(|e|e.to_string())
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
        || f.groups.len() != 27
    {
        return Err("changed original stabilization scope".into());
    }
    let model = model::Model::original()?;
    let physical = model
        .shells
        .iter()
        .map(|q| q.id)
        .collect::<std::collections::BTreeSet<_>>();
    let mut seen = std::collections::BTreeSet::new();
    let cycles = [0, 1, 2, 100, 1000, 4000, 10000, 30000, 49000];
    let a11 = model.young / (1. - model.poisson * model.poisson);
    let mut worst = [0_f64; 4];
    let mut damping = vec![0.; f.controls.len()];
    let mut limited = 0;
    for (index, c) in f.controls.iter().enumerate() {
        if c.cycle != cycles[index / 322]
            || !physical.contains(&c.element)
            || !seen.insert((c.cycle, c.element))
            || c.parameters.a11 != a11
            || c.parameters.a12 != model.poisson * a11
            || c.parameters.shear != model.young / (2. * (1. + model.poisson))
            || c.parameters.density != model.density
            || c.parameters.damping != 0.015000000000000003
            || (c.cycle == 0 && c.parameters.thickness != model.thickness)
        {
            return Err("changed original shell coverage or stabilization material".into());
        }
        if c.old_nodal.len() != 24 || c.new_nodal.len() != 24 {
            return Err("incomplete original nodal-force record".into());
        }
        let op = Stabilization::with_parameters(c.local, c.parameters)?;
        let mut state = c.old.clone();
        let forces = op.advance(&mut state, c.increment)?;
        let generalized = std::array::from_fn(|i| forces.elastic[i] + forces.damping[i]);
        let nodal = tube::qeph::Operators::new(c.local)?.forces([0.; 8], generalized)?;
        let complete: Vec<f64> = nodal
            .iter()
            .zip(&c.old_nodal)
            .map(|(new, old)| new + old)
            .collect();
        let actual = [
            state.stress.to_vec(),
            state.internal_work.to_vec(),
            complete,
        ];
        let expected = [
            c.new.stress.to_vec(),
            c.new.internal_work.to_vec(),
            c.new_nodal.clone(),
        ];
        for (group, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            for (a, b) in actual.iter().zip(expected) {
                let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
                worst[group] = worst[group].max(error);
                if error > 2e-11 {
                    return Err(format!(
                        "stabilization cycle{} shell{} group{group}: {a} != {b},error{error}",
                        c.cycle, c.element
                    ));
                }
            }
        }
        damping[index] = state.damping_work;
        if c.increment.plastic_factor.iter().any(|v| *v < 1.) {
            limited += 1;
        }
    }
    let mut group_cursor = 0;
    for group in &f.groups {
        if group.start != group_cursor || group.start >= group.end || group.end > f.controls.len() {
            return Err("invalid original damping group".into());
        }
        group_cursor = group.end;
        let mut sums = std::collections::BTreeMap::<i64, f64>::new();
        for index in group.start..group.end {
            *sums.entry(f.controls[index].part).or_default() += damping[index];
        }
        let parts = group
            .parts
            .iter()
            .map(|p| p.part)
            .collect::<std::collections::BTreeSet<_>>();
        if sums.len() != group.parts.len()
            || parts.len() != group.parts.len()
            || !parts.iter().copied().eq(sums.keys().copied())
        {
            return Err("missing original part damping ledger".into());
        }
        for part in &group.parts {
            let actual = part.before + *sums.get(&part.part).ok_or("missing damping part")?;
            let error = (actual - part.after).abs() / (1. + actual.abs().max(part.after.abs()));
            worst[3] = worst[3].max(error);
            if error > 2e-11 {
                return Err(format!(
                    "original part{} damping work: {actual} != {}",
                    part.part, part.after
                ));
            }
        }
    }
    if group_cursor != f.controls.len() {
        return Err("missing damping group coverage".into());
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":2898,"damping_groups":27,
        "controls_with_reduced_plastic_factors":limited,"maximum_scaled_errors":worst,
        "source_values_preserved":26400,"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Actual original CZFINTN1 stress history, full local nodal force composition, section energy and grouped damping; full native shell trajectory remains separate."}),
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
    fn original_runtime_stabilization_matches_source() {
        validate().unwrap();
    }
    #[test]
    fn repeated_physical_shell_or_damping_group_is_rejected() {
        let mut f = fixture().unwrap();
        f.controls[1].element = f.controls[0].element;
        assert!(validate_fixture(f).is_err());
        let mut f = fixture().unwrap();
        f.groups[1].start = f.groups[0].start;
        assert!(validate_fixture(f).is_err());
    }
    #[test]
    fn invalid_physical_section_is_rejected() {
        let c = fixture().unwrap().controls.remove(0);
        assert!(
            Stabilization::with_parameters(
                c.local,
                Parameters {
                    thickness: 0.,
                    ..c.parameters
                }
            )
            .is_err()
        );
        assert!(
            Stabilization::with_parameters(
                c.local,
                Parameters {
                    damping: f64::NAN,
                    ..c.parameters
                }
            )
            .is_err()
        );
    }
    #[test]
    fn original_tube_defaults_retain_identical_results() {
        let local = [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]];
        let a = Stabilization::original(local).unwrap();
        let b = Stabilization::with_parameters(
            local,
            Parameters {
                thickness: 3.,
                a11: 210000. / (1. - 0.3 * 0.3),
                a12: 0.3 * 210000. / (1. - 0.3 * 0.3),
                shear: 210000. / 2.6,
                density: 7.8e-9,
                damping: 0.015,
            },
        )
        .unwrap();
        let mut x = State::default();
        let mut y = x.clone();
        let input = Increment {
            rate: [1.; 6],
            dt: 1e-7,
            membrane: [0.; 3],
            bending: [0.; 3],
            yield_stress: 270.,
            plastic_factor: [1.; 2],
            active: true,
        };
        let f = a.advance(&mut x, input).unwrap();
        let g = b.advance(&mut y, input).unwrap();
        assert_eq!(x.stress, y.stress);
        assert_eq!(x.internal_work, y.internal_work);
        assert_eq!(x.damping_work, y.damping_work);
        assert_eq!(f.elastic, g.elastic);
        assert_eq!(f.damping, g.damping);
    }
}
