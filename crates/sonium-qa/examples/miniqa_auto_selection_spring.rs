//! Validates original six-component spring updates against independent source controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_spring.rs"]
mod native;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    old: native::State,
    new: native::State,
    increment: native::Increment,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    source_history_values_unchanged: usize,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<Control>,
}
fn validate() -> Result<serde_json::Value, String> {
    let fixture: Fixture = serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_runtime_source.json.gz"
        )
        .as_slice(),
    ))
    .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.source_history_values_unchanged != 26400
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.controls.len() != 371
    {
        return Err("changed original spring source scope".into());
    }
    let model = model::Model::original()?;
    let law = native::Law::original(&model)?;
    let mut worst = 0_f64;
    let mut nonzero_plastic = 0;
    for c in &fixture.controls {
        if !model.springs.iter().any(|s| s.id == c.element) {
            return Err("missing original physical spring".into());
        }
        if c.cycle == 0 && c.old != native::State::virgin(c.increment.length)? {
            return Err("changed virgin spring state".into());
        }
        let result = law.advance(&c.old, c.increment)?;
        let flatten = |s: &native::State| {
            [s.active, s.energy, s.criterion]
                .into_iter()
                .chain(s.displacement)
                .chain(s.force)
                .chain(s.elastic_force)
                .chain(s.plastic)
                .chain(s.negative_plastic)
                .chain(s.work)
                .chain(s.reference)
                .collect::<Vec<_>>()
        };
        for (a, b) in flatten(&result).iter().zip(flatten(&c.new)) {
            let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
            worst = worst.max(error);
            if error > 2e-11 {
                return Err(format!(
                    "original spring update cycle{} element{}: {a} != {b}, error{error}",
                    c.cycle, c.element
                ));
            }
        }
        if result.plastic.iter().any(|v| *v > 0.) {
            nonzero_plastic += 1;
        }
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":371,
        "maximum_scaled_error":worst,"controls_with_plastic_history":nonzero_plastic,
        "source_values_preserved":26400,"full_case_qualified":false,
        "physical_work_certified":false,"scope":"One-step six-component deformation/force/state/work controls; frame construction, force assembly and native coupled trajectory remain separate."}),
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
    fn original_runtime_spring_updates_match_source() {
        validate().unwrap();
    }
    #[test]
    fn invalid_increment_cannot_mutate_old_state() {
        let model = model::Model::original().unwrap();
        let law = native::Law::original(&model).unwrap();
        let old = native::State::virgin(1.).unwrap();
        let increment = native::Increment {
            half_frame: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            angular: [[0.; 3]; 2],
            velocity: [[0.; 3]; 2],
            length: f64::NAN,
            half_length: 1.,
            dt: 1e-7,
        };
        assert!(law.advance(&old, increment).is_err());
        assert_eq!(old, native::State::virgin(1.).unwrap());
    }
    #[test]
    fn uniaxial_limit_deactivates_the_whole_element_after_force_update() {
        let model = model::Model::original().unwrap();
        let law = native::Law::original(&model).unwrap();
        let old = native::State::virgin(1.).unwrap();
        let increment = native::Increment {
            half_frame: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            angular: [[0.; 3]; 2],
            velocity: [[0.; 3]; 2],
            length: 1.51,
            half_length: 1.25,
            dt: 1e-7,
        };
        let out = law.advance(&old, increment).unwrap();
        assert_eq!(out.active, 0.);
        assert!(out.force[0] > 0.);
        let next = law.advance(&out, increment).unwrap();
        assert_eq!(next.force, [0.; 6]);
        assert_eq!(next.criterion, 1.);
    }
}
