//! Checks original spring frame transport against unchanged source runtime records.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_spring_frame.rs"]
mod native;
use serde::Deserialize;
#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    increment: native::Increment,
    new: native::Frame,
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn flatten(frame: &native::Frame) -> Vec<f64> {
    frame
        .y
        .into_iter()
        .chain(frame.error)
        .chain(frame.full.into_iter().flatten())
        .chain(frame.half.into_iter().flatten())
        .chain([frame.length, frame.half_length])
        .collect()
}
fn validate() -> Result<serde_json::Value, String> {
    let fixture:Fixture=serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_frame_runtime_source.json.gz").as_slice()
    )).map_err(|e|e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.source_history_values_unchanged != 26400
        || fixture.controls.len() != 371
    {
        return Err("changed original frame source coverage".into());
    }
    let mut worst = 0_f64;
    for c in fixture.controls {
        let actual = native::advance(c.increment)?;
        for (a, b) in flatten(&actual).into_iter().zip(flatten(&c.new)) {
            let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
            worst = worst.max(error);
            if error > 2e-12 {
                return Err(format!(
                    "spring frame cycle{} element{}: {a} != {b}",
                    c.cycle, c.element
                ));
            }
        }
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":371,
        "maximum_scaled_error":worst,"source_values_preserved":26400,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Original R4EVEC3 frame transport only; native force assembly and coupled trajectory remain separate."}),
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
    fn all_original_frame_records_match_source() {
        validate().unwrap();
    }
    #[test]
    fn transport_is_covariant_under_rigid_rotation() {
        let input = native::Increment {
            previous_y: [0., 1., 0.],
            previous_error: [0.; 3],
            nodes: [[0., 0., 0.], [1., 0.2, 0.3]],
            velocity: [[0.; 3], [0.1, 0.2, 0.3]],
            angular: [[0.2, 0.3, 0.1], [-0.1, 0.1, 0.2]],
            dt: 0.01,
        };
        let rotate = |v: [f64; 3]| [-v[1], v[0], v[2]];
        let a = native::advance(input).unwrap();
        let b = native::advance(native::Increment {
            previous_y: rotate(input.previous_y),
            previous_error: rotate(input.previous_error),
            nodes: input.nodes.map(rotate),
            velocity: input.velocity.map(rotate),
            angular: input.angular.map(rotate),
            dt: input.dt,
        })
        .unwrap();
        for (old, new) in a
            .full
            .into_iter()
            .chain(a.half)
            .zip(b.full.into_iter().chain(b.half))
        {
            for (x, y) in rotate(old).into_iter().zip(new) {
                assert!((x - y).abs() < 1e-14);
            }
        }
    }
    #[test]
    fn nonfinite_frame_input_is_rejected() {
        let input = native::Increment {
            previous_y: [0., 1., 0.],
            previous_error: [0.; 3],
            nodes: [[0., 0., 0.], [1., 0., 0.]],
            velocity: [[0.; 3]; 2],
            angular: [[0.; 3]; 2],
            dt: f64::NAN,
        };
        assert!(native::advance(input).is_err());
    }
}
