//! Check the original explicit IDEL triangle drilling stabilization against compiled source.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/tr3_drilling.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Expected {
    stress: [f64; 3],
    force: [[f64; 3]; 3],
    moment: [f64; 3],
    work: f64,
}
#[derive(Deserialize)]
struct Control {
    input: native::Input,
    old: native::State,
    new: Expected,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<Control>,
}
fn validate() -> Result<serde_json::Value, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/drilling_source.json.gz");
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.controls.len() != 576
    {
        return Err("original drilling source scope changed".into());
    }
    let mut worst: f64 = 0.;
    for (i, c) in f.controls.into_iter().enumerate() {
        let r = native::advance(c.old, c.input)?;
        let actual = r
            .state
            .stress
            .into_iter()
            .chain(r.force.into_iter().flatten())
            .chain(r.moment)
            .chain([r.work]);
        let expected = c
            .new
            .stress
            .into_iter()
            .chain(c.new.force.into_iter().flatten())
            .chain(c.new.moment)
            .chain([c.new.work]);
        for (a, b) in actual.zip(expected) {
            let error = (a - b).abs() / (1e-13 + 1e-12 * b.abs());
            if !error.is_finite() || error > 1. {
                return Err(format!(
                    "drilling control {i}: native {a},source {b},budget {error}"
                ));
            }
            worst = worst.max(error);
        }
    }
    Ok(
        serde_json::json!({"controls":576,"original_triangles":8,"worst_component_budget":worst,"full_case_qualified":false,"physical_work_certified":false}),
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
    fn input() -> super::native::Input {
        super::native::Input {
            local: [2., 0., 3.],
            area: 3.,
            normal: [0., 0., 1.],
            angular: [[0., 0., 0.02]; 3],
            velocity_modes: [0.06, 0.06, -0.04],
            gradient: [-1.5, -1., 0.],
            dt: 0.01,
            thickness: 3.,
            shear: 10. / 2.7,
        }
    }
    #[test]
    fn every_original_triangle_matches_compiled_drilling_operators() {
        super::validate().unwrap();
    }
    #[test]
    fn rigid_in_plane_rotation_does_not_generate_drilling_stress_or_work() {
        let r = super::native::advance(super::native::State::default(), input()).unwrap();
        assert!(r.rate.iter().all(|v| v.abs() < 1e-14));
        assert!(r.state.stress.iter().all(|v| v.abs() < 1e-14));
        assert!(r.work.abs() < 1e-25);
    }
    #[test]
    fn nonfinite_or_collapsed_inputs_reject_without_changing_state() {
        let old = super::native::State {
            stress: [0.1, 0.2, 0.3],
        };
        let saved = old;
        let mut p = input();
        p.angular[0][0] = f64::NAN;
        assert!(super::native::advance(old, p).is_err());
        p = input();
        p.local[0] = 0.;
        assert!(super::native::advance(old, p).is_err());
        assert_eq!(old, saved);
    }
}
