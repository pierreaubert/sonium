//! Independent source controls for ordinary LAW19 triangle viscosity and work.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/tr3_viscosity.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::fs::File;

#[derive(Deserialize)]
struct Control {
    dt: f64,
    damping: f64,
    area: f64,
    density: f64,
    sound_speed: f64,
    thickness: f64,
    old_stress: [f64; 5],
    material_stress: [f64; 5],
    increment: [f64; 5],
    stress: [f64; 5],
    coefficient: f64,
    work: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn validate() -> Result<f64, String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/tr3_viscosity_source.json.gz"
    );
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.controls.len() != 2921
    {
        return Err("TR3 viscosity scope/provenance".into());
    }
    let mut worst: f64 = 0.;
    for (id, c) in fixture.controls.iter().enumerate() {
        let p = native::Parameters {
            area: c.area,
            thickness: c.thickness,
            density: c.density,
            sound_speed: c.sound_speed,
            damping: c.damping,
        };
        let response = p.update(c.old_stress, c.material_stress, c.increment, c.dt)?;
        for (a, b) in response
            .stress
            .into_iter()
            .chain([response.coefficient, response.work])
            .zip(c.stress.into_iter().chain([c.coefficient, c.work]))
        {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("viscosity control {id}: {a} != {b},error {error}"));
            }
            worst = worst.max(error);
        }
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!("worst scaled source error: {}", validate()?);
    println!("SUCCESS: 2921 TR3 viscosity/work controls; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parameters() -> native::Parameters {
        native::Parameters {
            area: 3.,
            thickness: 0.3,
            density: 8e-7,
            sound_speed: 735.,
            damping: 0.25,
        }
    }
    #[test]
    fn matches_compiled_source_including_zero_and_regularized_steps() {
        validate().unwrap();
    }
    #[test]
    fn previous_numerical_stress_contributes_to_work() {
        let p = parameters();
        let a = p.update([0.; 5], [0.; 5], [0.01; 5], 0.001).unwrap();
        let b = p.update(a.stress, [0.; 5], [0.01; 5], 0.001).unwrap();
        assert!((b.work - 2. * a.work).abs() < 1e-17);
        assert_eq!(a.stress, b.stress);
        assert_eq!(&a.stress[3..], &[0.; 2]);
    }
    #[test]
    fn numerical_membrane_work_is_nonnegative_under_compression_and_shear() {
        let p = parameters();
        for increment in [
            [-0.01, -0.02, 0., 0., 0.],
            [0.01, -0.03, 0.04, 0., 0.],
            [0., 0., -0.05, 0., 0.],
        ] {
            let r = p.update([0.; 5], [0.; 5], increment, 0.001).unwrap();
            assert!(r.work > 0.);
        }
    }
    #[test]
    fn zero_damping_and_zero_step_add_no_numerical_stress() {
        let mut p = parameters();
        let material = [0.01, 0.02, -0.01, 0.03, -0.04];
        assert_eq!(
            p.update([0.; 5], material, [0.01; 5], 0.).unwrap().stress,
            material
        );
        p.damping = 0.;
        assert_eq!(
            p.update([0.; 5], material, [0.01; 5], 0.001)
                .unwrap()
                .stress,
            material
        );
    }
    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        let p = parameters();
        assert!(p.update([0.; 5], [0.; 5], [0.; 5], -1.).is_err());
        assert!(p.update([0.; 5], [f64::NAN; 5], [0.; 5], 0.).is_err());
        assert!(p.update([0.; 5], [0.; 5], [f64::MAX; 5], 0.001).is_err());
        for area in [0., -1., f64::INFINITY] {
            let p = native::Parameters { area, ..p };
            assert!(p.update([0.; 5], [0.; 5], [0.; 5], 0.).is_err());
        }
    }
}
