//! Compiled-source MHVIS3 state, local force and work controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/cforc_hourglass.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Control {
    reset: bool,
    sound_speed: Option<f64>,
    dt: f64,
    area: f64,
    coefficient: [f64; 4],
    hourglass: [f64; 2],
    velocity: [[f64; 4]; 3],
    v_shape_coefficient: f64,
    hvisc: f64,
    helas: f64,
    history: [f64; 5],
    force: [f64; 12],
    moment: [f64; 8],
    reported_work: [f64; 3],
    increment_coefficient: [f64; 2],
    work_increment: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    #[serde(default = "original_material")]
    material: u8,
    full_case_qualified: bool,
    physical_work_certified: bool,
    density: f64,
    young: f64,
    thickness: f64,
    sound_speed: f64,
    membrane_coefficient: f64,
    flexural_coefficient: f64,
    initial_history: [f64; 5],
    controls: Vec<Control>,
}
fn original_material() -> u8 {
    19
}
fn compare(
    a: f64,
    b: f64,
    label: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / b.abs().max(1.);
    if !error.is_finite() || error > 1e-12 {
        return Err(format!("{label}: {a} != {b},error {error}"));
    }
    let value = worst.entry(label).or_default();
    *value = value.max(error);
    Ok(())
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    validate_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/mhvis_source.json.gz"
    ))
}
fn validate_path(path: &str) -> Result<BTreeMap<&'static str, f64>, String> {
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    let shapes = match f.material {
        19 => 1773,
        58 => 1764,
        _ => return Err("unsupported MHVIS material".into()),
    };
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.controls.len() != 12 * shapes
    {
        return Err("MHVIS source scope/provenance".into());
    }
    let mut state = native::State::default();
    let mut worst = BTreeMap::new();
    let mut resets = 0;
    for (id, c) in f.controls.iter().enumerate() {
        if c.reset != (id % 12 == 0) {
            return Err("MHVIS history order changed".into());
        }
        if c.reset {
            state = native::State {
                history: f.initial_history,
                reported_work: 0.,
            };
            resets += 1;
        }
        let p = native::Parameters {
            density: f.density,
            young: f.young,
            thickness: f.thickness,
            sound_speed: c.sound_speed.unwrap_or(f.sound_speed),
            membrane_coefficient: f.membrane_coefficient,
            flexural_coefficient: f.flexural_coefficient,
            v_shape_coefficient: c.v_shape_coefficient,
            hvisc: c.hvisc,
            helas: c.helas,
        };
        let input = native::Input {
            area: c.area,
            coefficient: c.coefficient,
            hourglass: c.hourglass,
            velocity: c.velocity,
            dt: c.dt,
        };
        let r = state.update(input, p)?;
        for (a, b) in state.history.into_iter().zip(c.history) {
            compare(a, b, "hourglass history", &mut worst)
                .map_err(|e| format!("control{id}: {e}"))?;
        }
        for (a, b) in r.force.into_iter().flatten().zip(c.force) {
            compare(a, b, "local force", &mut worst).map_err(|e| format!("control{id}: {e}"))?;
        }
        for (a, b) in r.moment.into_iter().flatten().zip(c.moment) {
            compare(a, b, "local moment", &mut worst)?;
        }
        for b in c.reported_work {
            compare(r.reported_work, b, "reported work", &mut worst)
                .map_err(|e| format!("control{id}: {e}"))?;
        }
        compare(
            r.work_increment,
            c.work_increment,
            "work increment",
            &mut worst,
        )?;
        for (a, b) in r
            .increment_coefficient
            .into_iter()
            .zip(c.increment_coefficient)
        {
            compare(a, b, "increment coefficient", &mut worst)?;
        }
    }
    if resets != shapes {
        return Err("missing MHVIS loading history".into());
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    let result = match std::env::args().nth(1) {
        Some(path) => validate_path(&path)?,
        None => validate()?,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: selected MHVIS3 updates; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parameters() -> native::Parameters {
        native::Parameters {
            density: 8e-7,
            young: 0.38,
            thickness: 0.3,
            sound_speed: 735.7380928771742,
            membrane_coefficient: 0.01,
            flexural_coefficient: 0.01,
            v_shape_coefficient: 0.,
            hvisc: 0.5,
            helas: 0.5,
        }
    }
    fn input() -> native::Input {
        native::Input {
            area: 6.,
            coefficient: [-1.5, 1.5, 1., 1.],
            hourglass: [0., 0.],
            velocity: [[0.; 4]; 3],
            dt: 0.001,
        }
    }
    #[test]
    fn all_carried_histories_match_compiled_source() {
        validate().unwrap();
    }
    #[test]
    fn law58_current_geometry_and_material_controls_match_compiled_source() {
        validate_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_mhvis_source.json.gz"
        ))
        .unwrap();
    }
    #[test]
    fn translation_and_affine_local_velocity_do_not_generate_hourglass_forces() {
        let p = parameters();
        let mut state = native::State::default();
        let mut k = input();
        k.velocity = [[0.2; 4], [-0.3; 4], [0.4; 4]];
        assert_eq!(state.update(k, p).unwrap().force, [[0.; 4]; 3]);
        k.velocity = [[0., 2., 2., 0.], [0., 0., 3., 3.], [0., 2., 5., 3.]];
        assert_eq!(state.update(k, p).unwrap().force, [[0.; 4]; 3]);
    }
    #[test]
    fn original_elastic_history_and_reported_right_endpoint_work_are_retained() {
        let p = parameters();
        let mut k = input();
        k.velocity[0] = [1., -1., 1., -1.];
        let mut state = native::State::default();
        let a = state.update(k, p).unwrap();
        let b = state.update(k, p).unwrap();
        assert!(a.force[0][0] > 0.);
        assert_eq!(b.force[0][0], 2. * a.force[0][0]);
        assert_eq!(b.work_increment, 2. * a.work_increment);
        assert!((b.reported_work - 3. * a.work_increment).abs() < 1e-20);
        assert_eq!(b.moment, [[0.; 4]; 2]);
    }
    #[test]
    fn zero_step_preserves_all_slots_and_optional_v_shape_damping_adds_work() {
        let mut state = native::State {
            history: [0., 0., 0., 4e-5, -5e-5],
            reported_work: 0.,
        };
        let mut k = input();
        k.dt = 0.;
        state.update(k, parameters()).unwrap();
        assert_eq!(state.history, [0., 0., 0., 4e-5, -5e-5]);
        k.dt = 0.001;
        k.velocity[2] = [1., 1., -1., -1.];
        let p = native::Parameters {
            v_shape_coefficient: 0.0001,
            ..parameters()
        };
        let r = state.update(k, p).unwrap();
        assert!(r.work_increment > 0.);
        assert_eq!(state.history, [0., 0., 0., 4e-5, -5e-5]);
    }
    #[test]
    fn failed_updates_preserve_history_and_work() {
        let mut state = native::State {
            history: [1e-5; 5],
            reported_work: 0.003,
        };
        let before = format!("{state:?}");
        let mut k = input();
        k.velocity = [[f64::MAX; 4]; 3];
        assert!(state.update(k, parameters()).is_err());
        assert_eq!(format!("{state:?}"), before);
        let p = native::Parameters {
            helas: -1.,
            ..parameters()
        };
        assert!(state.update(input(), p).is_err());
        assert_eq!(format!("{state:?}"), before);
    }
}
