//! Selected C3DT3 compiled-source timestep and stiffness controls.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/tr3_timestep.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::fs::File;

#[derive(Deserialize)]
struct Control {
    length: f64,
    area: f64,
    thickness: f64,
    damping: f64,
    sound_speed: f64,
    a11: f64,
    factor: f64,
    response: [f64; 5],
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
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/tr3_timestep_source.json.gz"
    );
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.controls.len() != 1944
    {
        return Err("TR3 timestep fixture scope/provenance".into());
    }
    let mut worst: f64 = 0.;
    for (id, c) in f.controls.iter().enumerate() {
        if c.factor != native::ORIGINAL_FACTOR {
            return Err("original single-precision timestep factor changed".into());
        }
        let r = native::Parameters {
            length: c.length,
            area: c.area,
            thickness: c.thickness,
            damping: c.damping,
            sound_speed: c.sound_speed,
            a11: c.a11,
            factor: c.factor,
        }
        .evaluate()?;
        for (a, b) in [
            r.viscosity_factor,
            r.adjusted_length,
            r.dt,
            r.translation_stiffness,
            r.rotation_stiffness,
        ]
        .into_iter()
        .zip(c.response)
        {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("timestep control{id}: {a} != {b},error {error}"));
            }
            worst = worst.max(error);
        }
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!("worst scaled source error: {}", validate()?);
    println!("SUCCESS: 1944 selected TR3 timestep/stiffness controls; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parameters() -> native::Parameters {
        native::Parameters {
            length: 14.16195334004931,
            area: 200.5617112013157,
            thickness: 0.3,
            damping: 0.25,
            sound_speed: 735.7380928771742,
            a11: 0.43304843304843305,
            factor: native::ORIGINAL_FACTOR,
        }
    }
    #[test]
    fn compiled_selected_branch_matches() {
        validate().unwrap();
    }
    #[test]
    fn original_factor_and_viscosity_reduce_the_timestep() {
        let p = parameters();
        let damped = p.evaluate().unwrap();
        let undamped = native::Parameters { damping: 0., ..p }.evaluate().unwrap();
        assert_eq!(native::ORIGINAL_FACTOR, 0.8999999761581421);
        assert!(damped.dt < undamped.dt);
        assert!(damped.translation_stiffness > undamped.translation_stiffness);
        assert_eq!(damped.rotation_stiffness, 0.);
    }
    #[test]
    fn rejects_invalid_inputs_and_derived_limits() {
        let p = parameters();
        for damping in [-1., f64::NAN, f64::MAX] {
            assert!(native::Parameters { damping, ..p }.evaluate().is_err());
        }
        for length in [0., -1., f64::INFINITY, f64::MIN_POSITIVE] {
            assert!(native::Parameters { length, ..p }.evaluate().is_err());
        }
    }
}
