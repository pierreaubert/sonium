//! Selected ordinary-quad characteristic length, timestep and stiffness source controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/cforc_timestep.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::fs::File;
#[derive(Deserialize)]
struct Control {
    local: [f64; 6],
    area: f64,
    thickness: f64,
    processed_young: f64,
    sound_speed: f64,
    damping: f64,
    membrane_hourglass: f64,
    flexural_hourglass: f64,
    factor: f64,
    response: [f64; 6],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    #[serde(default = "original_material")]
    material: u8,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn original_material() -> u8 {
    19
}
fn validate() -> Result<f64, String> {
    validate_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/cforc_timestep_source.json.gz"
    ))
}
fn validate_path(path: &str) -> Result<f64, String> {
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    let count = match f.material {
        19 => 2364,
        58 => 10584,
        _ => return Err("unsupported timestep material".into()),
    };
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.controls.len() != count
    {
        return Err("ordinary quad timestep scope/provenance".into());
    }
    let mut worst: f64 = 0.;
    for (id, c) in f.controls.iter().enumerate() {
        if c.factor != native::ORIGINAL_FACTOR {
            return Err("original factor changed".into());
        }
        let r = native::Parameters {
            local: c.local,
            area: c.area,
            thickness: c.thickness,
            processed_young: c.processed_young,
            sound_speed: c.sound_speed,
            damping: c.damping,
            membrane_hourglass: c.membrane_hourglass,
            flexural_hourglass: c.flexural_hourglass,
            factor: c.factor,
        }
        .evaluate()?;
        for (a, b) in [
            r.length,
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
    let result = match std::env::args().nth(1) {
        Some(path) => validate_path(&path)?,
        None => validate()?,
    };
    println!("worst scaled source error: {result}");
    println!("SUCCESS: selected ordinaryquad CDLEN3/CDT3 controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parameters() -> native::Parameters {
        native::Parameters {
            local: [2., 0., 2., 3., 0., 3.],
            area: 6.,
            thickness: 0.3,
            processed_young: 0.43304843304843305,
            sound_speed: 735.7380928771742,
            damping: 0.25,
            membrane_hourglass: 0.01,
            flexural_hourglass: 0.01,
            factor: native::ORIGINAL_FACTOR,
        }
    }
    #[test]
    fn compiled_length_timestep_and_stiffness_match() {
        validate().unwrap();
    }
    #[test]
    fn law58_current_geometry_and_processed_controls_match_source() {
        validate_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_timestep_source.json.gz"
        ))
        .unwrap();
    }
    #[test]
    fn viscosity_and_hourglass_limits_reduce_the_timestep() {
        let p = parameters();
        let original = p.evaluate().unwrap();
        let strong = native::Parameters {
            membrane_hourglass: 2.,
            flexural_hourglass: 2.,
            ..p
        }
        .evaluate()
        .unwrap();
        let undamped = native::Parameters { damping: 0., ..p }.evaluate().unwrap();
        assert!(strong.dt < original.dt);
        assert!(original.dt < undamped.dt);
        assert!(strong.translation_stiffness > original.translation_stiffness);
        assert_eq!(original.rotation_stiffness, 0.);
        assert_eq!(native::ORIGINAL_FACTOR, 0.8999999761581421);
    }
    #[test]
    fn invalid_geometry_and_overflow_are_rejected() {
        let p = parameters();
        assert!(
            native::Parameters {
                local: [0.; 6],
                ..p
            }
            .evaluate()
            .is_err()
        );
        assert!(
            native::Parameters {
                damping: f64::MAX,
                ..p
            }
            .evaluate()
            .is_err()
        );
        assert!(
            native::Parameters {
                area: f64::NAN,
                ..p
            }
            .evaluate()
            .is_err()
        );
        assert!(
            native::Parameters {
                membrane_hourglass: -1.,
                ..p
            }
            .evaluate()
            .is_err()
        );
        let zero = native::Parameters {
            membrane_hourglass: 0.,
            flexural_hourglass: 0.,
            ..p
        }
        .evaluate()
        .unwrap();
        assert_eq!(zero.dt, p.evaluate().unwrap().dt);
    }
}
