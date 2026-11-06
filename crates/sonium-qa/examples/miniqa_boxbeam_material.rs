//! Original BOXBEAM five-point plasticity, resultants and work checks.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The full BOXBEAM driver consumes the remaining mesh fields."
)]
#[path = "../bin/support/boxbeam_model.rs"]
mod model;
#[path = "../bin/support/boxbeam_material.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    area: f64,
    thickness: f64,
    membrane: [f64; 3],
    curvature: [f64; 3],
    shear: [f64; 2],
    old: native::State,
    new: native::State,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/material_runtime_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let model = model::Model::original()?;
    let material = native::Material {
        young: model.material.young,
        poisson: model.material.poisson,
        hardening: model.material.hardening,
    };
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 30438
        || f.controls.len() != 5382
    {
        return Err("Original material scope changed".into());
    }
    let mut worst = [0_f64; 6];
    let mut plastic = 0;
    let mut yielding = 0;
    for (i, c) in f.controls.iter().enumerate() {
        if c.cycle != [0, 1, 2, 100, 1000, 4000][i / 897]
            || c.element != (i % 897 + 1) as i64
            || !model.quads.contains_key(&c.element)
        {
            return Err("Original material epoch or physical shell missing".into());
        }
        let thickness = model.quads[&c.element].geometry.thickness;
        if c.thickness != thickness || (c.cycle == 0 && native::State::new(thickness)? != c.old) {
            return Err("Original constant section or virgin material state changed".into());
        }
        let out = native::advance(
            &c.old,
            material,
            native::Increment {
                area: c.area,
                thickness: c.thickness,
                membrane: c.membrane,
                curvature: c.curvature,
                shear: c.shear,
            },
        )?;
        let actual = [
            out.points.iter().flat_map(|p| p.stress).collect::<Vec<_>>(),
            out.points.iter().map(|p| p.plastic).collect(),
            out.force.to_vec(),
            out.moment.to_vec(),
            out.energy.to_vec(),
            vec![out.thickness],
        ];
        let expected = [
            c.new
                .points
                .iter()
                .flat_map(|p| p.stress)
                .collect::<Vec<_>>(),
            c.new.points.iter().map(|p| p.plastic).collect(),
            c.new.force.to_vec(),
            c.new.moment.to_vec(),
            c.new.energy.to_vec(),
            vec![c.new.thickness],
        ];
        for k in 0..6 {
            for (a, b) in actual[k].iter().zip(&expected[k]) {
                let error = (a - b).abs() / b.abs().max(1.);
                worst[k] = worst[k].max(error);
                if !error.is_finite() || error > 2e-13 {
                    return Err(format!(
                        "Material control cycle {},shell {},field {k}:native {a},source {b},error {error}",
                        c.cycle, c.element
                    ));
                }
            }
        }
        for (old, new) in c.old.points.iter().zip(&c.new.points) {
            plastic += usize::from(new.plastic > 0.);
            yielding += usize::from(new.plastic > old.plastic);
        }
    }
    Ok(
        serde_json::json!({"shell_controls":5382,"point_controls":26910,"plastic_point_states":plastic,"yielding_point_updates":yielding,
        "error_fields":["stress","plastic_strain","membrane_shear_resultants","bending_resultants","reported_energy","reported_thickness"],"worst_scaled_errors":worst,
        "original_ipla":0,"original_ithk":0,"original_membrane_viscosity":0,"source_history_values_unchanged":30438,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"All897 original five-point LAW2 shells at six source epochs,including plastic loading/unloading. Native material and reported-work kernel only;independent frame/strain/force/contact/transient evolution and full-case qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: BOXBEAM five-point LAW2 material controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn material() -> native::Material {
        native::Material {
            young: 210000.,
            poisson: 0.300000012,
            hardening: [206., 450., 0.5],
        }
    }
    fn increment() -> native::Increment {
        native::Increment {
            area: 10.,
            thickness: 0.913999975,
            membrane: [1e-5, 0., 0.],
            curvature: [0.; 3],
            shear: [0.; 2],
        }
    }
    #[test]
    fn all_original_point_resultant_and_work_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn nonfinite_and_overflow_errors_preserve_committed_state() {
        let old = native::State::new(increment().thickness).unwrap();
        let saved = old.clone();
        let mut inc = increment();
        inc.membrane[0] = f64::NAN;
        assert!(native::advance(&old, material(), inc).is_err());
        inc = increment();
        inc.membrane[0] = f64::MAX;
        assert!(native::advance(&old, material(), inc).is_err());
        assert_eq!(old, saved);
    }
    #[test]
    fn diagnostic_thinning_does_not_change_constant_physical_section() {
        let old = native::State::new(increment().thickness).unwrap();
        let mut changed = old.clone();
        changed.thickness *= 0.5;
        let a = native::advance(&old, material(), increment()).unwrap();
        let b = native::advance(&changed, material(), increment()).unwrap();
        assert_eq!(a.points, b.points);
        assert_eq!(a.force, b.force);
        assert_eq!(a.moment, b.moment);
        assert_eq!(a.energy, b.energy);
        assert_ne!(a.thickness, b.thickness);
    }
}
