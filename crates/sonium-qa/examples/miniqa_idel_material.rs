//! Original IDEL three-point plasticity, resultants and work checks.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The full IDEL driver consumes the remaining mesh fields."
)]
#[path = "../bin/support/idel_model.rs"]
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
    old: native::ThreePoint,
    new: native::ThreePoint,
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
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/material_runtime_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let model = model::Model::original()?;
    let material = native::Material {
        young: 10.,
        poisson: 0.35,
        hardening: [0.1, 0.2, 1.],
    };
    let ids: Vec<_> = model
        .quads
        .iter()
        .map(|e| e.id)
        .chain(model.triangles.iter().map(|e| e.id))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 92726
        || f.controls.len() != 5728
    {
        return Err("Original material scope changed".into());
    }
    let mut worst = [0_f64; 6];
    let mut plastic = 0;
    let mut yielding = 0;
    for (i, c) in f.controls.iter().enumerate() {
        if c.cycle
            != [
                0, 1, 2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300,
            ][i / 358]
            || c.element != ids[i % 358] as i64
        {
            return Err("Original material epoch or physical shell missing".into());
        }
        let thickness = 3.;
        if c.thickness != thickness
            || (c.cycle == 0 && native::ThreePoint::new(thickness)? != c.old)
        {
            return Err("Original constant section or virgin material state changed".into());
        }
        let out = native::advance_three(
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
        serde_json::json!({"shell_controls":5728,"point_controls":17184,"plastic_point_states":plastic,"yielding_point_updates":yielding,
        "error_fields":["stress","plastic_strain","membrane_shear_resultants","bending_resultants","reported_energy","reported_thickness"],"worst_scaled_errors":worst,
        "original_ipla":0,"original_ithk":0,"original_membrane_viscosity":0,"source_history_values_unchanged":92726,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"All350 original quads and8 triangles with NPT3 at sixteen source epochs,including previously plastified unloading states. Native material and reported-work kernel only;independent frame/strain/force/contact/transient evolution and full-case qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: IDEL three-point LAW2 material controls;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_original_quad_and_triangle_three_point_material_matches_source() {
        let result = super::validate().unwrap();
        assert!(result["plastic_point_states"].as_u64().unwrap() > 0);
    }
}
