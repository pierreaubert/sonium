//! Actual original IDEL three-point plastic-work source controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/boxbeam_material.rs"]
mod material;
#[path = "../bin/support/boxbeam_plastic.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Control {
    cycle: usize,
    element: usize,
    area: f64,
    thickness: f64,
    old: [material::Point; 3],
    new: [material::Point; 3],
    previous_work: f64,
    work: f64,
    widths: [f64; 3],
}
#[derive(Deserialize)]
struct Yielding {
    area: f64,
    thickness: f64,
    membrane: [f64; 3],
    shear: [f64; 2],
    curvature: [f64; 3],
    old: material::ThreePoint,
    new: material::ThreePoint,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
    active_controls: usize,
    yielding_sections: Vec<Yielding>,
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/plastic_runtime_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.controls.len() != 23628
        || f.source_history_values_unchanged != 92726
    {
        return Err("IDEL plastic source scope changed".into());
    }
    let mut worst = 0_f64;
    let mut active = 0;
    for c in &f.controls {
        if c.widths != [0.75, 1.5, 0.75] {
            return Err("original point widths changed".into());
        }
        let result = native::advance_three(c.previous_work, &c.old, &c.new, c.area, c.thickness)?;
        active += usize::from(c.work > c.previous_work);
        let error = (result - c.work).abs() / c.work.abs().max(1.);
        worst = worst.max(error);
        if !error.is_finite() || error > 3e-15 {
            return Err(format!(
                "IDEL plastic cycle{},element{}:native{},source{}",
                c.cycle, c.element, result, c.work
            ));
        }
    }
    if f.yielding_sections.len() != active {
        return Err("incomplete active source sections".into());
    }
    let values = |s: &material::ThreePoint| {
        s.points
            .iter()
            .flat_map(|p| p.stress.into_iter().chain([p.plastic]))
            .chain(s.force)
            .chain(s.moment)
            .chain(s.energy)
            .chain([s.thickness])
            .collect::<Vec<_>>()
    };
    for c in &f.yielding_sections {
        let result = material::advance_three(
            &c.old,
            material::Material {
                young: 10.,
                poisson: 0.35,
                hardening: [0.1, 0.2, 1.],
            },
            material::Increment {
                area: c.area,
                thickness: c.thickness,
                membrane: c.membrane,
                curvature: c.curvature,
                shear: c.shear,
            },
        )?;
        for (a, b) in values(&result).into_iter().zip(values(&c.new)) {
            let error = (a - b).abs() / b.abs().max(1.);
            worst = worst.max(error);
            if !error.is_finite() || error > 3e-15 {
                return Err(format!("active NPT3 section mismatch native{a},source{b}"));
            }
        }
    }
    if active == 0 || active != f.active_controls {
        return Err("inactive/missing source plastic loading controls".into());
    }
    Ok(
        serde_json::json!({"controls":f.controls.len(),"active_controls":active,"active_full_section_controls":f.yielding_sections.len(),"worst_scaled_error":worst,"source_history_values_unchanged":92726,"full_case_qualified":false,"physical_work_certified":false}),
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
    #[test]
    fn active_three_point_plastic_work_matches_original_source() {
        super::validate().unwrap();
    }
}
