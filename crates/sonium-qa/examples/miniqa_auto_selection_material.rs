//! Checks original evolving QEPH material points, section forces and work.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Only shared section state is consumed by this IPLA1/ITHK1 example."
)]
#[path = "../bin/support/boxbeam_material.rs"]
mod base_material;
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_material.rs"]
mod native;
use serde::Deserialize;
#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    old: native::State,
    new: native::State,
    increment: native::Increment,
    yield_stress: f64,
    plastic_factor: [f64; 2],
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/material_runtime_source.json.gz"
        )
        .as_slice(),
    ))
    .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 26400
        || f.controls.len() != 2898
    {
        return Err("changed original QEPH material scope".into());
    }
    let m = model::Model::original()?;
    let material = native::Material::original(&m);
    let cycles = [0, 1, 2, 100, 1000, 4000, 10000, 30000, 49000];
    let shell_ids = m
        .shells
        .iter()
        .map(|q| q.id)
        .collect::<std::collections::BTreeSet<_>>();
    let mut seen = std::collections::BTreeSet::new();
    let mut worst = [0_f64; 8];
    let mut yielding = 0;
    for (index, c) in f.controls.iter().enumerate() {
        // The source optimizes element order across part groups. Constitutive
        // controls must cover each physical ID once, independently of that order.
        if c.cycle != cycles[index / 322]
            || !shell_ids.contains(&c.element)
            || !seen.insert((c.cycle, c.element))
        {
            return Err("missing original QEPH shell or epoch".into());
        }
        if c.cycle == 0 && c.old != native::State::new(m.thickness)? {
            return Err("changed original virgin material".into());
        }
        let update = native::advance(&c.old, material, c.increment)?;
        let out = &update.state;
        let actual = [
            out.points.iter().flat_map(|p| p.stress).collect::<Vec<_>>(),
            out.points.iter().map(|p| p.plastic).collect(),
            out.force.to_vec(),
            out.moment.to_vec(),
            vec![out.thickness],
            out.energy.to_vec(),
            vec![update.yield_stress],
            update.plastic_factor.to_vec(),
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
            vec![c.new.thickness],
            c.new.energy.to_vec(),
            vec![c.yield_stress],
            c.plastic_factor.to_vec(),
        ];
        for (group, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            for (a, b) in actual.iter().zip(expected) {
                let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
                worst[group] = worst[group].max(error);
                if error > 2e-11 {
                    return Err(format!(
                        "QEPH material cycle{} shell{} group{group}: {a} != {b}, error{error}",
                        c.cycle, c.element
                    ));
                }
            }
        }
        if out
            .points
            .iter()
            .zip(c.old.points)
            .any(|(a, b)| a.plastic > b.plastic)
        {
            yielding += 1;
        }
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":2898,"material_point_updates":14490,
        "yielding_controls":yielding,"maximum_scaled_errors":worst,"source_values_preserved":26400,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Original IPLA1/ITHK1 section/material/viscosity/work and QEPH yield/plastic factors; full coupled shell trajectory remains separate."}),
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
    fn original_evolving_sections_match_source() {
        validate().unwrap();
    }
    #[test]
    fn nonfinite_increment_preserves_input_state() {
        let m = model::Model::original().unwrap();
        let material = native::Material::original(&m);
        let old = native::State::new(m.thickness).unwrap();
        let input = native::Increment {
            area: 1.,
            thickness: m.thickness,
            membrane: [f64::NAN; 3],
            curvature: [0.; 3],
            shear: [0.; 2],
            dt: 1e-7,
        };
        assert!(native::advance(&old, material, input).is_err());
        assert_eq!(old, native::State::new(m.thickness).unwrap());
    }
    #[test]
    fn elastic_plane_stress_updates_physical_thickness() {
        let m = model::Model::original().unwrap();
        let material = native::Material::original(&m);
        let old = native::State::new(m.thickness).unwrap();
        let out = native::advance(
            &old,
            material,
            native::Increment {
                area: 25.,
                thickness: m.thickness,
                membrane: [1e-6, 0., 0.],
                curvature: [0.; 3],
                shear: [0.; 2],
                dt: 1e-7,
            },
        )
        .unwrap();
        let expected = m.thickness * (1. - m.poisson * 1e-6 / (1. - m.poisson));
        assert!((out.state.thickness - expected).abs() < 1e-14);
        assert!(out.state.points.iter().all(|p| p.plastic == 0.));
        assert!(out.state.energy[0] > 0.);
    }
    #[test]
    fn zero_time_virgin_initialization_is_finite() {
        let m = model::Model::original().unwrap();
        let material = native::Material::original(&m);
        let old = native::State::new(m.thickness).unwrap();
        let out = native::advance(
            &old,
            material,
            native::Increment {
                area: 1.,
                thickness: m.thickness,
                membrane: [0.; 3],
                curvature: [0.; 3],
                shear: [0.; 2],
                dt: 0.,
            },
        )
        .unwrap();
        assert_eq!(out.state, old);
        assert_eq!(out.yield_stress, 270.);
        assert_eq!(out.plastic_factor, [1.; 2]);
    }
}
