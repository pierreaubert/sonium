//! LAW19 quadrilateral material/force/work loading controls, separate from bag qualification.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared quad also supplies finite-step numerical advance checked by the velocity diagnostic."
)]
#[path = "../bin/support/leak_fabric19_quad.rs"]
mod native;

use flate2::read::GzDecoder;
use native::{Fabric19Quad, QuadStep};
use serde::Deserialize;
use sonium_fem::physics::solid::plasticity::fabric19::ExplicitFabric19;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Point {
    material_stress: [f64; 5],
    reference_stress: [f64; 3],
    shell_stress: [f64; 5],
}

#[derive(Deserialize)]
struct Control {
    element: i64,
    folded: [[f64; 3]; 4],
    unfolded: [[f64; 3]; 4],
    increments: [[f64; 5]; 4],
    states: [Point; 4],
    force: [f64; 24],
    material_work: f64,
}

#[derive(Deserialize)]
struct Reference {
    commit: String,
    full_case_qualified: bool,
    direction: [f64; 2],
    thickness: f64,
    shear_factor: f64,
    controls: Vec<Control>,
}

fn initialize(data: &Reference, control: &Control) -> Result<Fabric19Quad, String> {
    let law = ExplicitFabric19::new([0.38; 2], 0.35, [0.14; 3], 8e-7, 0.01, 1.)?;
    let mut quad = Fabric19Quad::new(
        control.folded,
        control.unfolded,
        law,
        data.direction,
        data.thickness,
        data.shear_factor,
    )?;
    quad.update(QuadStep {
        corners: control.unfolded,
        increments: [[0.; 5]; 4],
        time: 0.,
        reference_start: 0.,
    })?;
    Ok(quad)
}

fn compare(
    a: f64,
    b: f64,
    name: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / (1. + b.abs());
    if !a.is_finite() || !b.is_finite() || error > 1e-12 {
        return Err(format!("{name}: {a} != {b}, scaled error {error}"));
    }
    let entry = worst.entry(name).or_default();
    *entry = entry.max(error);
    Ok(())
}

fn validate(data: &Reference) -> Result<BTreeMap<&'static str, f64>, String> {
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.controls.len() != 588
        || data.thickness != 0.3
        || data.direction != [0.6, 0.8]
        || data.shear_factor != 5. / 6.
    {
        return Err("invalid original LAW19 quad control scope".into());
    }
    let ids: std::collections::BTreeSet<_> = data.controls.iter().map(|c| c.element).collect();
    if ids.len() != 588 {
        return Err("duplicate original quadrilateral".into());
    }
    let mut worst = BTreeMap::new();
    for control in &data.controls {
        let mut quad = initialize(data, control)?;
        let response = quad.update(QuadStep {
            corners: control.folded,
            increments: control.increments,
            time: 1.,
            reference_start: 0.,
        })?;
        for (actual, expected) in response.force.into_iter().zip(control.force) {
            compare(actual, expected, "force", &mut worst)?;
        }
        compare(
            response.material_work,
            control.material_work,
            "material work",
            &mut worst,
        )?;
        compare(
            response.material_work_increment,
            control.material_work,
            "material work increment",
            &mut worst,
        )?;
        let states = quad.material_states();
        for (gauss, state) in states.iter().enumerate() {
            for (actual, expected) in state.stress.iter().chain(&state.reference_stress).zip(
                control.states[gauss]
                    .material_stress
                    .iter()
                    .chain(&control.states[gauss].reference_stress),
            ) {
                compare(*actual, *expected, "material history", &mut worst)?;
            }
            for (actual, expected) in response.shell_stress[gauss]
                .iter()
                .zip(&control.states[gauss].shell_stress)
            {
                compare(*actual, *expected, "shell stress", &mut worst)?;
            }
        }
    }
    Ok(worst)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args()
        .nth(1)
        .ok_or("expected source quad control JSON.gz")?;
    let data: Reference = serde_json::from_reader(GzDecoder::new(File::open(input)?))?;
    let worst = validate(&data)?;
    let result = serde_json::json!({"full_case_qualified": false,
        "scope": "Controlled unfolded-to-folded loading on all588 original LAW19 quads with a controlled rotated fiber; not original bag dynamics",
        "quadrilaterals":588, "material_points":2352,
        "scaled_component_tolerance":1e-12, "worst_scaled_errors":worst});
    if let Some(output) = std::env::args().nth(2) {
        std::fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{result}");
    println!("SUCCESS: LAW19 quad loading controls; original bag transient remains unqualified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> Reference {
        serde_json::from_reader(GzDecoder::new(
            &include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric19_quad_source.json.gz")
                [..],
        ))
        .unwrap()
    }

    #[test]
    fn all_original_quad_material_histories_forces_and_work_match_source_composition() {
        validate(&reference()).unwrap();
    }

    #[test]
    fn a_corrupted_source_force_is_rejected() {
        let mut data = reference();
        data.controls[0].force[0] += 1e-5;
        assert!(validate(&data).is_err());
    }

    #[test]
    fn late_gauss_work_overflow_does_not_commit_any_quad_histories() {
        let data = reference();
        let control = &data.controls[0];
        let mut quad = initialize(&data, control).unwrap();
        let old = quad.material_states();
        let mut step = QuadStep {
            corners: control.folded,
            increments: control.increments,
            time: 1.,
            reference_start: 0.,
        };
        step.increments[3][3] = f64::MAX;
        assert!(quad.update(step).is_err());
        assert_eq!(quad.material_states(), old);
        step.increments = control.increments;
        let response = quad.update(step).unwrap();
        let mut worst = BTreeMap::new();
        compare(
            response.material_work,
            control.material_work,
            "work",
            &mut worst,
        )
        .unwrap();
        for (actual, expected) in response.force.into_iter().zip(control.force) {
            compare(actual, expected, "force", &mut worst).unwrap();
        }
    }
}
