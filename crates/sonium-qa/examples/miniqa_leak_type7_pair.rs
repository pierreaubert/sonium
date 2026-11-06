//! Pinned original TYPE7 quad/triangle pair geometry and force controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_type7_pair.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Expected {
    secondary_force: [f64; 3],
    master_forces: [[f64; 3]; 4],
    normal: [f64; 3],
    weights: [f64; 4],
    overlap: f64,
    tangent: f64,
}
#[derive(Deserialize)]
struct Control {
    #[serde(flatten)]
    input: native::Input,
    response: Option<Expected>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/type7_pair_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let data = fixture()?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.controls.len() != 22032
    {
        return Err("invalid TYPE7 source control scope".into());
    }
    let mut worst: f64 = 0.;
    let mut worst_detail = String::new();
    let mut active = 0;
    let mut triangles = 0;
    for (control, c) in data.controls.into_iter().enumerate() {
        let got = native::evaluate(c.input)?;
        if got.is_some() != c.response.is_some() {
            return Err("TYPE7 pair activation mismatch".into());
        }
        if let (Some(r), Some(e)) = (got, c.response) {
            active += 1;
            triangles += usize::from(c.input.triangle);
            let actual: Vec<_> = r
                .secondary_force
                .into_iter()
                .chain(r.master_forces.into_iter().flatten())
                .chain(r.normal)
                .chain(r.weights)
                .chain([r.overlap, r.tangent])
                .collect();
            let expected = e
                .secondary_force
                .into_iter()
                .chain(e.master_forces.into_iter().flatten())
                .chain(e.normal)
                .chain(e.weights)
                .chain([e.overlap, e.tangent]);
            for (component, (a, b)) in actual.into_iter().zip(expected).enumerate() {
                let error = (a - b).abs() / b.abs().max(1.);
                if error > worst {
                    worst = error;
                    worst_detail =
                        format!("control {control},component {component},native {a},source {b}");
                }
            }
            if r.normal_dissipation < 0.
                || r.deactivate_secondary
                || !r.elastic_energy.is_finite()
                || !r.kinematic_dt.is_finite()
            {
                return Err("invalid TYPE7 work/time observation".into());
            }
        }
    }
    if worst > 2e-12 {
        return Err(format!("TYPE7 source error:{worst};{worst_detail}"));
    }
    Ok(
        serde_json::json!({"source_controls":22032,"original_quads":588,"original_triangles":24,"active_controls":active,"active_triangle_controls":triangles,"worst_scaled_component_error":worst,"full_case_qualified":false,"scope":"Pinned full I7DST3 and selected uncurved,untied I7FOR3 point-force/tangent controls on every original folded quad/triangle;no full-case qualification."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original TYPE7 quad and triangle pair controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_original_quad_and_triangle_matches_pinned_pair_controls() {
        validate().unwrap();
    }
    fn input() -> native::Input {
        native::Input {
            master: [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            master_velocity: [[0.; 3]; 4],
            secondary: [0.5, 0.5, 0.8],
            secondary_velocity: [0.; 3],
            secondary_mass: 0.0001,
            pair_stiffness: 0.13,
            gap: 1.,
            dt: 0.001,
            triangle: false,
        }
    }
    #[test]
    fn source_near_closure_requests_secondary_deactivation() {
        let mut i = input();
        i.secondary[2] = 0.;
        let r = native::evaluate(i).unwrap().unwrap();
        assert!(r.deactivate_secondary);
        assert_eq!(r.secondary_force, [0.; 3]);
        assert_eq!(r.tangent, 0.);
    }
    #[test]
    fn source_opening_damping_can_retain_a_tensile_normal_force() {
        let mut i = input();
        i.secondary_velocity = [0., 0., 10000.];
        let r = native::evaluate(i).unwrap().unwrap();
        assert!(r.secondary_force[2] < 0.);
        assert!(r.normal_dissipation > 0.);
    }
    #[test]
    fn invalid_mass_and_inconsistent_triangle_slots_are_rejected() {
        let mut i = input();
        i.secondary_mass = f64::NAN;
        assert!(native::evaluate(i).is_err());
        i = input();
        i.triangle = true;
        assert!(native::evaluate(i).is_err());
    }
    #[test]
    fn overflowing_finite_geometry_is_rejected_instead_of_treated_as_separated() {
        let mut i = input();
        i.secondary = [f64::MAX; 3];
        assert!(native::evaluate(i).is_err());
    }
}
