//! Original IDEL TYPE7 unfiltered viscous Coulomb source controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_type7_pair.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};
#[derive(Deserialize)]
struct Expected {
    secondary_force: [f64; 3],
    master_forces: [[f64; 3]; 4],
    normal: [f64; 3],
    weights: [f64; 4],
    overlap: f64,
    tangent: f64,
    friction_work: f64,
}
#[derive(Deserialize)]
struct Control {
    element: usize,
    #[serde(flatten)]
    input: native::Input,
    response: Option<Expected>,
    friction: f64,
    viscosity: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    starter_sha256: String,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/friction_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let data = fixture()?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.physical_work_certified
        || data.starter_sha256 != "09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48"
        || data.controls.len() != 15048
    {
        return Err("invalid TYPE7 source control scope".into());
    }
    let mut worst: f64 = 0.;
    let mut worst_detail = String::new();
    let mut active = 0;
    let mut triangles = 0;
    let mut faces = BTreeMap::<usize, usize>::new();
    let mut friction_work_controls = 0;
    for (control, c) in data.controls.into_iter().enumerate() {
        *faces.entry(c.element).or_default() += 1;
        if c.friction != 0.1 || c.viscosity != 1. {
            return Err("original friction controls changed".into());
        }
        let got = native::evaluate_friction_terms(c.input, c.friction, c.viscosity)?;
        if got.is_some() != c.response.is_some() {
            return Err("TYPE7 pair activation mismatch".into());
        }
        if let (Some((r, _, work)), Some(e)) = (got, c.response) {
            active += 1;
            friction_work_controls += usize::from(work > 0.);
            triangles += usize::from(c.input.triangle);
            let actual: Vec<_> = r
                .secondary_force
                .into_iter()
                .chain(r.master_forces.into_iter().flatten())
                .chain(r.normal)
                .chain(r.weights)
                .chain([r.overlap, r.tangent, work])
                .collect();
            let expected = e
                .secondary_force
                .into_iter()
                .chain(e.master_forces.into_iter().flatten())
                .chain(e.normal)
                .chain(e.weights)
                .chain([e.overlap, e.tangent, e.friction_work]);
            for (component, (a, b)) in actual.into_iter().zip(expected).enumerate() {
                let error = (a - b).abs() / b.abs().max(1.);
                if !error.is_finite() {
                    return Err("nonfinite friction control".into());
                }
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
    if faces.len() != 418 || faces.values().any(|n| *n != 36) || friction_work_controls == 0 {
        return Err("incomplete original friction coverage".into());
    }
    if worst > 2e-12 {
        return Err(format!("TYPE7 source error:{worst};{worst_detail}"));
    }
    Ok(
        serde_json::json!({"source_controls":15048,"original_faces":418,"original_triangle_faces":8,"active_controls":active,"positive_friction_work_controls":friction_work_controls,"active_triangle_controls":triangles,"worst_scaled_component_error":worst,"full_case_qualified":false,"scope":"Pinned full I7DST3 and selected I7FOR3 IFQ0 force/stiffness/friction-work controls on all418 original IDEL interface faces;startup admission and full coupled evolution remain required."}),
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
    fn every_original_interface_face_matches_source_friction() {
        validate().unwrap();
    }
    #[test]
    fn invalid_friction_is_rejected() {
        let c = fixture().unwrap().controls.remove(0);
        assert!(native::evaluate_friction_terms(c.input, f64::NAN, 1.).is_err());
        assert!(native::evaluate_friction_terms(c.input, 0.1, -1.).is_err());
    }
}
