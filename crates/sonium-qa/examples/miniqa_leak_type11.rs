//! Pinned original TYPE11 geometry and frictionless pair-force diagnostics.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/leak_type11_pair.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Control {
    #[serde(flatten)]
    input: native::Input,
    response: [f64; 26],
    deactivated: i32,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/type11_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let data = fixture()?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.controls.len() != 1944
    {
        return Err("invalid TYPE11 fixture scope".into());
    }
    let mut worst: f64 = 0.;
    let mut active = 0;
    for c in &data.controls {
        let r = native::evaluate(c.input)?;
        if r.deactivate_secondary != (c.deactivated == -1) {
            return Err("TYPE11 edge deactivation flag mismatch".into());
        }
        active += usize::from(r.active);
        let actual: Vec<_> = r
            .geometry
            .weights
            .into_iter()
            .chain(r.normal)
            .chain([
                r.geometry.penetration_squared,
                r.overlap,
                r.force_gap,
                r.tangent,
                r.signed_normal_force,
                r.elastic_energy,
                r.kinematic_dt,
            ])
            .chain(r.forces.into_iter().flatten())
            .collect();
        for (got, expected) in actual.into_iter().zip(c.response) {
            worst = worst.max((got - expected).abs() / expected.abs().max(1.));
        }
    }
    if worst > 2e-12 {
        return Err(format!("TYPE11 source mismatch:{worst}"));
    }
    let runtime_error = runtime_controls()?;
    Ok(
        serde_json::json!({"source_controls":data.controls.len(),"active_controls":active,"worst_scaled_component_error":worst,"actual_runtime_pairs":1805,"actual_runtime_worst_scaled_error":runtime_error,"full_case_qualified":false,"scope":"Selected TYPE11 I11DST3 geometry,IGSTI5 harmonic pair stiffness,INACTI0/IVIS2=0 frictionless force/tangent/energy/scatter. Also audits1805 actual original pair force inputs/outputs. Near-closure flags match source;original edge construction,initial exclusions and full-case assembly remain incomplete."}),
    )
}

#[derive(Deserialize)]
struct RuntimeControl {
    input: Vec<f64>,
    output: Vec<f64>,
}
#[derive(Deserialize)]
struct RuntimeFixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<RuntimeControl>,
}
fn runtime_controls() -> Result<f64, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/contact_startup/type11_runtime.json.gz");
    let data: RuntimeFixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.controls.len() != 1805
    {
        return Err("invalid TYPE11 actual-runtime fixture".into());
    }
    let mut worst: f64 = 0.;
    for c in data.controls {
        let a = &c.input;
        let b = &c.output;
        if a.len() != 42 || b.len() != 56 || a[11..13] != [0., 0.] || a[40..] != [0.05, 0.] {
            return Err("unsupported actual TYPE11 runtime flags".into());
        }
        let gap = a[15];
        let delta = [a[17], a[18], a[19]];
        let g = native::Geometry {
            weights: [a[20], a[21], a[22], a[23]],
            delta,
            penetration_squared: (gap * gap
                - delta[0] * delta[0]
                - delta[1] * delta[1]
                - delta[2] * delta[2])
                .max(0.),
        };
        let velocity = std::array::from_fn(|i| std::array::from_fn(|j| a[28 + 3 * i + j]));
        let r =
            native::evaluate_admitted(g, a[16], gap, a[4], velocity, [a[24], a[25], a[26], a[27]])?;
        let actual: Vec<_> = [r.force_gap, r.tangent]
            .into_iter()
            .chain(r.normal)
            .chain(r.geometry.weights)
            .chain([a[24], a[25], a[26], a[27]])
            .chain(a[28..42].iter().copied())
            .chain([r.overlap, r.signed_normal_force])
            .chain(r.forces.into_iter().flatten())
            .collect();
        for (got, &expected) in actual.into_iter().zip(&b[15..]) {
            worst = worst.max((got - expected).abs() / expected.abs().max(1.));
        }
    }
    if worst > 2e-12 {
        return Err(format!(
            "Actual TYPE11 force/tangent/scatter mismatch:{worst}"
        ));
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: selected original TYPE11 pair controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_pinned_type11_geometry_and_force_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn actual_original_type11_runtime_forces_match() {
        runtime_controls().unwrap();
    }
    #[test]
    fn pair_scatter_preserves_linear_and_angular_momentum_and_work() {
        for c in fixture().unwrap().controls {
            let r = native::evaluate(c.input).unwrap();
            if !r.active {
                continue;
            }
            let points = [
                c.input.secondary[0],
                c.input.secondary[1],
                c.input.main[0],
                c.input.main[1],
            ];
            let velocities = [
                c.input.secondary_velocity[0],
                c.input.secondary_velocity[1],
                c.input.main_velocity[0],
                c.input.main_velocity[1],
            ];
            let mut resultant = [0.; 3];
            let mut moment = [0.; 3];
            let mut power = 0.;
            let mut scale = 1.;
            for ((p, v), f) in points.into_iter().zip(velocities).zip(r.forces) {
                for i in 0..3 {
                    resultant[i] += f[i];
                    power += v[i] * f[i];
                    scale += f[i].abs();
                    moment[i] += p[(i + 1) % 3] * f[(i + 2) % 3] - p[(i + 2) % 3] * f[(i + 1) % 3];
                }
            }
            assert!(
                resultant
                    .into_iter()
                    .chain(moment)
                    .all(|x| x.abs() < 1e-12 * scale)
            );
            assert!((power + r.elastic_energy_rate + r.normal_dissipation).abs() < 1e-12 * scale);
            assert!(r.normal_dissipation >= 0.);
        }
    }
    #[test]
    fn near_closure_requests_removal_and_invalid_input_is_rejected() {
        let mut input = fixture().unwrap().controls[0].input;
        input.secondary[0][2] = 0.001;
        input.secondary[1][2] = 0.001;
        assert!(native::evaluate(input).unwrap().deactivate_secondary);
        input.dt = 0.;
        assert!(native::evaluate(input).is_err());
        input.dt = 0.01;
        input.secondary[0][0] = f64::NAN;
        assert!(native::evaluate(input).is_err());
    }
}
