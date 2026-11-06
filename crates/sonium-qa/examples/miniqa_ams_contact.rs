//! Validates native contact inertia against complete compiled I7SMS2 controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/ams_contact.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    selected: i32,
    tangent: f64,
    elastic: f64,
    damping: f64,
    friction: f64,
    weights: [f64; 4],
    target: f64,
    factor: f64,
    interface_target: f64,
    interface_factor: f64,
    #[serde(rename = "override")]
    override_target: f64,
    timestep: Option<f64>,
    count: usize,
    increments: [f64; 4],
    endpoints: [[i64; 2]; 4],
    masters: Option<[i64; 4]>,
    secondary: Option<i64>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<Control>,
    source_history_values_unchanged: Option<usize>,
}

fn check(path: &Path, expected: usize) -> Result<(usize, f64), String> {
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.controls.len() != expected
        || (expected == 35 && fixture.source_history_values_unchanged != Some(30438))
    {
        return Err("original local I7SMS2 control scope changed".into());
    }
    let mut worst = 0_f64;
    let mut couplings = 0;
    for c in &fixture.controls {
        let actual = native::update(
            native::Contact {
                selected: c.selected,
                tangent: c.tangent,
                elastic: c.elastic,
                damping: c.damping,
                friction: c.friction,
                weights: c.weights,
            },
            native::Controls {
                target: c.target,
                factor: c.factor,
                interface_target: c.interface_target,
                interface_factor: c.interface_factor,
                override_target: c.override_target,
            },
        )?;
        if actual.timestep != c.timestep {
            return Err("source contact timestep differs".into());
        }
        let mut index = 0;
        for (corner, value) in actual.increments.iter().enumerate() {
            if let Some(value) = value {
                if c.endpoints[index]
                    != [
                        c.secondary.unwrap_or(20),
                        c.masters.unwrap_or([11, 12, 13, 14])[corner],
                    ]
                {
                    return Err("source contact shape-weight connectivity differs".into());
                }
                worst = worst
                    .max((value - c.increments[index]).abs() / c.increments[index].abs().max(1.));
                index += 1;
            }
        }
        if index != c.count {
            return Err("source contact sparse entry count differs".into());
        }
        couplings += index;
    }
    if !worst.is_finite() || worst > 2e-15 {
        return Err(format!("contact inertia source error {worst}"));
    }
    Ok((couplings, worst))
}

fn validate() -> Result<serde_json::Value, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("goldens/miniqa-refined/AMS/boxbeam");
    let compiled = check(&root.join("contact_mass_source.json.gz"), 432)?;
    let runtime = check(&root.join("contact_mass_runtime_source.json.gz"), 35)?;
    if runtime.0 != 140 {
        return Err("original actual contact inertia coverage differs".into());
    }
    Ok(
        serde_json::json!({"compiled_controls":432,"compiled_coupling_controls":compiled.0,
        "actual_controls":35,"actual_coupling_controls":runtime.0,
        "worst_scaled_source_error":compiled.1,"worst_scaled_runtime_error":runtime.1,
        "source_history_values_unchanged":30438,"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Complete original I7SMS2 local positive-node mass coefficients and all140 actual startup matrix couplings only. Native contact geometry,initial-overlap treatment,force coefficients and full transient/history/work qualification remain required."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: local AMS contact inertia;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn contact() -> native::Contact {
        native::Contact {
            selected: 1,
            tangent: 1.,
            elastic: 100000.,
            damping: 0.3,
            friction: 0.,
            weights: [0.25; 4],
        }
    }
    fn controls() -> native::Controls {
        native::Controls {
            target: 0.0015,
            factor: 0.67,
            interface_target: 0.00075,
            interface_factor: 0.91,
            override_target: 0.,
        }
    }
    #[test]
    fn unchanged_full_i7sms2_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn invalid_or_overflowing_coefficients_cannot_produce_mass() {
        let mut c = contact();
        c.weights[3] = f64::NAN;
        assert!(native::update(c, controls()).is_err());
        c = contact();
        c.elastic = -1.;
        assert!(native::update(c, controls()).is_err());
        let mut t = controls();
        t.target = f64::MAX;
        assert!(native::update(contact(), t).is_err());
        t = controls();
        t.factor = 0.;
        assert!(native::update(contact(), t).is_err());
    }
    #[test]
    fn target_refinement_reduces_elastic_and_damping_inertia_at_distinct_rates() {
        let mut c = contact();
        c.damping = 0.;
        let a = native::update(c, controls()).unwrap().increments[0].unwrap();
        let mut t = controls();
        t.target *= 0.5;
        let b = native::update(c, t).unwrap().increments[0].unwrap();
        assert_eq!(b, 0.25 * a);
        c.elastic = 0.;
        c.damping = 0.3;
        let a = native::update(c, controls()).unwrap().increments[0].unwrap();
        let b = native::update(c, t).unwrap().increments[0].unwrap();
        assert_eq!(b, 0.5 * a);
    }
}
