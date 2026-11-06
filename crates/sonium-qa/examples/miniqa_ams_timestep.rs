//! Independent selected-shell AMS update checks against compiled CDT3.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/ams_timestep.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    stiffness: f64,
    mass: f64,
    old: f64,
    off: f64,
    void: f64,
    target: f64,
    factor: f64,
    increment: f64,
    timestep: Option<f64>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<Control>,
}

fn validate() -> Result<serde_json::Value, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/timestep_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.controls.len() != 576
    {
        return Err("selected-shell AMS source control scope changed".into());
    }
    let mut worst = 0_f64;
    let mut active = 0;
    for c in &fixture.controls {
        let actual = native::update(
            native::Element {
                stiffness: c.stiffness,
                mass: c.mass,
                increment: c.old,
                off: c.off,
                void: c.void,
            },
            c.target,
            c.factor,
        )?;
        worst = worst.max((actual.increment - c.increment).abs() / c.increment.abs().max(1.));
        match (actual.timestep, c.timestep) {
            (Some(a), Some(b)) => {
                active += 1;
                worst = worst.max((a - b).abs() / b.abs().max(1e-30));
            }
            (None, None) => {}
            _ => return Err("source AMS active-element mask differs".into()),
        }
    }
    if !worst.is_finite() || worst > 2e-15 {
        return Err(format!("selected-shell AMS source error {worst}"));
    }
    Ok(
        serde_json::json!({"controls":fixture.controls.len(),"eligible_controls":active,
        "worst_scaled_source_error":worst,"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Pinned full CDT3 selected-shell increment and timestep update only. Native evolving STI/MSC,full shell/contact dynamics and original case histories remain required."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: selected-shell AMS timestep controls;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn element() -> native::Element {
        native::Element {
            stiffness: 100000.,
            mass: 0.01,
            increment: 0.,
            off: 1.,
            void: 1.,
        }
    }
    #[test]
    fn full_compiled_cdt3_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn stiffness_unloading_and_target_reduction_retain_added_mass() {
        let mut e = element();
        let loaded = native::update(e, 0.0015, 0.67).unwrap();
        assert!(loaded.increment > 0.);
        assert!((loaded.timestep.unwrap() - 0.0015).abs() < 1e-18);
        e.increment = loaded.increment;
        e.stiffness *= 0.01;
        let unloaded = native::update(e, 0.00075, 0.67).unwrap();
        assert_eq!(loaded.increment, unloaded.increment);
        assert!(unloaded.timestep.unwrap() > loaded.timestep.unwrap());
        e.stiffness = 2e6;
        let reloaded = native::update(e, 0.0015, 0.67).unwrap();
        assert!(reloaded.increment > loaded.increment);
    }
    #[test]
    fn zero_off_skips_but_zero_offg_remains_eligible() {
        let mut e = element();
        e.void = 0.;
        let zero = native::update(e, 0.0015, 0.67).unwrap();
        assert!(zero.timestep.is_some());
        e.off = 0.5;
        let fractional = native::update(e, 0.0015, 0.67).unwrap();
        assert_eq!(zero.increment, fractional.increment);
        assert_eq!(zero.timestep, fractional.timestep);
        e.increment = 3.;
        e.off = 0.;
        let skipped = native::update(e, 0.0015, 0.67).unwrap();
        assert_eq!(skipped.increment, 3.);
        assert!(skipped.timestep.is_none());
    }
    #[test]
    fn nonfinite_inputs_and_overflow_are_rejected_before_max() {
        for value in [f64::NAN, f64::INFINITY, -1.] {
            let mut e = element();
            e.stiffness = value;
            assert!(native::update(e, 0.0015, 0.67).is_err());
        }
        assert!(native::update(element(), f64::MAX, 0.67).is_err());
        assert!(native::update(element(), 0.0015, 0.).is_err());
        let mut e = element();
        e.mass = f64::MAX;
        assert!(native::update(e, 0.0015, 0.67).is_err());
        e = element();
        e.increment = f64::NAN;
        assert!(native::update(e, 0.0015, 0.67).is_err());
    }
}
