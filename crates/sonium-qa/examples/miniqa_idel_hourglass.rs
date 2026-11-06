//! Original IDEL yield-limited hourglass compiled-source controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/chsti_hourglass.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Control {
    parameters: native::Parameters,
    mode: i32,
    velocity: [[f64; 6]; 4],
    old: [f64; 5],
    history: [f64; 5],
    forces: [[f64; 4]; 5],
    stiffness: [f64; 2],
    work: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/hourglass_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.controls.len() != 96
    {
        return Err("IDEL CHSTI3 source scope changed".into());
    }
    let mut worst = [0_f64; 4];
    let mut history = [0.; 5];
    let mut capped = [0; 3];
    for (i, c) in f.controls.iter().enumerate() {
        if i % 16 == 0 {
            history = [0.; 5];
        }
        if c.mode != 2 {
            return Err("IDEL requires ISMSTR2".into());
        }
        for (a, b) in history.iter().zip(c.old) {
            if (a - b).abs() > 3e-15 * b.abs().max(1.) {
                return Err("source history discontinuity".into());
            }
        }
        let r = native::evaluate(c.parameters, &c.velocity, history)?;
        history = r.history;
        let actual = [
            r.forces.iter().flatten().copied().collect::<Vec<_>>(),
            r.history.to_vec(),
            r.stiffness.to_vec(),
            vec![r.work],
        ];
        let expected = [
            c.forces.iter().flatten().copied().collect::<Vec<_>>(),
            c.history.to_vec(),
            c.stiffness.to_vec(),
            vec![c.work],
        ];
        for (k, (a, b)) in actual.iter().zip(expected).enumerate() {
            for (a, b) in a.iter().zip(b) {
                let e = (a - b).abs() / b.abs().max(1.);
                worst[k] = worst[k].max(e);
                if !e.is_finite() || e > 3e-15 {
                    return Err(format!("CHSTI3 {i} field{k}: native{a},source{b},error{e}"));
                }
            }
        }
        let p = c.parameters;
        let caps = [
            0.5 * p.yield_stress * p.thickness * p.area.sqrt() * p.hm,
            0.5 * p.yield_stress * p.thickness * p.area.sqrt() * p.hm,
            0.25 * p.yield_stress * p.thickness * p.thickness * p.hf,
        ];
        for j in 0..3 {
            if r.history[j].abs() == caps[j] {
                capped[j] += 1;
            }
        }
    }
    if capped.contains(&0) {
        return Err("yield cap controls inactive".into());
    }
    Ok(
        serde_json::json!({"controls":96,"capped_histories":capped,"errors_force_history_stiffness_work":worst,"full_case_qualified":false,"physical_work_certified":false}),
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
    fn full_pinned_chsti3_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn invalid_inputs_and_overflow_are_atomic() {
        let c = fixture().unwrap().controls.remove(0);
        let old = c.old;
        let mut p = c.parameters;
        p.dt = f64::NAN;
        assert!(native::evaluate(p, &c.velocity, old).is_err());
        p = c.parameters;
        p.dt = f64::MAX;
        p.off = 1.;
        p.young = f64::MAX;
        assert!(native::evaluate(p, &c.velocity, old).is_err());
        assert_eq!(c.old, old);
    }
    #[test]
    fn rigid_translation_has_zero_force_and_work() {
        let c = fixture().unwrap().controls.remove(0);
        let mut p = c.parameters;
        p.off = 1.;
        p.dt = 0.001;
        let r = native::evaluate(p, &[[1., 2., 3., 0., 0., 0.]; 4], [0.; 5]).unwrap();
        assert_eq!(r.forces, [[0.; 4]; 5]);
        assert_eq!(r.work, 0.);
    }
}
