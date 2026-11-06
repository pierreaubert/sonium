//! BOXBEAM hourglass history/force/stiffness/work compiled-source controls.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The complete BOXBEAM driver consumes the remaining model fields."
)]
#[path = "../bin/support/boxbeam_model.rs"]
mod model;
#[path = "../bin/support/boxbeam_hourglass.rs"]
mod native;
#[path = "../bin/support/ams_timestep.rs"]
mod timestep;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    cycle: Option<usize>,
    element: Option<usize>,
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
    source_history_values_unchanged: Option<usize>,
    controls: Vec<Control>,
}
#[derive(Deserialize)]
struct MassQuad {
    nodes: [i64; 4],
    increment: f64,
    enabled: bool,
}
#[derive(Deserialize)]
struct MassEpoch {
    cycle: usize,
    quads: Vec<MassQuad>,
}
#[derive(Deserialize)]
struct MassFixture {
    commit: String,
    full_case_qualified: bool,
    nodes: usize,
    quads: usize,
    epochs: Vec<MassEpoch>,
}
fn fixture() -> Result<Fixture, String> {
    load("hourglass_source.json.gz")
}
fn load(name: &str) -> Result<Fixture, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam")
        .join(name);
    serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn compare(fixture: Fixture, runtime: bool) -> Result<[f64; 5], String> {
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.controls.len() != if runtime { 2691 } else { 288 }
        || (runtime && fixture.source_history_values_unchanged != Some(30438))
    {
        return Err("BOXBEAM CHVIS3 source control scope changed".into());
    }
    let physical = if runtime {
        Some(model::Model::original()?)
    } else {
        None
    };
    let mass: Option<MassFixture> = if runtime {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/AMS/boxbeam/ams_runtime_source.json.gz");
        Some(
            serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    if mass.as_ref().is_some_and(|m| {
        m.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
            || m.full_case_qualified
            || m.nodes != 979
            || m.quads != 897
            || m.epochs.len() != 3
            || m.epochs.iter().any(|e| e.quads.len() != 897)
    }) {
        return Err("Original AMS matrix fixture scope changed".into());
    }
    let mut worst = [0_f64; 5];
    let mut history = [0.; 5];
    let mut histories = BTreeMap::new();
    let mut increments = BTreeMap::new();
    for (i, c) in fixture.controls.iter().enumerate() {
        if runtime {
            if c.cycle != Some(i / 897) || c.element != Some(i % 897 + 1) {
                return Err("Incomplete or unordered original CHVIS3 runtime epochs".into());
            }
            history = *histories.entry(i % 897 + 1).or_insert([0.; 5]);
        } else if i % 16 == 0 {
            history = [0.; 5];
        }
        for (a, b) in history.iter().zip(c.old) {
            if (a - b).abs() > 3e-15 * b.abs().max(1.) {
                return Err("BOXBEAM CHVIS3 prior history diverged".into());
            }
        }
        let out = native::evaluate(c.parameters, c.mode, &c.velocity, history)?;
        history = out.history;
        if runtime {
            histories.insert(i % 897 + 1, history);
            let physical = physical.as_ref().ok_or("missing native physical mesh")?;
            let mass = mass.as_ref().ok_or("missing source mass epochs")?;
            let cycle = i / 897;
            let index = i % 897;
            let element = index + 1;
            let epoch = mass.epochs.get(cycle).ok_or("missing source mass epoch")?;
            let expected = epoch
                .quads
                .get(index)
                .ok_or("missing source shell increment")?;
            // The engine reorders shells by solver groups. Match unchanged
            // physical connectivity rather than interpreting internal offsets as IDs.
            let q = physical
                .quads
                .values()
                .find(|q| q.nodes == expected.nodes)
                .ok_or("source shell connectivity absent from native physical deck")?;
            if epoch.cycle != cycle || expected.nodes != q.nodes || !expected.enabled {
                return Err(format!(
                    "Original AMS coefficient topology changed:cycle {cycle}/{},element {element},source {:?},native {:?},enabled {}",
                    epoch.cycle, expected.nodes, q.nodes, expected.enabled
                ));
            }
            // Original /DT/AMS: factor .67, target .0015. MSC is the
            // physical per-corner element mass, computed from native geometry.
            let update = timestep::update(
                timestep::Element {
                    stiffness: out.stiffness[0],
                    mass: q.geometry.lumped_masses(physical.material.density)[0],
                    increment: *increments.entry(element).or_insert(0.),
                    off: c.parameters.off,
                    void: 1.,
                },
                0.0015,
                0.67,
            )?;
            let error =
                (update.increment - expected.increment).abs() / expected.increment.abs().max(1.);
            if error > 3e-15 {
                return Err(format!(
                    "Native CHVIS3/CDT3 increment mismatch at cycle {cycle},element {element}: {error}"
                ));
            }
            if update.timestep.is_none() {
                return Err("Active original shell lost its AMS timestep".into());
            }
            worst[4] = worst[4].max(error);
            increments.insert(element, update.increment);
        }
        let actual = [
            out.forces.iter().flatten().copied().collect::<Vec<_>>(),
            out.history.to_vec(),
            out.stiffness.to_vec(),
            vec![out.work],
        ];
        let expected = [
            c.forces.iter().flatten().copied().collect::<Vec<_>>(),
            c.history.to_vec(),
            c.stiffness.to_vec(),
            vec![c.work],
        ];
        for (k, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            for (a, b) in actual.iter().zip(expected) {
                let error = (a - b).abs() / b.abs().max(1.);
                worst[k] = worst[k].max(error);
                if !error.is_finite() || error > 3e-15 {
                    return Err(format!(
                        "CHVIS3 control {i},field {k}:native {a},source {b},error {error}"
                    ));
                }
            }
        }
    }
    Ok(worst)
}
fn validate() -> Result<serde_json::Value, String> {
    let controlled = compare(fixture()?, false)?;
    let runtime = load("hourglass_runtime_source.json.gz")?;
    let nonzero = runtime
        .controls
        .iter()
        .filter(|c| c.forces.iter().flatten().any(|v| *v != 0.))
        .count();
    let actual = compare(runtime, true)?;
    Ok(
        serde_json::json!({"compiled_controls":288,"actual_runtime_controls":2691,
        "error_fields":["force","history","stiffness","reported_work","mass_increment"],
        "original_shells":897,"actual_nonzero_force_controls":nonzero,
        "controlled_errors":controlled,"actual_errors":actual,"source_history_values_unchanged":30438,
        "full_case_qualified":false,"physical_work_certified":false,
        "original_hourglass_coefficients":[0.01,0.01,0.01],"original_igtyp":1,
        "scope":"Pinned full CHVIS3 IHBE1 isotropic AMS kernel and all original shells at cycles0-2 only;full independent BOXBEAM shell/contact evolution and transient/work qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: BOXBEAM CHVIS3 controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_full_chvis3_stateful_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn invalid_input_and_overflow_leave_prior_history_unchanged() {
        let controls = fixture().unwrap().controls;
        let c = &controls[0];
        let old = c.old;
        let mut p = c.parameters;
        p.dt = f64::NAN;
        assert!(native::evaluate(p, c.mode, &c.velocity, old).is_err());
        p = c.parameters;
        p.young = f64::MAX;
        p.off = 1.;
        p.dt = f64::MAX;
        assert!(native::evaluate(p, c.mode, &c.velocity, old).is_err());
        assert!(native::evaluate(c.parameters, 3, &c.velocity, old).is_err());
        p = c.parameters;
        p.px1 = 0.;
        p.px2 = 0.;
        p.py1 = 0.;
        p.py2 = 0.;
        assert!(native::evaluate(p, c.mode, &c.velocity, old).is_err());
        assert_eq!(c.old, old);
    }
    #[test]
    fn rigid_translation_produces_no_hourglass_force_or_work() {
        let c = fixture().unwrap().controls.remove(0);
        let mut p = c.parameters;
        p.off = 1.;
        p.dt = 0.0015;
        let out = native::evaluate(p, 2, &[[1., 2., 3., 0., 0., 0.]; 4], [0.; 5]).unwrap();
        assert_eq!(out.forces, [[0.; 4]; 5]);
        assert_eq!(out.work, 0.);
    }
}
