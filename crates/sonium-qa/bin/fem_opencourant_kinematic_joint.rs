//! Full original KJOINT2 trajectory with fixed automatic-penalty normalization.
//!
//! Resolving the original timestep-dependent penalty before reference refinement
//! preserves the physical discrete model. Native timesteps are independent.

// Rust guideline compliant 2026-02-21

#[path = "support/kinematic_joint.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.kinematic-joint.native-parity.v1";
const ORIGINAL: &str = include_str!("../goldens/miniqa/RESSORT/kjoint2.json");
const REFERENCE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/kjoint2/reference.json"
);
const STARTER: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/kjoint2/original_starter.rad"
);
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/kjoint2/original_engine.rad"
);
const REFINED_STARTER: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/kjoint2/refined_starter.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/kjoint2/refined_engine.rad"
);
const STARTER_SHA: &str = "c198814041872b63d230641d5755d3d247e465cbd5c325512f671f59855b3291";
const ENGINE_SHA: &str = "9f1e100fefb3b286a6781c3d63a8073a3ffe3625d62a52bc1f488de71855a88a";
const DT: f64 = 1e-4;

fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn validate_refinement(starter: &str, engine: &str) -> Result<(), String> {
    if sha(STARTER) != STARTER_SHA || sha(ENGINE) != ENGINE_SHA {
        return Err("original input hash mismatch".into());
    }
    if engine != ENGINE.replace("0 1.475e-3", "0 1.475e-4") {
        return Err("unexpected engine change".into());
    }
    let old: Vec<_> = STARTER.lines().collect();
    let new: Vec<_> = starter.lines().collect();
    if old.len() != new.len() {
        return Err("starter line count changed".into());
    }
    let mut changes = 0;
    for (i, (a, b)) in old.iter().zip(&new).enumerate() {
        if a == b {
            continue;
        }
        changes += 1;
        if i < 3 || old[i - 3] != "/PROP/TYPE45/1" {
            return Err("changed a physical card outside joint penalty normalization".into());
        }
        let a: Vec<_> = a.split_whitespace().collect();
        let b: Vec<f64> = b
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| "invalid normalized penalty card")?;
        if a != ["1", "0", "0", "0.01", "0", "0", "0"]
            || b.len() != 7
            || b[0] != 1.0
            || (b[1] / native::penalty() - 1.0).abs() > 1e-12
            || b[2..] != [1.0, 0.01, 0.0, 0.0, 0.0]
        {
            return Err("penalty normalization changed original parameters".into());
        }
    }
    if changes != 1 {
        return Err("missing explicit original penalty".into());
    }
    Ok(())
}
fn reference(original: bool) -> Result<(Golden, &'static str), String> {
    validate_refinement(REFINED_STARTER, REFINED_ENGINE)?;
    let source = if original { ORIGINAL } else { REFERENCE };
    let golden: Golden = serde_json::from_str(source).map_err(|e| e.to_string())?;
    let expected: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    let starter = if original { STARTER } else { REFINED_STARTER };
    let engine = if original { ENGINE } else { REFINED_ENGINE };
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "RESSORT/kjoint2"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != sha(starter)
        || golden.meta.deck_sha256.engine.as_deref() != Some(sha(engine).as_str())
        || golden.channels.keys().ne(expected.channels.keys())
        || golden.channels.len() != 80
    {
        return Err("reference identity, termination or coverage mismatch".into());
    }
    if golden.time.len() < 1000
        || golden.time[0] != 0.0
        || *golden.time.last().unwrap() < 20.0
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete reference trajectory".into());
    }
    for (name, c) in &golden.channels {
        if c.values.len() != golden.time.len() || !c.values.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid history {name}"));
        }
    }
    Ok((golden, source))
}
fn channel(
    run: &[native::Sample],
    time: f64,
    name: &str,
    observation_dt: f64,
) -> Result<f64, String> {
    let s = native::at(run, time)?;
    let old = native::at(run, (time - 0.5 * observation_dt).max(0.0))?;
    let damping = 0.01 * (native::penalty() * native::MASS / 2.0).sqrt();
    if let Some((label, index)) = name.rsplit_once(" ~") {
        let index = index.parse::<usize>().map_err(|e| e.to_string())?;
        if (label == "rigid body master nodes 5 rb1_master" || label == "spring nodes 1 n1")
            && (1..=6).contains(&index)
        {
            return Ok(0.0);
        }
        if (label == "rigid body master nodes 6 rb2_master" || label == "spring nodes 2 n2")
            && (1..=6).contains(&index)
        {
            return Ok(if index <= 3 {
                s.q[index - 1]
            } else {
                old.v[index - 4]
            });
        }
        if label == "rb 1 rb1" || label == "rb 2 rb2" {
            let first = label == "rb 1 rb1";
            let sign = if first { 1.0 } else { -1.0 };
            // RBODY histories accumulate the current force/velocity before
            // writing: right-endpoint impulse and one-step-leading angle.
            let force = native::penalty() * s.q[2] + damping * s.v[2];
            let j = s.impulse[2] + 0.5 * observation_dt * force;
            let torque = s.impulse[5] + 0.5 * observation_dt * s.q[5];
            return match index {
                1 | 2 | 4 | 7 | 8 => Ok(0.0),
                3 => Ok(sign * j),
                5 => Ok(if first { -75.0 * j } else { 0.0 }),
                6 => Ok(sign * torque),
                9 => Ok(if first {
                    0.0
                } else {
                    s.q[5] + observation_dt * s.v[5]
                }),
                _ => Err(format!("unsupported channel {name}")),
            };
        }
        if label == "th_spring 30 spring" {
            return match index {
                1 => Ok(1.0),
                2 | 3 | 5 | 6 | 8 | 9 | 11 | 12 => Ok(0.0),
                4 => Ok(native::penalty() * s.q[2] + damping * old.v[2]),
                7 | 13 => Ok(s.q[5]),
                10 | 15 => Ok(s.q[2]),
                14 => Ok(s.elastic() + s.dissipated),
                _ => Err(format!("unsupported channel {name}")),
            };
        }
        return Err(format!("unsupported channel {name}"));
    }
    match name {
        "MASS" => Ok(2.0 * native::MASS),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(s.elastic() + s.dissipated),
        "KINETIC ENERGY" => Ok(s.kinetic()),
        "ROTATION ENERGY" => Ok(s.rotation()),
        "EXTERNAL WORK" => Ok(native::LOAD * s.q[2]),
        "NO NAME" => {
            Ok(s.elastic() + s.dissipated + s.kinetic() + s.rotation() - native::LOAD * s.q[2])
        }
        "Z-MOMENTUM" => Ok(native::MASS * s.v[2]),
        "X-MOMENTUM"
        | "Y-MOMENTUM"
        | "ADDED MASS"
        | "PERCENTAGE ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "HOURGLASS ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PLASTIC WORK" => Ok(0.0),
        _ => Err(format!("unsupported channel {name}")),
    }
}
fn run(original: bool) -> Result<QaResult, String> {
    let (g, source) = reference(original)?;
    let coarse = native::solve(DT)?;
    let fine = native::solve(DT / 2.0)?;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("Original OpenCourant RESSORT/kjoint2; explicit original automatic penalty before timestep refinement")
        .reference_checksum(format!("sha256:{}",sha(source)))
        .input_checksum(format!("starter-sha256:{};engine-sha256:{}",g.meta.deck_sha256.starter,g.meta.deck_sha256.engine.as_deref().unwrap()))
        .dimension("two original rigid blocks, six free generalized DOFs, full 20.01 seconds")
        .formulation("native six-axis bushing, corner-mass rigid inertia and checked Newmark dynamics with finite slave rotation")
        .tolerance("all 79 physical histories L2 <=1%; half-step <=0.1%; absolute RMS floor 1e-8; native work balance <=1e-4; rigid invariant <=1e-10")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END-1e-10);
    let peak_work = fine
        .iter()
        .map(|s| (native::LOAD * s.q[2]).abs())
        .fold(0.0_f64, f64::max);
    let balance = fine
        .iter()
        .map(|s| s.energy_residual().abs() / peak_work)
        .fold(0.0_f64, f64::max);
    let rigid = fine.iter().map(|s| s.rigid_defect).fold(0.0_f64, f64::max);
    let momentum = fine
        .iter()
        .map(|s| {
            (s.impulse[2] + native::MASS * s.v[2] - native::LOAD * s.time).abs()
                / (native::LOAD * native::END)
        })
        .fold(0.0_f64, f64::max);
    let angular = fine
        .iter()
        .map(|s| {
            (s.impulse[5] + native::INERTIA * s.v[5] - native::INERTIA * 0.01).abs()
                / (native::INERTIA * 0.01)
        })
        .fold(0.0_f64, f64::max);
    let reference_work = g.channels["EXTERNAL WORK"]
        .values
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let reference_balance = (0..g.time.len())
        .map(|i| {
            let value = |name: &str| g.channels[name].values[i];
            (value("NO NAME")
                - value("INTERNAL ENERGY")
                - value("KINETIC ENERGY")
                - value("ROTATION ENERGY")
                + value("EXTERNAL WORK"))
            .abs()
                / reference_work
        })
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_energy_balance", balance)
        .maximum("native_energy_balance", 1e-4)
        .metric("rigid_geometry_defect", rigid)
        .maximum("rigid_geometry_defect", 1e-10)
        .metric("native_momentum_balance", momentum)
        .maximum("native_momentum_balance", 1e-10)
        .metric("native_angular_momentum_balance", angular)
        .maximum("native_angular_momentum_balance", 1e-10)
        .metric("reference_energy_identity", reference_balance)
        .maximum("reference_energy_identity", 2e-6);
    let mut temporal = 0.0_f64;
    for (name, reference) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        let mut error = 0.0;
        let mut scale = 0.0;
        let mut change = 0.0;
        for (i, &time) in g.time.iter().enumerate() {
            let weight = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(time)
                    - if i > 0 { g.time[i - 1] } else { time });
            let observation_dt = g.channels["TIME STEP"].values[i];
            if !observation_dt.is_finite() || observation_dt <= 0.0 {
                return Err("invalid observation timestep".into());
            }
            let f = channel(&fine, time, name, observation_dt)?;
            let c = channel(&coarse, time, name, observation_dt)?;
            if !f.is_finite() || !c.is_finite() {
                return Err("nonfinite native channel".into());
            }
            error += weight * (f - reference.values[i]).powi(2);
            scale += weight * reference.values[i].powi(2);
            change += weight * (f - c).powi(2);
        }
        let floor = 1e-8 * g.time.last().unwrap().sqrt();
        let metric = format!("history_budget:{name}");
        result = result
            .metric(&metric, error.sqrt() / (floor + 0.01 * scale.sqrt()))
            .maximum(metric, 1.0);
        temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
    }
    result = result
        .metric("temporal_error_budget_fraction", temporal)
        .maximum("temporal_error_budget_fraction", 1.0);
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(e);
    }
    Ok(result)
}
fn main() -> ExitCode {
    let result = run(std::env::args().any(|a| a == "--original-reference"))
        .unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(s) => println!("QA_RESULT: {s}"),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    println!("{}", if passed { "SUCCESS" } else { "FAILED" });
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_only_resolves_original_penalty_and_changes_timestep() {
        validate_refinement(REFINED_STARTER, REFINED_ENGINE).unwrap();
        assert!(validate_refinement(STARTER, REFINED_ENGINE).is_err());
        assert!(
            validate_refinement(&REFINED_STARTER.replace("100000", "99999"), REFINED_ENGINE)
                .is_err()
        );
        assert!(
            validate_refinement(REFINED_STARTER, &REFINED_ENGINE.replace("20.01", "19.01"))
                .is_err()
        );
        assert!(
            validate_refinement(
                &REFINED_STARTER.replace("4.974553949444e+05", "9.949107898888e+05"),
                REFINED_ENGINE
            )
            .is_err()
        );
    }

    #[test]
    fn complete_native_joint_passes_all_histories_and_invariants() {
        let result = run(false).unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{:?}", result.message);
        result.release_eligible().unwrap();
    }

    #[test]
    fn coarse_original_reference_is_not_silently_promoted() {
        let result = run(true).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
    }

    #[test]
    fn unknown_observations_and_out_of_range_times_fail_closed() {
        let run = native::solve(0.001).unwrap();
        assert!(channel(&run, 1.0, "th_spring 999 spring ~4", 0.001).is_err());
        assert!(channel(&run, 1.0, "th_spring 30 spring ~16", 0.001).is_err());
        assert!(native::at(&run, native::END + 0.1).is_err());
        assert!(native::at(&[], 0.0).is_err());
    }
}
