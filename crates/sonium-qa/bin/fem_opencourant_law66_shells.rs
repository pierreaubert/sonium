//! Original LAW66 two-shell native trajectory and full history parity.
//!
//! Both original and half-step external references are mandatory. The shell
//! geometry-work defect affects observations only, never native mechanics.

// Rust guideline compliant 2026-02-21

#[path = "support/law66_shells.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;
const ID: &str = "fem.opencourant.law66-shells.native-parity.v1";
const ORIGINAL: &str = include_str!("../goldens/miniqa/LOIS/LOI66/test_shell.json");
const HALF: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI66/test_shell/reference.json"
);
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI66/test_shell/original_engine.rad"
);
const HALF_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI66/test_shell/refined_engine.rad"
);
const STARTER_SHA: &str = "68a525582c41c5ea020009cd620b7df5f50ee8a9d2637a3a78c21c308be0f8c8";
const ENGINE_SHA: &str = "2a32b22e1db5e0373953096c772981d6c8beffb2794f386baafaeb20a7898f92";
const MESH: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI66/test_shell/original_mesh.inc"
);
const MESH_SHA: &str = "a8fb02b5ed54f770c0f7b78636cbc129bf837d893adad46327a35d4ce1e66de4";
const DT: f64 = 1e-5;
fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn validate_refinement(engine: &str) -> Result<(), String> {
    if sha(MESH) != MESH_SHA
        || sha(ENGINE) != ENGINE_SHA
        || engine != format!("{ENGINE}\n/DT\n0.45 0.0\n")
    {
        return Err("changed more than the reference timestep scale".into());
    }
    Ok(())
}
fn validate(g: &Golden, engine: &str) -> Result<(), String> {
    if g.schema != "opencourant-golden-v1"
        || g.case != "LOIS/LOI66/test_shell"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(engine)
        || g.channels.len() != 63
    {
        return Err("reference identity, deck hashes, termination or coverage mismatch".into());
    }
    if g.time.len() != 15
        || g.time[0] != 0.0
        || *g.time.last().unwrap() < 1.4
        || !g
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !g.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete reference trajectory".into());
    }
    for (name, c) in &g.channels {
        if c.values.len() != g.time.len() || !c.values.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid history {name}"));
        }
    }
    for (name, target, tolerance) in [("MASS", 0.42, 1e-12), ("ADDED MASS", 0.0, 1e-12)] {
        if g.channels
            .get(name)
            .ok_or("missing mass history")?
            .values
            .iter()
            .any(|v| (v - target).abs() > tolerance)
        {
            return Err("reference mass changed".into());
        }
    }
    Ok(())
}
fn run() -> Result<QaResult, String> {
    validate_refinement(HALF_ENGINE)?;
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    let half: Golden = serde_json::from_str(HALF).map_err(|e| e.to_string())?;
    validate(&original, ENGINE_SHA)?;
    validate(&half, &sha(HALF_ENGINE))?;
    if original.channels.keys().ne(half.channels.keys()) {
        return Err("refinement changed physical coverage".into());
    }
    run_references(&original, &half)
}
fn run_references(original: &Golden, half: &Golden) -> Result<QaResult, String> {
    validate(original, ENGINE_SHA)?;
    validate(half, &sha(HALF_ENGINE))?;
    let coarse = native::solve(DT)?;
    let fine = native::solve(DT / 2.0)?;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("Original OpenCourant LOIS/LOI66/test_shell plus unchanged-starter half-step verification")
        .reference_checksum(format!("original-sha256:{};half-sha256:{}",sha(ORIGINAL),sha(HALF)))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};included-mesh-sha256:{MESH_SHA};original-engine-sha256:{ENGINE_SHA};half-engine-sha256:{}",sha(HALF_ENGINE)))
        .dimension("two original four-node shells, four free lateral DOFs, prescribed axial motion, full time 1.5")
        .formulation("native LAW66 plane-stress plasticity, original rate table, evolving thickness and lateral nodal dynamics; leading geometry-work observation defect")
        .tolerance("all 62 physical histories at both external timesteps <=1%; native half-step <=0.1%; absolute RMS floor 1e-8; physical work balance <=1e-4; constrained radial yield <=1e-10; reference identity <=2e-6")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END);
    let work_scale: f64 = fine.last().unwrap().bodies.iter().map(|b| b.work).sum();
    let balance = fine
        .iter()
        .map(|s| s.balance().abs() / work_scale)
        .fold(0.0_f64, f64::max);
    let expected = -1.0 / (1.0_f64 - 0.32 + 0.32 * 0.32).sqrt();
    let stress = fine.last().unwrap().bodies[0].stress;
    let analytic = (stress[0] - expected)
        .abs()
        .max((stress[1] - 0.32 * expected).abs());
    result = result
        .metric("native_physical_work_balance", balance)
        .maximum("native_physical_work_balance", 1e-4)
        .metric("native_constrained_radial_yield_error", analytic)
        .maximum("native_constrained_radial_yield_error", 1e-10);
    let mut temporal = 0.0_f64;
    for (label, g) in [("original", original), ("half", half)] {
        let mut reference_balance = 0.0_f64;
        for i in 0..g.time.len() {
            let get = |name: &str| {
                g.channels
                    .get(name)
                    .map(|c| c.values[i])
                    .ok_or("missing energy history")
            };
            let residual = get("NO NAME")? - get("INTERNAL ENERGY")? - get("KINETIC ENERGY")?
                + get("EXTERNAL WORK")?;
            reference_balance = reference_balance.max(residual.abs() / work_scale);
        }
        let key = format!("reference_identity:{label}");
        result = result.metric(&key, reference_balance).maximum(key, 2e-6);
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
                let observation_dt = g
                    .channels
                    .get("TIME STEP")
                    .ok_or("missing observation step")?
                    .values[i];
                let f = native::at(&fine, time, name, observation_dt)?;
                let c = native::at(&coarse, time, name, observation_dt)?;
                if !f.is_finite() || !c.is_finite() {
                    return Err("nonfinite native observation".into());
                }
                error += weight * (f - reference.values[i]).powi(2);
                scale += weight * reference.values[i].powi(2);
                change += weight * (f - c).powi(2);
            }
            let floor = 1e-8 * g.time.last().unwrap().sqrt();
            let metric = format!("history_budget:{label}:{name}");
            result = result
                .metric(&metric, error.sqrt() / (floor + 0.01 * scale.sqrt()))
                .maximum(metric, 1.0);
            temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
        }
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
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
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
    fn both_reference_steps_pass_all_histories() {
        let r = run().unwrap();
        assert_eq!(r.status, QaStatus::Passed, "{:?}", r.message);
        r.release_eligible().unwrap();
    }
    #[test]
    fn changed_lateral_stress_fails_even_with_unchanged_energy() {
        let mut a: Golden = serde_json::from_str(ORIGINAL).unwrap();
        let b: Golden = serde_json::from_str(HALF).unwrap();
        for v in &mut a.channels.get_mut("spec 1000001 compr ~2").unwrap().values {
            *v *= 1.2;
        }
        assert_eq!(run_references(&a, &b).unwrap().status, QaStatus::Failed);
    }
    #[test]
    fn altered_mass_physics_or_missing_history_is_rejected() {
        assert!(validate_refinement(&HALF_ENGINE.replace("0.45 0.0", "0.45 0.001")).is_err());
        let mut a: Golden = serde_json::from_str(ORIGINAL).unwrap();
        a.channels.get_mut("ADDED MASS").unwrap().values[1] = 1e-6;
        assert!(validate(&a, ENGINE_SHA).is_err());
        let r = native::solve(DT).unwrap();
        assert!(native::at(&r, 0.5, "missing", 0.001).is_err());
        assert!(native::at(&r[..10], 0.005, "MASS", 0.001).is_err());
    }
}
