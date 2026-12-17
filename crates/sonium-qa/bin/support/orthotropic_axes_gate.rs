//! Full original LAW12/14 orientation gates with independently refined references.

// Rust guideline compliant 2026-02-21

#[path = "orthotropic_axes.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;
const DT: f64 = 0.002;
struct Case {
    id: &'static str,
    name: &'static str,
    original: &'static str,
    reference: &'static str,
    half: &'static str,
    engine: &'static str,
    refined_engine: &'static str,
    half_engine: &'static str,
    starter_sha: &'static str,
    engine_sha: &'static str,
}
macro_rules! case {
    ($id:literal,$name:literal,$starter:literal,$engine:literal) => {
        Case {
            id: $id,
            name: $name,
            starter_sha: $starter,
            engine_sha: $engine,
            original: include_str!(concat!("../../goldens/miniqa/", $name, ".json")),
            reference: include_str!(concat!(
                "../../goldens/miniqa-refined/",
                $name,
                "/reference.json"
            )),
            half: include_str!(concat!(
                "../../goldens/miniqa-refined/",
                $name,
                "/half_reference.json"
            )),
            engine: include_str!(concat!(
                "../../goldens/miniqa-refined/",
                $name,
                "/original_engine.rad"
            )),
            refined_engine: include_str!(concat!(
                "../../goldens/miniqa-refined/",
                $name,
                "/refined_engine.rad"
            )),
            half_engine: include_str!(concat!(
                "../../goldens/miniqa-refined/",
                $name,
                "/half_engine.rad"
            )),
        }
    };
}
fn config(law: u8) -> Result<Case, String> {
    match law {
        12 => Ok(case!(
            "fem.opencourant.law12-axes.native-parity.v1",
            "LOIS/LOI12/test1",
            "1871e75dd4ffb2f32c5e08ba30d741039f097f36ae84ebaa85ead7813dea4a05",
            "e94bbe7be0e7c873b54023c3c3421c93b865bd46b6cba7736ca483a8c6b5a818"
        )),
        14 => Ok(case!(
            "fem.opencourant.law14-axes.native-parity.v1",
            "LOIS/LOI14",
            "aaef52b5b3b91acea6ad56c7bba1711c272997f908f1b5c592e9fe481d054fd6",
            "52225617e3b12fbe812b65fbe756695f558b0ce546558ceb5aff6568d32d5ad0"
        )),
        _ => Err("unsupported orientation law".into()),
    }
}
fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn validate_refinement(c: &Case, engine: &str, scale: &str) -> Result<(), String> {
    if sha(c.engine) != c.engine_sha || engine != c.engine.replace("0.100000 0.000000", scale) {
        return Err("reference changed more than the timestep scale".into());
    }
    Ok(())
}
fn validate(c: &Case, g: &Golden, engine_sha: &str) -> Result<(), String> {
    let original = engine_sha == c.engine_sha;
    if g.schema != "opencourant-golden-v1"
        || g.case != c.name
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != c.starter_sha
        || g.meta.deck_sha256.engine.as_deref() != Some(engine_sha)
        || g.channels.len() != 74
        || g.time.len() < if original { 48 } else { 400 }
        || g.time.first() != Some(&0.0)
        || g.time
            .last()
            .is_none_or(|t| *t < if original { 3.94 } else { 3.99 })
        || !g
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !g.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("invalid reference identity or full trajectory".into());
    }
    for (name, v) in &g.channels {
        if v.values.len() != g.time.len() || !v.values.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid reference history {name}"));
        }
    }
    for (name, value) in [("MASS", 23400.0), ("ADDED MASS", 0.0)] {
        if g.channels
            .get(name)
            .ok_or("missing mass history")?
            .values
            .iter()
            .any(|v| (v - value).abs() > 1e-12)
        {
            return Err("reference mass changed".into());
        }
    }
    Ok(())
}
fn run(c: &Case, original: bool) -> Result<QaResult, String> {
    validate_refinement(c, c.refined_engine, "0.010000 0.000000")?;
    validate_refinement(c, c.half_engine, "0.005000 0.000000")?;
    let a: Golden = serde_json::from_str(if original { c.original } else { c.reference })
        .map_err(|e| e.to_string())?;
    let b: Golden = serde_json::from_str(c.half).map_err(|e| e.to_string())?;
    compare(c, &a, &b, original)
}
fn compare(c: &Case, a: &Golden, b: &Golden, original: bool) -> Result<QaResult, String> {
    let refined_sha = sha(c.refined_engine);
    validate(c, a, if original { c.engine_sha } else { &refined_sha })?;
    validate(c, b, &sha(c.half_engine))?;
    if a.channels.keys().ne(b.channels.keys()) {
        return Err("refinement changed channel coverage".into());
    }
    let solve_start = std::time::Instant::now();
    let (coarse, fine) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| native::solve(DT));
        let fine = native::solve(DT / 2.0);
        let coarse = h_coarse
            .join()
            .map_err(|_| "coarse orthotropic thread panicked".to_string())?;
        Ok::<_, String>((coarse?, fine?))
    })?;
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let mut result=QaResult::passed(c.id).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference(format!("Original {} physical cards, timestep-only refinements 0.01 and 0.005",c.name))
        .reference_checksum(format!("reference:{};half:{}",sha(if original {c.original}else{c.reference}),sha(c.half)))
        .input_checksum(format!("starter:{};engine:{};refined:{};half:{}",c.starter_sha,c.engine_sha,sha(c.refined_engine),sha(c.half_engine)))
        .dimension("three original orthotropic bricks; 24 prescribed axial and 48 free lateral DOFs; full 4 time units")
        .formulation("native orthotropic tensor rotations, full nodal dynamics, original default artificial bulk viscosity; physical work includes viscous dissipation, constitutive observations exclude it")
        .tolerance("all 73 physical histories at both reference steps <=1%; native half-step <=0.1%; absolute RMS floor 1e-8; physical work balance <=1e-4; reference identity <=2e-6")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END);
    let scale: f64 = fine.last().unwrap().bodies.iter().map(|b| b.work).sum();
    let balance = fine
        .iter()
        .flat_map(|s| s.bodies.iter())
        .map(|b| b.balance().abs() / scale)
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_physical_work_balance", balance)
        .maximum("native_physical_work_balance", 1e-4);
    let mut temporal = 0.0_f64;
    for (label, g) in [("reference", a), ("half", b)] {
        let mut identity = 0.0_f64;
        for i in 0..g.time.len() {
            let value = |name: &str| {
                g.channels
                    .get(name)
                    .map(|v| v.values[i])
                    .ok_or("missing energy history")
            };
            identity = identity.max(
                (value("NO NAME")? - value("INTERNAL ENERGY")? - value("KINETIC ENERGY")?
                    + value("EXTERNAL WORK")?)
                .abs()
                    / scale,
            );
        }
        let key = format!("reference_energy_identity:{label}");
        result = result.metric(&key, identity).maximum(key, 2e-6);
        for (name, v) in &g.channels {
            if name == "TIME STEP" {
                continue;
            }
            let mut error = 0.0;
            let mut norm = 0.0;
            let mut change = 0.0;
            for (i, &t) in g.time.iter().enumerate() {
                let h = g
                    .channels
                    .get("TIME STEP")
                    .ok_or("missing observation step")?
                    .values[i];
                let f = native::at(&fine, t, name, h)?;
                let n = native::at(&coarse, t, name, h)?;
                if !f.is_finite() || !n.is_finite() {
                    return Err("nonfinite native observation".into());
                }
                let weight = 0.5
                    * (g.time.get(i + 1).copied().unwrap_or(t)
                        - if i > 0 { g.time[i - 1] } else { t });
                error += weight * (f - v.values[i]).powi(2);
                norm += weight * v.values[i].powi(2);
                change += weight * (f - n).powi(2);
            }
            let floor = 1e-8 * g.time.last().unwrap().sqrt();
            let key = format!("history_budget:{label}:{name}");
            result = result
                .metric(&key, error.sqrt() / (floor + 0.01 * norm.sqrt()))
                .maximum(key, 1.0);
            temporal = temporal.max(change.sqrt() / (floor + 0.001 * norm.sqrt()));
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
pub fn main(law: u8) -> ExitCode {
    let c = match config(law) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let original = std::env::args().any(|s| s == "--original-reference");
    let result = run(&c, original).unwrap_or_else(|e| QaResult::failed(c.id, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(line) => println!("QA_RESULT: {line}"),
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
    fn both_laws_pass_both_refinements_and_coarse_original_stays_failed() {
        for law in [12, 14] {
            let c = config(law).unwrap();
            let r = run(&c, false).unwrap();
            assert_eq!(r.status, QaStatus::Passed, "{:?}", r.message);
            r.release_eligible().unwrap();
            assert_eq!(run(&c, true).unwrap().status, QaStatus::Failed);
        }
    }
    #[test]
    fn altered_lateral_stress_fails_even_with_unchanged_global_energy() {
        let c = config(12).unwrap();
        let mut a: Golden = serde_json::from_str(c.reference).unwrap();
        let b = serde_json::from_str(c.half).unwrap();
        for value in &mut a.channels.get_mut("th_3Dsolid 2 b2 ~2").unwrap().values {
            *value += 1e-5;
        }
        assert_eq!(compare(&c, &a, &b, false).unwrap().status, QaStatus::Failed);
    }
    #[test]
    fn changed_physics_and_incomplete_observations_are_rejected() {
        let c = config(14).unwrap();
        assert!(validate_refinement(&c, c.engine, "0.010000 0.000000").is_err());
        let mut g: Golden = serde_json::from_str(c.reference).unwrap();
        g.time.pop();
        assert!(validate(&c, &g, &sha(c.refined_engine)).is_err());
        let r = native::solve(DT).unwrap();
        assert!(native::at(&r, 2.0, "unknown", 0.01).is_err());
        assert!(native::at(&r, 5.0, "MASS", 0.01).is_err());
    }
}
