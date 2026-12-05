//! Original LAW21 soil brick with sixteen free lateral degrees of freedom.
//!
//! Both original and independently halved external timesteps must pass. The
//! leading deviatoric diagnostic-work correction affects observations only; native
//! physical energy and displacement integration use independent timesteps.

// Rust guideline compliant 2026-02-21

#[path = "support/soil_brick.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;
const ID: &str = "fem.opencourant.soil-brick.native-parity.v1";
const ORIGINAL: &str = include_str!("../goldens/miniqa/LOIS/LOI21.json");
const HALF: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI21/reference.json"
);
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI21/original_engine.rad"
);
const HALF_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI21/refined_engine.rad"
);
const STARTER_SHA: &str = "0939a83c239ea0cf1831cfcaff2527f40dce90d12002ee1f3ba29bb21cd44381";
const ENGINE_SHA: &str = "93c4beb87232d54c6ce840e05acba0ee46ac9cc33919e26ade01ff159e7e9d76";
const DT: f64 = 1e-5;
fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn validate_refinement(engine: &str) -> Result<(), String> {
    if sha(ENGINE) != ENGINE_SHA
        || engine != ENGINE.replace("0.500000 0.000000", "0.250000 0.000000")
    {
        return Err("changed more than the reference timestep scale".into());
    }
    Ok(())
}
fn validate(g: &Golden, engine: &str) -> Result<(), String> {
    if g.schema != "opencourant-golden-v1"
        || g.case != "LOIS/LOI21"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(engine)
        || g.channels.len() != 67
    {
        return Err("reference identity, deck hashes, termination or coverage mismatch".into());
    }
    if g.time.len() < 500
        || g.time[0] != 0.0
        || *g.time.last().unwrap() < 0.499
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
    for (name, target, tolerance) in [("MASS", native::MASS, 1e-12), ("ADDED MASS", 0.0, 1e-12)] {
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
fn is_stress(name: &str) -> bool {
    name.strip_prefix("TIME HISTORY OF SOLIDS ELEMENTS 1 TH-BRICK: 1 ~")
        .and_then(|s| s.parse::<usize>().ok())
        .is_some_and(|i| (2..=7).contains(&i))
}
fn analytical_energy(time: f64) -> f64 {
    // Independent exact integration of 3*p(t/(1-t)) over imposed travel.
    let points = [(0.0, 0.0), (0.0099999998, 1e8), (0.1, 2e8), (2.0, 1e10)];
    let mut energy = 0.0;
    for pair in points.windows(2) {
        let [(mu0, p0), (mu1, p1)] = [pair[0], pair[1]];
        let start = mu0 / (1.0 + mu0);
        let end = time.min(mu1 / (1.0 + mu1));
        if end <= start {
            continue;
        }
        let slope = (p1 - p0) / (mu1 - mu0);
        let intercept = p0 - slope * mu0;
        energy += 3.0
            * (slope * ((1.0 - start) / (1.0 - end)).ln() + (intercept - slope) * (end - start));
    }
    energy
}
fn run() -> Result<QaResult, String> {
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    let half: Golden = serde_json::from_str(HALF).map_err(|e| e.to_string())?;
    compare(&original, &half)
}
fn compare(original: &Golden, half: &Golden) -> Result<QaResult, String> {
    validate_refinement(HALF_ENGINE)?;
    validate(original, ENGINE_SHA)?;
    validate(half, &sha(HALF_ENGINE))?;
    if original.channels.keys().ne(half.channels.keys()) {
        return Err("refinement changed physical coverage".into());
    }
    let coarse = native::solve(DT)?;
    let fine = native::solve(DT / 2.0)?;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("Original OpenCourant LOIS/LOI21 plus unchanged-starter half-step verification")
        .reference_checksum(format!("original-sha256:{};half-sha256:{}",sha(ORIGINAL),sha(HALF)))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA};half-engine-sha256:{}",sha(HALF_ENGINE)))
        .dimension("original eight-node soil brick, 8 prescribed axial and 16 free lateral DOFs, full 0.5-time trajectory")
        .formulation("native tabulated compaction and Drucker-Prager return, HEX8 force assembly and nodal dynamics; observation-only plastic normalization and leading deviatoric work-staggering correction")
        .tolerance("all 66 physical histories at both external timesteps <=1%; native half-step <=0.1%; absolute RMS floor 1e-8 plus 16 machine epsilons of stress tensor RMS for stress cancellation; physical work balance <=1e-4; analytical energy <=1e-6; reference identity <=2e-6")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END);
    let work_scale = fine.last().unwrap().work;
    let balance = fine
        .iter()
        .map(|s| s.balance().abs() / work_scale)
        .fold(0.0_f64, f64::max);
    let analytic = fine
        .iter()
        .map(|s| {
            let expected = analytical_energy(s.time);
            (s.internal - expected).abs() / work_scale
        })
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_physical_work_balance", balance)
        .maximum("native_physical_work_balance", 1e-4)
        .metric("native_analytical_energy_error", analytic)
        .maximum("native_analytical_energy_error", 1e-6);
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
            let mut stress_norm_squared = 0.0;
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
                for component in 2..=7 {
                    let key = format!("TIME HISTORY OF SOLIDS ELEMENTS 1 TH-BRICK: 1 ~{component}");
                    stress_norm_squared += weight
                        * g.channels.get(&key).ok_or("missing stress tensor")?.values[i].powi(2);
                }
                error += weight * (f - reference.values[i]).powi(2);
                scale += weight * reference.values[i].powi(2);
                change += weight * (f - c).powi(2);
            }
            // Tensor subtraction and radial return can leave O(eps*|sigma|)
            // residuals in exact-zero components. This dimensional roundoff
            // allowance is independent of the percent comparison budget.
            let cancellation = if is_stress(name) {
                16.0 * f64::EPSILON * stress_norm_squared.sqrt()
            } else {
                0.0
            };
            let floor = 1e-8 * g.time.last().unwrap().sqrt() + cancellation;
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
    fn both_reference_timesteps_pass_every_history() {
        let result = run().unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{:?}", result.message);
        result.release_eligible().unwrap();
    }
    #[test]
    fn cancellation_allowance_rejects_real_transverse_stress() {
        let mut original: Golden = serde_json::from_str(ORIGINAL).unwrap();
        let half: Golden = serde_json::from_str(HALF).unwrap();
        let name = "TIME HISTORY OF SOLIDS ELEMENTS 1 TH-BRICK: 1 ~3";
        for value in &mut original.channels.get_mut(name).unwrap().values {
            *value += 0.001;
        }
        let result = compare(&original, &half).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
    }
    #[test]
    fn original_free_lateral_dofs_and_plastic_decomposition_are_resolved() {
        let samples = native::solve(DT).unwrap();
        let last = samples.last().unwrap();
        let pressure = -last.stress[0] / 3.0;
        let exact = 2.0 / 3.0 * 2.0_f64.ln() - pressure / 15.5e9;
        assert!((last.equivalent_plastic_strain - exact).abs() < 1e-9);
        assert!((last.internal / analytical_energy(native::END) - 1.0).abs() < 1e-7);
        for v in last.velocity {
            assert!(v[1].abs() < 1e-8 && v[2].abs() < 1e-8);
        }
        assert!(last.hourglass_mode < 1e-10);
        assert!(last.balance().abs() / last.work < 1e-10);
    }
    #[test]
    fn unknown_or_incomplete_observations_and_changed_physics_fail() {
        let samples = native::solve(DT).unwrap();
        assert!(native::at(&samples, 0.2, "unknown", 0.001).is_err());
        assert!(native::at(&samples, 0.6, "MASS", 0.001).is_err());
        let mut g: Golden = serde_json::from_str(ORIGINAL).unwrap();
        g.time.pop();
        assert!(validate(&g, ENGINE_SHA).is_err());
        let mut g: Golden = serde_json::from_str(ORIGINAL).unwrap();
        g.channels.get_mut("ADDED MASS").unwrap().values[1] = 1.0;
        assert!(validate(&g, ENGINE_SHA).is_err());
        assert!(validate_refinement(ENGINE).is_err());
        assert!(
            validate_refinement(&HALF_ENGINE.replace("0.250000 0.000000", "0.250000 0.001000"))
                .is_err()
        );
    }
}
