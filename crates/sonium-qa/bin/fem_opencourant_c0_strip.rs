//! Full-duration CT3A parity with independently refined native and external timesteps.

// Rust guideline compliant 2026-02-21
#[path = "support/c0_strip.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;
const ID: &str = "fem.opencourant.c0-strip.native-parity.v1";
const STARTER_SHA: &str = "d7e32a8072cd312040e8cb4d0023020b11a9a52db1c8accd7203bb2942fae749";
const ENGINE_SHA: &str = "c7bcebd3962bf875c8023cc7daa9ea192a86591706bd05b03c7b77ab4bd06a80";
const DT: f64 = 0.003125;
const REFERENCE_SHA: &str = "23101ca4d99d58c3923ab82039d22bce8397398e960a748846a689ba47ad275c";
const HALF_SHA: &str = "c52d062ffb8ca320e1a7c4297f6ef2aa6cda945782c8e809618c7e3183e2c022";
fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn at(run: &[native::Sample], time: f64, name: &str) -> Result<f64, String> {
    if !time.is_finite() || time < 0.0 || time > native::END {
        return Err("observation outside native trajectory".into());
    }
    let j = run.partition_point(|s| s.time < time).min(run.len() - 1);
    let k = j.saturating_sub(1);
    let w = if j == k {
        0.0
    } else {
        (time - run[k].time) / (run[j].time - run[k].time)
    };
    Ok((1.0 - w) * native::value(&run[k], name)? + w * native::value(&run[j], name)?)
}
fn validate(g: &Golden, engine_sha: &str) -> Result<(), String> {
    if g.schema != "opencourant-golden-v1"
        || g.case != "COQUES3N/ct3a"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(engine_sha)
        || g.channels.len() != 664
        || g.time.len() != 100
    {
        return Err("reference identity, termination or coverage mismatch".into());
    }
    if g.time[0] != 0.0
        || *g.time.last().unwrap() < 1980.0
        || !g
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !g.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("invalid reference time coverage".into());
    }
    for (name, c) in &g.channels {
        if c.values.len() != g.time.len() || !c.values.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid reference history {name}"));
        }
    }
    for (name, expected, tolerance) in [("MASS", 16.0145015625, 1e-5), ("ADDED MASS", 0.0, 1e-12)] {
        if g.channels
            .get(name)
            .ok_or("missing mass history")?
            .values
            .iter()
            .any(|v| (v - expected).abs() > tolerance)
        {
            return Err("reference mass changed".into());
        }
    }
    Ok(())
}
fn run() -> Result<QaResult, String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/COQUES3N/ct3a/converged");
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("provenance.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let original =
        std::fs::read_to_string(root.join("original_engine.rad")).map_err(|e| e.to_string())?;
    if sha(original.as_bytes()) != ENGINE_SHA {
        return Err("original engine changed".into());
    }
    let mut references = Vec::new();
    for (label, factor) in [("reference", "0.005000"), ("half_reference", "0.002500")] {
        let engine = std::fs::read_to_string(root.join(format!("{label}_engine.rad")))
            .map_err(|e| e.to_string())?;
        if engine != original.replace("0.500000 0.000000", &format!("{factor} 0.000000")) {
            return Err("reference changes more than timestep".into());
        }
        let file = format!("{label}.json");
        let bytes = std::fs::read(root.join(&file)).map_err(|e| e.to_string())?;
        if sha(&bytes)
            != if label == "reference" {
                REFERENCE_SHA
            } else {
                HALF_SHA
            }
            || provenance["sha256"][&file].as_str() != Some(sha(&bytes).as_str())
        {
            return Err("reference checksum mismatch".into());
        }
        let g: Golden = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        validate(&g, &sha(engine.as_bytes()))?;
        references.push((label, g, sha(&bytes)));
    }
    if references[0]
        .1
        .channels
        .keys()
        .ne(references[1].1.channels.keys())
    {
        return Err("reference channel coverage changed".into());
    }
    let solve_start = std::time::Instant::now();
    let (coarse, fine) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| native::solve(DT));
        let fine = native::solve(DT / 2.0);
        let coarse = h_coarse
            .join()
            .map_err(|_| "coarse CT3A thread panicked".to_string())?;
        Ok::<_, String>((coarse?, fine?))
    })?;
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let initial = fine[0].kinetic + fine[0].rotation;
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference("Original CT3A physics at two timestep-only external refinements, all physical histories")
        .reference_checksum(format!("refined:{};half:{}",references[0].2,references[1].2))
        .input_checksum(format!("starter:{STARTER_SHA};original-engine:{ENGINE_SHA}"))
        .dimension("32 nodes, 40 C0 triangles, 192 constrained/free coordinates, full duration 2000")
        .formulation("C0 assumed shear, five surface-inclusive layers, capped plane-stress radial projection, angle-weighted mass and rotary inertia")
        .tolerance("all histories <=1%; native half-step <=0.1%; RMS floor 1e-8; work balance <=1e-4; reference identity <=2e-6")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END);
    let balance = fine
        .iter()
        .map(|s| (s.internal + s.kinetic + s.rotation - initial).abs() / initial)
        .fold(0.0, f64::max);
    result = result
        .metric("native_work_balance", balance)
        .maximum("native_work_balance", 1e-4);
    let mut temporal = 0.0_f64;
    for (label, g, _) in &references {
        let get = |name: &str, i: usize| -> Result<f64, String> {
            Ok(g.channels
                .get(name)
                .ok_or_else(|| format!("missing {name}"))?
                .values[i])
        };
        let mut identity = 0.0_f64;
        for i in 0..g.time.len() {
            let residual = get("NO NAME", i)?
                - get("INTERNAL ENERGY", i)?
                - get("KINETIC ENERGY", i)?
                - get("ROTATION ENERGY", i)?;
            identity = identity.max(residual.abs() / initial);
        }
        let key = format!("reference_identity:{label}");
        result = result.metric(&key, identity).maximum(key, 2e-6);
        for (name, channel) in &g.channels {
            if name == "TIME STEP" {
                continue;
            }
            let (mut error, mut norm, mut change) = (0.0, 0.0, 0.0);
            for (i, &time) in g.time.iter().enumerate() {
                let weight = 0.5
                    * (g.time.get(i + 1).copied().unwrap_or(time)
                        - if i > 0 { g.time[i - 1] } else { time });
                let f = at(&fine, time, name)?;
                let c = at(&coarse, time, name)?;
                error += weight * (f - channel.values[i]).powi(2);
                norm += weight * channel.values[i].powi(2);
                change += weight * (f - c).powi(2);
            }
            let floor = 1e-8 * (g.time.last().unwrap() - g.time[0]).sqrt();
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
    fn reference() -> Golden {
        serde_json::from_str(include_str!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/COQUES3N/ct3a/converged/reference.json"
        ))
        .unwrap()
    }
    #[test]
    fn reference_validation_rejects_incomplete_or_changed_fixtures() {
        let engine = sha(include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/COQUES3N/ct3a/converged/reference_engine.rad"
        ));
        validate(&reference(), &engine).unwrap();
        let mut g = reference();
        g.channels.remove("ROTATION ENERGY");
        assert!(validate(&g, &engine).is_err());
        let mut g = reference();
        g.time[1] = g.time[0];
        assert!(validate(&g, &engine).is_err());
        let mut g = reference();
        g.channels.get_mut("MASS").unwrap().values[1] += 0.1;
        assert!(validate(&g, &engine).is_err());
        let mut g = reference();
        g.channels.get_mut("PLASTIC WORK").unwrap().values[1] = f64::NAN;
        assert!(validate(&g, &engine).is_err());
        let mut g = reference();
        g.meta.normal_termination = false;
        assert!(validate(&g, &engine).is_err());
        assert!(validate(&reference(), "changed-engine").is_err());
    }
}
