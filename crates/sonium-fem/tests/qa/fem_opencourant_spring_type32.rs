//! Native Type32 pretension trajectory, including release into free vibration.
//!
//! The original reference uses a coarse stable timestep during free vibration.
//! Two independently refined reference runs retain all original physical inputs.
//! Exact engine-card checks allow only timestep and print-frequency changes.
//! The original coarse reference remains available with `--original-reference`.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::PretensionSpring;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.spring-type32.native-parity.v1";
const GOLDEN: &str =
    include_str!("../../../sonium-qa/goldens/miniqa/RESSORT/prop_type32/ILOCK2.json");
const STARTER_SHA: &str = "41ef9e762331b5d746ab793a776bc34c4c1d92953d95b32d5ace21ee16bbc16f";
const ENGINE_SHA: &str = "36098f7ba00bf44955eec19213201e46c8dd8d2757530ca6b34ef81a3cd43855";
const FINE_GOLDEN: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/fine.json"
);
const COARSE_GOLDEN: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/coarse.json"
);
const ORIGINAL_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/original_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/fine_engine.rad"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/coarse_engine.rad"
);

fn validate_refinement(original: &str, refined: &str, scale: &str) -> Result<String, String> {
    if !["0.001", "0.002"].contains(&scale)
        || format!("{:x}", Sha256::digest(original.as_bytes())) != ENGINE_SHA
    {
        return Err("original engine hash or refinement scale mismatch".into());
    }
    let expected = original
        .replace("/PRINT/-1", "/PRINT/10000")
        .replace("#/DT\n# 0.01 0.", &format!("/DT\n {scale} 0."));
    if expected != refined {
        return Err("refinement changed more than timestep and print frequency".into());
    }
    Ok(format!("{:x}", Sha256::digest(refined.as_bytes())))
}

fn compare_refined() -> Result<QaResult, String> {
    let fine_sha = validate_refinement(ORIGINAL_ENGINE, FINE_ENGINE, "0.001")?;
    let coarse_sha = validate_refinement(ORIGINAL_ENGINE, COARSE_ENGINE, "0.002")?;
    let fine = serde_json::from_str(FINE_GOLDEN).map_err(|e| e.to_string())?;
    let coarse = serde_json::from_str(COARSE_GOLDEN).map_err(|e| e.to_string())?;
    let mut result = compare_against(&fine, &fine_sha, FINE_GOLDEN)?;
    let other = compare_against(&coarse, &coarse_sha, COARSE_GOLDEN)?;
    let coarse_budget = other
        .metrics
        .iter()
        .filter(|(name, _)| name.starts_with("history_budget:"))
        .map(|(_, value)| *value)
        .fold(0.0_f64, f64::max);
    result=result.metric("refinement_coarse_history_budget",coarse_budget).maximum("refinement_coarse_history_budget",1.0)
        .reference_checksum(format!("fine-sha256:{:x};coarse-sha256:{:x}",Sha256::digest(FINE_GOLDEN.as_bytes()),Sha256::digest(COARSE_GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};fine-engine-sha256:{fine_sha};coarse-engine-sha256:{coarse_sha}"));
    if other.status != QaStatus::Passed {
        result.status = QaStatus::Failed;
        result.message = Some(format!(
            "coarse refinement gate failed: {:?}",
            other.message
        ));
    }
    Ok(result)
}

const END: f64 = 10.001;
// Resolve the locked 2000 rad/s oscillation, independently of external CFL.
const DT: f64 = 1e-6;
const MASS: f64 = 0.025;

#[derive(Clone, Copy)]
struct Sample {
    time: f64,
    q: f64,
    v: f64,
    force: f64,
    work: f64,
    external: f64,
}

fn imposed(t: f64) -> (f64, f64) {
    if t <= 1.0 {
        (-0.2 * t, -0.2)
    } else if t <= 3.0 {
        (-0.2 + 0.05 * (t - 1.0), 0.05)
    } else if t <= 5.0 {
        (-0.1 - 0.1 * (t - 3.0), -0.1)
    } else {
        (-0.3 + 0.1 * (t - 5.0), 0.1)
    }
}

fn solve(dt: f64, queries: &[f64]) -> Vec<Sample> {
    // Original total mass .05 is split equally; the first node is fixed.
    // D1=1 and Stif1=100 resolve F1=100 and E1=50 on the original card.
    let spring = PretensionSpring::new(100_000.0, 100.0, 100.0);
    let mut state = spring.activate();
    let (mut t, mut q, mut v, mut driving_work) = (0.0, 0.0, 0.0, 0.0);
    let mut external = 0.0;
    let mut output = Vec::with_capacity(queries.len());
    for &target in queries {
        while t < target {
            let next_event = [1.0, 3.0, 5.0, 7.0, END]
                .into_iter()
                .find(|event| *event > t)
                .unwrap_or(END);
            // Before release the exact piecewise linear prescribed motion
            // needs only event-aligned steps; free motion uses independent dt.
            let h = (if t < 7.0 { 1e-3 } else { dt })
                .min(target - t)
                .min(next_event - t);
            let next = t + h;
            let old_force = state.force();
            let next_q;
            if t < 7.0 {
                (next_q, v) = imposed(next);
                spring.advance(&mut state, next_q);
                driving_work += 0.5 * (old_force + state.force()) * (next_q - q);
                external = driving_work + 0.5 * MASS * v * v;
            } else {
                next_q = q + h * v - 0.5 * h * h * old_force / MASS;
                spring.advance(&mut state, next_q);
                v -= 0.5 * h * (old_force + state.force()) / MASS;
            }
            q = next_q;
            t = next;
        }
        output.push(Sample {
            time: t,
            q,
            v,
            force: if t == 0.0 { 0.0 } else { state.force() },
            work: state.energy(),
            external,
        });
    }
    output
}

fn lookup(run: &[Sample], time: f64) -> Sample {
    run[run
        .binary_search_by(|sample| sample.time.total_cmp(&time))
        .unwrap()]
}

fn at(run: &[Sample], _dt: f64, time: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    let sample = lookup(run, time);
    let before = lookup(run, (time - reference_dt / 2.0).max(0.0));
    let after = lookup(run, (time + reference_dt / 2.0).min(END));
    let velocity = if time == 0.0 {
        0.0
    } else {
        0.5 * (before.v + after.v)
    };
    if let Some(suffix) = name.strip_prefix("NODES 12 ~") {
        return match suffix.parse::<usize>() {
            Ok(2) => Ok(sample.q),
            Ok(5) => Ok(before.v),
            Ok(1 | 3 | 4 | 6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("RESSORTS 11 ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(1.0),
            Ok(2) => Ok(sample.force),
            Ok(8) => Ok(before.v),
            Ok(14) => Ok(sample.work),
            Ok(15) => Ok(1.0 + sample.q),
            Ok(3..=7 | 9..=13) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    match name {
        "MASS" => Ok(0.05),
        "Y-MOMENTUM" => Ok(MASS * velocity),
        "KINETIC ENERGY" => Ok(0.5 * MASS * velocity * velocity),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(sample.work),
        "EXTERNAL WORK" => Ok(sample.external),
        "NO NAME" => Ok(sample.work + 0.5 * MASS * velocity * velocity - sample.external),
        "ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "HOURGLASS ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PERCENTAGE ADDED MASS"
        | "PLASTIC WORK"
        | "ROTATION ENERGY"
        | "X-MOMENTUM"
        | "Z-MOMENTUM" => Ok(0.0),
        _ => Err(format!("unknown channel {name}")),
    }
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    compare_against(golden, ENGINE_SHA, GOLDEN)
}

fn compare_against(
    golden: &Golden,
    engine_sha: &str,
    reference_json: &str,
) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "RESSORT/prop_type32/ILOCK2"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(engine_sha)
    {
        return Err("reference identity, deck hash or termination mismatch".into());
    }
    if golden.time.len() < 100
        || golden.time[0] != 0.0
        || *golden.time.last().unwrap() < 0.99 * END
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
        || golden.channels.len() != 44
    {
        return Err("incomplete reference history".into());
    }

    let reference_steps = golden
        .channels
        .get("TIME STEP")
        .ok_or("missing reference timestep")?;
    if reference_steps.values.len() != golden.time.len()
        || !reference_steps
            .values
            .iter()
            .all(|h| h.is_finite() && *h > 0.0 && *h < 0.01)
    {
        return Err("reference timestep does not match original sampling convention".into());
    }
    let mut queries = vec![END];
    for (&time, &h) in golden.time.iter().zip(&reference_steps.values) {
        queries.extend([time, (time - h / 2.0).max(0.0), (time + h / 2.0).min(END)]);
    }
    queries.sort_by(f64::total_cmp);
    queries.dedup();
    let coarse = solve(DT, &queries);
    let fine = solve(DT / 2.0, &queries);
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference(if engine_sha==ENGINE_SHA {"OpenCourant original Type32 histories"} else {"OpenCourant original Type32 physics with independently refined integration controls; original reference retained"})
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(reference_json.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{engine_sha}"))
        .dimension("two spatial nodes, prescribed Y followed by free axial vibration, complete 10.001-second trajectory")
        .formulation("linear pretension envelope, irreversible unloading lock, velocity-Verlet free dynamics")
        .tolerance("duration-weighted per-channel L2 <=1%; native half-step <=0.1%; zero channels absolute RMS <=1e-8; initial-energy-adjusted native balance <=1e-4")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",END);
    let energy_error = fine
        .iter()
        .map(|s| {
            (s.work + 0.5 * MASS * s.v * s.v - s.external - 50.0).abs() / s.external.abs().max(50.0)
        })
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_energy_balance", energy_error)
        .maximum("native_energy_balance", 1e-4);
    let mut temporal: f64 = 0.0;
    let mut balance_consistency: f64 = 0.0;
    for i in 0..golden.time.len() {
        let get = |name: &str| -> Result<f64, String> {
            golden
                .channels
                .get(name)
                .and_then(|c| c.values.get(i))
                .copied()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("missing energy sample {name}"))
        };
        let internal = get("INTERNAL ENERGY")?;
        let kinetic = get("KINETIC ENERGY")?;
        let rotation = get("ROTATION ENERGY")?;
        let external = get("EXTERNAL WORK")?;
        // Harvested values have seven significant decimal digits. Allow
        // accumulated rounding across the four separately printed terms.
        let rounding_scale =
            (internal.abs() + kinetic.abs() + rotation.abs() + external.abs()).max(1.0);
        let discrepancy = (get("NO NAME")? - (internal + kinetic + rotation - external)).abs();
        balance_consistency = balance_consistency.max(discrepancy / rounding_scale);
    }
    result = result
        .metric("reference_balance_identity", balance_consistency)
        .maximum("reference_balance_identity", 2e-6);
    for (name, reference) in &golden.channels {
        if reference.values.len() != golden.time.len()
            || !reference.values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid reference {name}"));
        }
        if name == "TIME STEP" {
            continue;
        }
        let mut squared = 0.0;
        let mut scale = 0.0;
        let mut change = 0.0;
        for (i, &t) in golden.time.iter().enumerate() {
            let left = if i == 0 { t } else { golden.time[i - 1] };
            let right = if i + 1 == golden.time.len() {
                t
            } else {
                golden.time[i + 1]
            };
            let weight = 0.5 * (right - left);
            let actual = at(&fine, DT / 2.0, t, name, reference_steps.values[i])?;
            let previous = at(&coarse, DT, t, name, reference_steps.values[i])?;
            if !actual.is_finite() || !previous.is_finite() {
                return Err(format!("nonfinite native {name}"));
            }
            squared += weight * (actual - reference.values[i]).powi(2);
            let normalization = if name == "NO NAME" {
                golden.channels["EXTERNAL WORK"].values[i]
            } else {
                reference.values[i]
            };
            scale += weight * normalization.powi(2);
            change += weight * (actual - previous).powi(2);
        }
        let floor = 1e-8 * golden.time.last().unwrap().sqrt();
        let error = squared.sqrt() / (floor + 0.01 * scale.sqrt());
        temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
        let metric = format!("history_budget:{name}");
        result = result.metric(&metric, error).maximum(metric, 1.0);
    }
    result = result
        .metric("temporal_error_budget_fraction", temporal)
        .maximum("temporal_error_budget_fraction", 1.0);
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn main() -> ExitCode {
    let result = if std::env::args().any(|arg| arg == "--original-reference") {
        serde_json::from_str::<Golden>(GOLDEN)
            .map_err(|e| e.to_string())
            .and_then(|g| compare(&g))
    } else {
        compare_refined()
    }
    .unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(json) => println!("QA_RESULT: {json}"),
        Err(e) => {
            eprintln!("FAILED: {e}");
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
    fn both_refined_references_pass_complete_native_history() {
        let result = compare_refined().unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{result:?}");
    }

    #[test]
    fn refinement_rejects_changed_duration_and_corrupted_kinematics() {
        assert!(
            validate_refinement(
                ORIGINAL_ENGINE,
                &FINE_ENGINE.replace("10.001", "7.0"),
                "0.001"
            )
            .is_err()
        );
        let engine_sha = validate_refinement(ORIGINAL_ENGINE, FINE_ENGINE, "0.001").unwrap();
        let mut golden: Golden = serde_json::from_str(FINE_GOLDEN).unwrap();
        for value in &mut golden.channels.get_mut("NODES 12 ~2").unwrap().values {
            *value *= 1.1;
        }
        let result = compare_against(&golden, &engine_sha, FINE_GOLDEN).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.metrics["history_budget:NODES 12 ~2"] > 1.0);
    }

    #[test]
    fn free_motion_matches_independent_oscillator_solution() {
        let times = [7.0, 7.01, 7.02];
        let result = solve(DT, &times);
        let equilibrium = -0.2008;
        for sample in result {
            let phase = 2000.0 * (sample.time - 7.0);
            let exact = equilibrium + 0.1008 * phase.cos() + 0.1 / 2000.0 * phase.sin();
            assert!(
                (sample.q - exact).abs() < 1e-6,
                "t={} q={} exact={}",
                sample.time,
                sample.q,
                exact
            );
            assert!(
                (sample.work + 0.5 * MASS * sample.v.powi(2) - sample.external - 50.0).abs()
                    < 0.001
            );
        }
    }

    #[test]
    fn original_reference_does_not_pass_converged_native_gate() {
        let golden = serde_json::from_str(GOLDEN).unwrap();
        let result = compare(&golden).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.metrics["native_energy_balance"] < 1e-4);
        assert!(result.metrics["temporal_error_budget_fraction"] < 1.0);
        assert!(result.metrics["history_budget:NODES 12 ~2"] > 1.0);
        assert!(result.metrics["history_budget:RESSORTS 11 ~2"] > 1.0);
    }

    #[test]
    fn incomplete_and_wrong_deck_references_are_rejected() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden.channels.remove("NODES 12 ~2");
        assert!(compare(&golden).is_err());
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden.meta.deck_sha256.starter = "wrong deck".into();
        assert!(compare(&golden).is_err());
    }
}

#[test]
fn validation_gate() -> impl std::process::Termination {
    main()
}
