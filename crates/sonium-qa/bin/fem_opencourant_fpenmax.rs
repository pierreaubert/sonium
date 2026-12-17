//! Full original FPENMAX geometry with exact constraint elimination and native contact initialization.

// Rust guideline compliant 2026-02-21
#[path = "support/fpenmax.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.fpenmax.native-parity.v1";
const CASE: &str = "INTERF/INT_7/fpenmax";
const STARTER_SHA: &str = "92126abd359bcd2ac507978e1009b1dbd375dd9a9e5c5f9f878726169134e93b";
const ORIGINAL: &str = include_str!("../goldens/miniqa/INTERF/INT_7/fpenmax.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/original_engine.rad"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/coarse_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/fine_engine.rad"
);

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(ENGINE.as_bytes())
        != "9b705d5eee732d846c0c49697b9fe35967c21793298ca609a879424d95db7d36"
    {
        return Err("original engine identity mismatch".into());
    }
    let expected = ENGINE.replace("0.10000", "0.00100") + "\n/DT\n" + scale + " 0.000000\n";
    if expected != engine {
        return Err("reference changes physical input cards".into());
    }
    let mut source = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    let golden: Golden = serde_json::from_str(&source).map_err(|e| e.to_string())?;
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    if golden.schema != "opencourant-golden-v1"
        || golden.case != CASE
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(checksum(engine.as_bytes()).as_str())
        || golden.channels.keys().ne(original.channels.keys())
        || golden.channels.len() != 53
    {
        return Err(
            "reference identity, termination, input hash or channel coverage mismatch".into(),
        );
    }
    if golden.time.len() < 100000
        || golden.time[0] != 0.
        || *golden.time.last().unwrap() < 0.9999 * native::END
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete external history grid".into());
    }
    for (name, channel) in &golden.channels {
        if channel.values.len() != golden.time.len()
            || !channel.values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    if golden.channels["ADDED MASS"]
        .values
        .iter()
        .any(|v| v.abs() > 1e-12)
    {
        return Err("external refinement activated mass scaling".into());
    }
    Ok(golden)
}

fn interpolate(g: &Golden, name: &str, t: f64) -> f64 {
    let j = g.time.partition_point(|&x| x < t).min(g.time.len() - 1);
    let k = j.saturating_sub(1);
    let w = if j == k {
        0.
    } else {
        (t - g.time[k]) / (g.time[j] - g.time[k])
    };
    let v = &g.channels[name].values;
    (1. - w) * v[k] + w * v[j]
}

fn compare(model: &native::Model, refs: &[Golden; 2]) -> Result<QaResult, String> {
    let end = model.sample(native::END)?;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original FPENMAX physical problem, two independent timestep refinements with dense history output")
        .reference_checksum(format!("coarse-sha256:{};fine-sha256:{}",checksum(include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/coarse_reference.json.gz")),checksum(include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/fine_reference.json.gz"))))
        .input_checksum(format!("starter-sha256:{STARTER_SHA}"))
        .dimension("40 nodes, 26 shells, 240 original constrained coordinates; full duration 100.1")
        .formulation("native initial-penetration exclusion and exact elimination of all prescribed shell DOFs, original assembled mass and inertial work")
        .tolerance("all histories <=1% weighted L2 plus 1e-8 RMS floor; external pair <=1%; exact native time solution; work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",end.time).minimum("native_end_time",native::END)
        .metric("native_node_count",end.coordinates.len() as f64).minimum("native_node_count",40.);
    let mut work_error: f64 = 0.;
    let mut ref_identity: f64 = 0.;
    for (r, g) in refs.iter().enumerate() {
        let samples: Vec<_> = g
            .time
            .iter()
            .map(|&t| model.sample(t))
            .collect::<Result<_, _>>()?;
        let energy_scale = g.channels["KINETIC ENERGY"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0., f64::max)
            .max(1e-12);
        for (i, s) in samples.iter().enumerate() {
            work_error = work_error.max(
                (s.channel("KINETIC ENERGY").unwrap() - s.channel("EXTERNAL WORK").unwrap()).abs()
                    / energy_scale,
            );
            let get = |name: &str| g.channels[name].values[i];
            let identity = get("INTERNAL ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("CONTACT ENERGY")
                + get("HOURGLASS ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            ref_identity = ref_identity.max(identity.abs() / energy_scale);
        }
        for (name, c) in &g.channels {
            if name == "TIME STEP" {
                continue;
            }
            let (mut error, mut norm) = (0., 0.);
            for (i, &t) in g.time.iter().enumerate() {
                let value = samples[i]
                    .channel(name)
                    .ok_or_else(|| format!("unmapped native history {name}"))?;
                if !value.is_finite() {
                    return Err("nonfinite native observation".into());
                }
                let weight = 0.5
                    * (g.time.get(i + 1).copied().unwrap_or(t)
                        - if i == 0 { t } else { g.time[i - 1] });
                error += weight * (value - c.values[i]).powi(2);
                norm += weight * c.values[i].powi(2);
            }
            let budget = error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt());
            let key = format!("history_budget:{r}:{name}");
            result = result.metric(&key, budget).maximum(key, 1.);
        }
    }
    let (a, b) = (&refs[0], &refs[1]);
    let mut convergence: f64 = 0.;
    for (name, c) in &b.channels {
        if name == "TIME STEP" {
            continue;
        }
        let (mut error, mut norm) = (0., 0.);
        for (i, &t) in b.time.iter().enumerate() {
            if t > *a.time.last().unwrap() {
                continue;
            }
            let weight = 0.5
                * (b.time.get(i + 1).copied().unwrap_or(t)
                    - if i == 0 { t } else { b.time[i - 1] });
            error += weight * (interpolate(a, name, t) - c.values[i]).powi(2);
            norm += weight * c.values[i].powi(2);
        }
        convergence = convergence
            .max(error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * b.time.last().unwrap().sqrt()));
    }
    result = result
        .metric("reference_convergence_budget", convergence)
        .maximum("reference_convergence_budget", 1.)
        .metric("native_work_error", work_error)
        .maximum("native_work_error", 1e-4)
        .metric("reference_energy_identity", ref_identity)
        .maximum("reference_energy_identity", 2e-6);
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}
fn run() -> Result<QaResult, String> {
    let solve_start = std::time::Instant::now();
    let model = native::Model::original()?;
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let load_start = std::time::Instant::now();
    let (coarse, fine) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| {
            read_reference(
                include_bytes!(
                    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/coarse_reference.json.gz"
                ),
                COARSE_ENGINE,
                "0.050000",
            )
        });
        let fine = read_reference(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/fine_reference.json.gz"
            ),
            FINE_ENGINE,
            "0.025000",
        );
        let coarse = h_coarse
            .join()
            .map_err(|_| "fpenmax coarse load thread panicked".to_string())?;
        Ok::<_, String>((coarse?, fine?))
    })?;
    let load_ms = load_start.elapsed().as_millis() as u64;
    Ok(compare(&model, &[coarse, fine])?
        .timing_ms("solve_ms", solve_ms)
        .timing_ms("load_ms", load_ms))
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
    fn reference_health_cannot_hide_wrong_kinematics() {
        let model = native::Model::original().unwrap();
        let mut refs = [
            read_reference(
                include_bytes!(
                    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/coarse_reference.json.gz"
                ),
                COARSE_ENGINE,
                "0.050000",
            )
            .unwrap(),
            read_reference(
                include_bytes!(
                    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/fine_reference.json.gz"
                ),
                FINE_ENGINE,
                "0.025000",
            )
            .unwrap(),
        ];
        assert_eq!(compare(&model, &refs).unwrap().status, QaStatus::Passed);
        for g in &mut refs {
            g.channels.get_mut("NULL.1 57 ~5").unwrap().values.fill(0.);
        }
        let failed = compare(&model, &refs).unwrap();
        assert_eq!(failed.status, QaStatus::Failed);
        assert!(failed.release_eligible().is_err());
    }
    #[test]
    fn physical_engine_changes_are_rejected() {
        assert!(read_reference(&[], &COARSE_ENGINE.replace("100.1", "90.1"), "0.050000").is_err());
        assert!(read_reference(&[], COARSE_ENGINE, "0.050000").is_err());
    }
}
