//! Full native dynamics of the original all-node damping spring chains.
//!
//! Both chains evolve from assembled stiffness, lumped mass, constant endpoint
//! loads and the original engine's mass-proportional damping coefficient.
//! Reference responses are used only for comparison, never as integration input.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_qa_support::golden::Golden;
use sonium_qa_support::{QaResult, QaStatus};
use sonium_solvers::{
    CsrMatrix, MatrixClass, NewmarkConfig, NewmarkInitial, Ordering, SparseDirectConfig,
    SparseDirectMethod, factorize_sparse, time_integration::try_newmark_integrate,
};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.damping-all-nodes.native-parity.v1";
const GOLDEN: &str =
    include_str!("../../../sonium-qa/goldens/miniqa/OPTIONS/damp/damping_all_nodes/input_44.json");
const STARTER_SHA: &str = "7fe53accfd277eb0effe73a5acc85006bacf371685e4339c314d92d07adae574";
const ENGINE_SHA: &str = "499f3603dbc0109fe2d5d19fe2f4d7f25354c2b46b684b7895d842bb594bee04";
const END: f64 = 2.1;
const DT: f64 = 1e-4;
const ALPHA: f64 = 40.0;

#[derive(Clone, Copy)]
struct Sample {
    q: [f64; 22],
    v: [f64; 22],
    dissipated: f64,
}

fn mass(node: usize) -> f64 {
    if node.is_multiple_of(11) || node % 11 == 10 {
        2.5
    } else {
        5.0
    }
}

fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    let mut entries = Vec::new();
    // Each chain has ten free axial DOFs; node zero is fixed and eliminated.
    for chain in 0..2 {
        for spring in 0..10 {
            let right = 10 * chain + spring;
            entries.push((right, right, 1000.0));
            if spring > 0 {
                entries.extend([
                    (right - 1, right - 1, 1000.0),
                    (right - 1, right, -1000.0),
                    (right, right - 1, -1000.0),
                ]);
            }
        }
    }
    let stiffness = CsrMatrix::from_triplets(20, 20, entries.clone());
    let masses: Vec<_> = (0..20)
        .map(|i| if i % 10 == 9 { 2.5 } else { 5.0 })
        .collect();
    let damping =
        CsrMatrix::from_triplets(20, 20, (0..20).map(|i| (i, i, ALPHA * masses[i])).collect());
    let config =
        NewmarkConfig::average_acceleration(dt, (END / dt).round() as usize).with_history();
    let mut effective: Vec<_> = entries
        .into_iter()
        .map(|(i, j, k)| (i, j, 0.25 * dt * dt * k))
        .collect();
    effective.extend((0..20).map(|i| (i, i, masses[i] * (1.0 + 0.5 * dt * ALPHA))));
    let factor = factorize_sparse(
        &CsrMatrix::from_triplets(20, 20, effective),
        &SparseDirectConfig {
            matrix_class: MatrixClass::SymmetricPositiveDefinite,
            method: SparseDirectMethod::SimplicialCholesky,
            ordering: Ordering::Auto,
            ..SparseDirectConfig::default()
        },
        None,
    )
    .map_err(|e| e.to_string())?;
    let mut load = vec![0.0; 20];
    load[9] = 10.0;
    load[19] = 10.0;
    let initial = NewmarkInitial {
        displacement: vec![0.0; 20],
        velocity: vec![0.0; 20],
        acceleration: (0..20).map(|i| load[i] / masses[i]).collect(),
    };
    let history = try_newmark_integrate(
        Some(&damping),
        &stiffness,
        |_| load.clone(),
        &initial,
        |rhs| factor.solve(rhs).unwrap_or_else(|_| vec![f64::NAN; 20]),
        &config,
    )
    .map_err(|e| e.to_string())?;
    let q = history
        .displacement_history
        .ok_or("missing displacement history")?;
    let v = history.velocity_history.ok_or("missing velocity history")?;
    let mut output = Vec::with_capacity(q.len());
    let mut dissipated = 0.0;
    for step in 0..q.len() {
        if step > 0 {
            for i in 0..20 {
                dissipated +=
                    dt * ALPHA * masses[i] * (0.5 * (v[step][i] + v[step - 1][i])).powi(2);
            }
        }
        let mut sample = Sample {
            q: [0.0; 22],
            v: [0.0; 22],
            dissipated,
        };
        for i in 0..20 {
            let node = 11 * (i / 10) + i % 10 + 1;
            sample.q[node] = q[step][i];
            sample.v[node] = v[step][i];
        }
        output.push(sample);
    }
    Ok(output)
}

fn elastic(s: Sample, chain: usize) -> f64 {
    (0..10)
        .map(|i| 500.0 * (s.q[11 * chain + i + 1] - s.q[11 * chain + i]).powi(2))
        .sum()
}
fn kinetic(s: Sample, chain: usize) -> f64 {
    (11 * chain..11 * chain + 11)
        .map(|i| 0.5 * mass(i) * s.v[i] * s.v[i])
        .sum()
}
fn momentum(s: Sample, chain: usize) -> f64 {
    (11 * chain..11 * chain + 11)
        .map(|i| mass(i) * s.v[i])
        .sum()
}
fn external(s: Sample) -> f64 {
    10.0 * (s.q[10] + s.q[21]) - s.dissipated
}

fn channel(s: Sample, name: &str) -> Result<f64, String> {
    for (prefix, chain, first_id) in [("amorti ", 0, 1), ("non_amorti ", 1, 12)] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Some((object, suffix)) = rest.rsplit_once(" ~") {
                let id = object
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or("invalid object ID")?;
                let component = suffix.parse::<usize>().map_err(|e| e.to_string())?;
                let local = id.checked_sub(first_id).ok_or("invalid object index")?;
                let node = 11 * chain + local;
                if object.contains("Spring selection") && local < 10 {
                    let extension = s.q[node + 1] - s.q[node];
                    return match component {
                        1 => Ok(1.0),
                        2 => Ok(1000.0 * extension),
                        8 => Ok(extension),
                        14 => Ok(500.0 * extension * extension),
                        15 => Ok(1.0 + extension),
                        3..=7 | 9..=13 => Ok(0.0),
                        _ => Err(format!("unknown channel {name}")),
                    };
                }
                if !object.contains(' ') && local < 11 {
                    return match component {
                        2 => Ok(s.q[node]),
                        5 => Ok(s.v[node]),
                        1 | 3 | 4 | 6 => Ok(0.0),
                        _ => Err(format!("unknown channel {name}")),
                    };
                }
                return Err(format!("unknown channel {name}"));
            }
            return match rest {
                "MASS" => Ok(50.0),
                "KE" => Ok(kinetic(s, chain)),
                "IE" => Ok(elastic(s, chain)),
                "YMOM" => Ok(momentum(s, chain)),
                "XMOM" | "ZMOM" | "ERODED" | "HE" | "HEAT" => Ok(0.0),
                _ => Err(format!("unknown channel {name}")),
            };
        }
    }
    match name {
        "MASS" => Ok(100.0),
        "KINETIC ENERGY" => Ok(kinetic(s, 0) + kinetic(s, 1)),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(elastic(s, 0) + elastic(s, 1)),
        "EXTERNAL WORK" => Ok(external(s)),
        "Y-MOMENTUM" => Ok(momentum(s, 0) + momentum(s, 1)),
        "NO NAME" => {
            Ok(elastic(s, 0) + elastic(s, 1) + kinetic(s, 0) + kinetic(s, 1) - external(s))
        }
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
fn at(run: &[Sample], dt: f64, time: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    let half_step = (name.ends_with(" ~5") && !name.contains("Spring selection"))
        || name.ends_with(" KE")
        || name.ends_with(" YMOM");
    let time = if half_step {
        (time - reference_dt / 2.0).max(0.0)
    } else {
        time
    };
    let i = (time / dt).floor() as usize;
    let j = (i + 1).min(run.len() - 1);
    let w = time / dt - i as f64;
    Ok((1.0 - w) * channel(run[i], name)? + w * channel(run[j], name)?)
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "OPTIONS/damp/damping_all_nodes/input_44"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(ENGINE_SHA)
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
        || golden.channels.len() != 473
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
    let solve_start = std::time::Instant::now();
    let (coarse, fine) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| solve(DT));
        let fine = solve(DT / 2.0);
        let coarse = h_coarse
            .join()
            .map_err(|_| "coarse damping thread panicked".to_string())?;
        Ok::<_, String>((coarse?, fine?))
    })?;
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference("OpenCourant original OPTIONS/damp/damping_all_nodes/input_44 physical histories")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("two independent ten-spring spatial chains; 20 free axial DOFs; full 2.1 seconds")
        .formulation("assembled spring stiffness, lumped mass and alpha=40 mass damping; native checked Newmark average acceleration")
        .tolerance("duration-weighted per-channel L2 <=1%; half-step <=0.1%; zero-channel RMS <=1e-8; independent native work balance <=1e-4")
        .metric("native_end_time",(fine.len()-1) as f64*DT/2.0).minimum("native_end_time",END);
    let energy_error = fine
        .iter()
        .map(|&s| channel(s, "NO NAME").unwrap().abs() / external(s).abs().max(1.0))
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
    let result = serde_json::from_str::<Golden>(GOLDEN)
        .map_err(|e| e.to_string())
        .and_then(|g| compare(&g))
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
    fn original_both_chain_histories_and_work_balance_pass() {
        let golden = serde_json::from_str(GOLDEN).unwrap();
        let result = compare(&golden).unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{result:?}");
    }

    #[test]
    fn second_chain_velocity_and_first_chain_force_are_required() {
        for channel in [
            "non_amorti 22 ~5",
            "amorti 10 Spring selection for time histor ~2",
        ] {
            let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
            for value in &mut golden.channels.get_mut(channel).unwrap().values {
                *value *= 1.1;
            }
            let result = compare(&golden).unwrap();
            assert_eq!(result.status, QaStatus::Failed);
            assert!(result.metrics[&format!("history_budget:{channel}")] > 1.0);
        }
    }

    #[test]
    fn incomplete_reference_is_rejected() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden.channels.remove("non_amorti MASS");
        assert!(compare(&golden).is_err());
    }
}

#[test]
fn validation_gate() -> impl std::process::Termination {
    main()
}
