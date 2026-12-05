//! Complete native evolution of RESSORT/prop_type8/ecrouissage.
//!
//! The original two-node deck prescribes five relative velocities; its sixth
//! spring mode has zero stiffness and no imposed motion. This integrates the
//! original cyclic velocity function and five independent history-dependent
//! modes through ten seconds. Golden data supplies comparison samples only.
//! All physical channels use duration-weighted relative L2 errors (1% parity,
//! 0.1% native half-step change, absolute 1e-8 for zero channels). TIME STEP is
//! solver metadata. The unlabeled NO NAME channel is energy-balance error:
//! internal + kinetic + rotation - external work. Its consistency is checked
//! independently and its norm uses the total-work scale, since independent
//! integrators need not reproduce each other's numerical error. These are
//! numerical parity bands, not vendor replay bands.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::{SpringHardening, TabulatedSpring, TabulatedSpringState};
use sonium_fem::physics::solid::plasticity::funct::Funct1D;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.spring-hardening.native-parity.v1";
const GOLDEN: &str =
    include_str!("../../../sonium-qa/goldens/miniqa/RESSORT/prop_type8/ecrouissage.json");
const STARTER_SHA: &str = "ec93a463ac001f16d00e0cc4733faecd15a71c3136cba2ed3fee7e225898ba61";
const ENGINE_SHA: &str = "3931dc87c5971357ce11be5d796e3881303f6ef67edf32e40b76971e23263841";
const END: f64 = 10.0;
const DT: f64 = 1e-4;

#[derive(Clone, Copy)]
struct Sample {
    q: f64,
    v: f64,
    force: [f64; 5],
    work: f64,
}

fn curve(x: &[f64], y: &[f64]) -> Funct1D {
    Funct1D::new(x.to_vec(), y.to_vec()).unwrap()
}

fn solve(dt: f64) -> Vec<Sample> {
    // Transcribed original /FUNCT/5 through /FUNCT/9 and /PROP/TYPE8/2.
    let velocity = curve(
        &[0.0, 0.99, 1.01, 2.99, 3.01, 5.99, 6.01, 9.99],
        &[20.0, 20.0, -20.0, -20.0, 20.0, 20.0, -20.0, -20.0],
    );
    let envelope = curve(
        &[-10.0, -0.1, 0.0, 0.1, 10.0],
        &[-200.0, -100.0, 0.0, 100.0, 200.0],
    );
    let springs = [
        TabulatedSpring::new(1000.0, envelope.clone(), SpringHardening::Elastic),
        TabulatedSpring::new(1000.0, envelope.clone(), SpringHardening::Isotropic),
        TabulatedSpring::new(1000.0, envelope.clone(), SpringHardening::Separate),
        TabulatedSpring::new(
            1000.0,
            curve(&[-10.0, 0.0, 10.0], &[0.0, 100.0, 200.0]),
            SpringHardening::Kinematic {
                lower: curve(&[-10.0, 0.0, 10.0], &[-200.0, -100.0, 0.0]),
            },
        ),
        TabulatedSpring::new(
            1000.0,
            envelope,
            SpringHardening::NonlinearUnloading {
                residual: curve(&[-10.0, 0.0, 10.0], &[-5.0, 0.0, 5.0]),
            },
        ),
    ];
    let mut states: [TabulatedSpringState; 5] =
        std::array::from_fn(|_| TabulatedSpringState::default());
    let mut output = vec![Sample {
        q: 0.0,
        v: 0.0,
        force: [0.0; 5],
        work: 0.0,
    }];
    let mut q = 0.0;
    for step in 1..=(END / dt).round() as usize {
        let t = step as f64 * dt;
        let v = velocity.eval_extrapolated(t);
        q += 0.5 * dt * (velocity.eval_extrapolated(t - dt) + v);
        let force = std::array::from_fn(|i| springs[i].advance(&mut states[i], q));
        output.push(Sample {
            q,
            v,
            force,
            work: states.iter().map(TabulatedSpringState::work).sum(),
        });
    }
    output
}

fn channel(sample: Sample, name: &str) -> Result<f64, String> {
    if let Some(suffix) = name.strip_prefix("Node selection for time history 1 fixed node ~") {
        return match suffix.parse::<usize>() {
            Ok(1..=6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Node selection for time history 2 moving node ~") {
        return match suffix.parse::<usize>() {
            Ok(1..=3) => Ok(sample.q),
            Ok(4..=6) => Ok(sample.v),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Spring selection for time history 1 ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(1.0),
            Ok(i @ 2..=6) => Ok(sample.force[i - 2]),
            Ok(7 | 13) => Ok(0.0),
            Ok(8..=12) => Ok(sample.q),
            Ok(14) => Ok(sample.work),
            Ok(15) => Ok((2.0 * sample.q.powi(2) + (1.0 + sample.q).powi(2)).sqrt()),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    match name {
        "MASS" => Ok(5.0),
        "KINETIC ENERGY" => Ok(3.75 * sample.v.powi(2)),
        "ROTATION ENERGY" => Ok(2.5 * sample.v.powi(2)),
        "X-MOMENTUM" | "Y-MOMENTUM" | "Z-MOMENTUM" => Ok(2.5 * sample.v),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(sample.work),
        "EXTERNAL WORK" => Ok(sample.work + 6.25 * sample.v.powi(2)),
        "ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "HOURGLASS ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "NO NAME"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PERCENTAGE ADDED MASS"
        | "PLASTIC WORK" => Ok(0.0),
        _ => Err(format!("unknown channel {name}")),
    }
}

fn at(run: &[Sample], dt: f64, t: f64, name: &str) -> Result<f64, String> {
    let index = (t / dt).floor() as usize;
    let next = (index + 1).min(run.len() - 1);
    let weight = t / dt - index as f64;
    Ok((1.0 - weight) * channel(run[index], name)? + weight * channel(run[next], name)?)
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "RESSORT/prop_type8/ecrouissage"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(ENGINE_SHA)
    {
        return Err("reference identity, deck hash or termination mismatch".into());
    }
    if golden.time.len() < 100
        || golden.time[0] != 0.0
        || *golden.time.last().unwrap() < 9.9
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
        || golden.channels.len() != 50
    {
        return Err("incomplete reference history".into());
    }
    let coarse = solve(DT);
    let fine = solve(DT / 2.0);
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original RESSORT/prop_type8/ecrouissage physical histories")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("two nodes, five prescribed cyclic coordinates, full ten-second run")
        .formulation("tabulated spring H=0/1/2/4/5 with extrapolating curves; original imposed velocity integration")
        .tolerance("duration-weighted per-channel L2 <=1%; native half-step <=0.1%; zero channels absolute RMS <=1e-8; energy residual normalized by external work; residual identity <=2e-6 energy scale")
        .metric("native_end_time",(fine.len()-1) as f64*DT/2.0).minimum("native_end_time",END);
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
            let actual = at(&fine, DT / 2.0, t, name)?;
            let previous = at(&coarse, DT, t, name)?;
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
    fn perturbed_force_missing_channel_and_false_balance_are_rejected() {
        let mut g: Golden = serde_json::from_str(GOLDEN).unwrap();
        g.channels
            .get_mut("Spring selection for time history 1 ~3")
            .unwrap()
            .values
            .iter_mut()
            .for_each(|v| *v *= 1.1);
        assert_eq!(compare(&g).unwrap().status, QaStatus::Failed);
        let mut g: Golden = serde_json::from_str(GOLDEN).unwrap();
        g.channels.get_mut("NO NAME").unwrap().values[10] += 100.0;
        assert_eq!(compare(&g).unwrap().status, QaStatus::Failed);
        g.channels.remove("MASS");
        assert!(compare(&g).is_err());
    }

    #[test]
    fn complete_original_hardening_case_matches() {
        let g = serde_json::from_str(GOLDEN).unwrap();
        let result = compare(&g).unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{:?}", result);
    }
}

#[test]
fn validation_gate() -> impl std::process::Termination {
    main()
}
