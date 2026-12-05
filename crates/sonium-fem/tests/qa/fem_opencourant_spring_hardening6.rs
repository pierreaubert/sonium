//! Complete native trajectory for original Type8/Hardening6 miniqa.
//!
//! Integrates original prescribed X velocity and H=6 force/energy history to
//! eight seconds. The five uncoupled, undriven modes remain at rest. Curve
//! data comes from the original deck, never harvested kinematics. Per-channel
//! duration-weighted L2 bands are 1% parity and 0.1% half-step change. The
//! reference's staggered nodal velocity placement is handled explicitly.
//! TIME STEP is metadata; NO NAME is independently checked energy residual,
//! normalized by external work rather than by reference numerical noise.

// Rust guideline compliant 2026-02-21

#[path = "support/spring_observation.rs"]
mod spring_observation;

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::{SpringHardening, TabulatedSpring, TabulatedSpringState};
use sonium_fem::physics::solid::plasticity::funct::Funct1D;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.spring-hardening6.native-parity.v1";
const GOLDEN: &str = include_str!(
    "../../../sonium-qa/goldens/miniqa/PROP/spring_beam_Hardening7/Type8/Hardening6.json"
);
const STARTER_SHA: &str = "4c578fcdf8b3d969097015c7b227b4376f3d6cd8f5aa69c42094fc11cc8d11b2";
const ENGINE_SHA: &str = "31b3135fa8326fd65ccec1e3a577a7a964ab75230c161928be281bed7b7141a5";
const END: f64 = 8.0;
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
    // Original /FUNCT/5 velocity and /FUNCT/1 loading curve. Only X is
    // driven. The other uncoupled modes start at rest and remain exactly zero.
    let velocity = velocity_curve();
    let envelope = curve(
        &[-30.0, -20.0, -10.0, -3.0, 0.0, 3.0, 10.0, 20.0, 30.0],
        &[
            -500.0, -400.0, -200.0, -100.0, 0.0, 100.0, 200.0, 400.0, 500.0,
        ],
    );
    // /FUNCT/10 inverted to deformation(force), preserving every segment.
    let compliance = curve(
        &[
            -1330.0, -700.0, -450.0, -70.0, 0.0, 70.0, 450.0, 700.0, 1330.0,
        ],
        &[-20.0, -10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, 20.0],
    );
    let spring = TabulatedSpring::new(
        500.0,
        envelope,
        SpringHardening::IsotropicNonlinear { compliance },
    );
    let mut state = TabulatedSpringState::default();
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
        let force = [spring.advance(&mut state, q), 0.0, 0.0, 0.0, 0.0];
        output.push(Sample {
            q,
            v,
            force,
            work: state.work(),
        });
    }
    output
}

fn velocity_curve() -> Funct1D {
    curve(
        &[
            0.0, 1.0, 1.001, 1.5, 3.0, 3.001, 5.0, 5.001, 7.0, 7.001, 10.0,
        ],
        &[
            20.0, 20.0, -20.0, -20.0, -20.0, 20.0, 20.0, -20.0, -20.0, 20.0, 20.0,
        ],
    )
}

fn channel(sample: Sample, name: &str) -> Result<f64, String> {
    if let Some(suffix) = name.strip_prefix("Node selection for time history 1 ed node ~") {
        return match suffix.parse::<usize>() {
            Ok(1..=6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Node selection for time history 2 ing node ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(sample.q),
            Ok(4) => Ok(sample.v),
            Ok(2 | 3 | 5 | 6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Spring selection for time history 1 ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(1.0),
            Ok(i @ 2..=6) => Ok(sample.force[i - 2]),
            Ok(7 | 13) => Ok(0.0),
            Ok(8) => Ok(sample.q),
            Ok(9..=12) => Ok(0.0),
            Ok(14) => Ok(sample.work),
            Ok(15) => Ok((1.0 + sample.q.powi(2)).sqrt()),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    match name {
        "MASS" => Ok(5.0),
        "KINETIC ENERGY" => Ok(1.25 * sample.v.powi(2)),
        "ROTATION ENERGY" => Ok(0.0),
        "X-MOMENTUM" => Ok(2.5 * sample.v),
        "Y-MOMENTUM" | "Z-MOMENTUM" => Ok(0.0),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(sample.work),
        "EXTERNAL WORK" => Ok(sample.work + 1.25 * sample.v.powi(2)),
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
    let t = if name == "Node selection for time history 2 ing node ~4" && t > 0.0 {
        // Reference leapfrog TH/NODE velocities are at t-dt_ref/2, while
        // global diagnostics combine the neighboring half-step velocities.
        // Original /DT scale .01, total spring mass 5, largest stiffness 1000.
        let reference_dt = 0.01 * (5.0_f64 / 1000.0).sqrt();
        (t - 0.5 * reference_dt).max(0.0)
    } else {
        t
    };
    let index = (t / dt).floor() as usize;
    let next = (index + 1).min(run.len() - 1);
    let weight = t / dt - index as f64;
    let physical = (1.0 - weight) * channel(run[index], name)? + weight * channel(run[next], name)?;
    Ok(spring_observation::observe(
        name,
        t,
        0.01 * (5.0_f64 / 1000.0).sqrt(),
        2.5,
        &velocity_curve(),
        physical,
    ))
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "PROP/spring_beam_Hardening7/Type8/Hardening6"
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
        || golden.channels.len() != 50
    {
        return Err("incomplete reference history".into());
    }
    let reference_dt = 0.01 * (5.0_f64 / 1000.0).sqrt();
    let reference_steps = golden
        .channels
        .get("TIME STEP")
        .ok_or("missing reference timestep")?;
    if reference_steps.values.len() != golden.time.len()
        || !reference_steps
            .values
            .iter()
            .all(|h| h.is_finite() && (h - reference_dt).abs() < 1e-10)
    {
        return Err("reference timestep does not match original sampling convention".into());
    }
    let coarse = solve(DT);
    let fine = solve(DT / 2.0);
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original PROP/spring_beam_Hardening7/Type8/Hardening6 physical histories")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("two nodes, one driven coordinate and uncoupled initially resting modes, full eight-second run")
        .formulation("tabulated spring H=6 isotropic hardening with nonlinear unloading; original cyclic velocity integration and reference half-step nodal sampling")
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
    fn nodal_velocity_and_momentum_use_their_distinct_reference_epochs() {
        let run = solve(DT);
        let t = 1.0005;
        let nodal = at(&run, DT, t, "Node selection for time history 2 ing node ~4").unwrap();
        let momentum = at(&run, DT, t, "X-MOMENTUM").unwrap();
        assert!((nodal - 10.0 * 2.0_f64.sqrt()).abs() < 1e-8);
        assert!(momentum.abs() < 1e-8);
    }

    #[test]
    fn perturbed_force_missing_channel_and_false_balance_are_rejected() {
        let mut g: Golden = serde_json::from_str(GOLDEN).unwrap();
        g.channels
            .get_mut("Spring selection for time history 1 ~2")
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
