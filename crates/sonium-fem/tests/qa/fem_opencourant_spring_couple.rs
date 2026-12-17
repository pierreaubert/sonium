//! Native full-case comparison for the original miniqa RESSORT/couple model.
//!
//! Both nodes have prescribed motion: node 1 is fixed and all six node-2
//! velocities equal one. There are no unconstrained unknowns. The native spring
//! evolves from these original boundary conditions, never harvested strains.
//! TYPE8M_0000.rad has mass 5, inertia 1, fixed global axes, linear stiffnesses
//! below, no damping, and IFAIL=1/IFAIL2=0 with positive limits one (negative
//! limits disabled). The engine deck runs to 1 s. We use independent uniform
//! timesteps instead of the reference's adaptive explicit step controller.
//!
//! Numerical parity uses the QA standard 1% peak-normalized history band,
//! not the tighter vendor self-replay tolerance. Discrete rupture makes the
//! reference's retained work timestep dependent. A separate half-step study
//! limits native changes to 0.1%, and failure must lie in the reference's
//! last-active/first-inactive interval. TIME STEP is solver metadata, not a
//! physical parity channel. All other channels are required and compared.

// Rust guideline compliant 2026-02-21

use std::process::ExitCode;

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::{CoupledSpring6D, CoupledSpringState};
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};

const ID: &str = "fem.opencourant.spring-couple.native-parity.v1";
const GOLDEN: &str = include_str!("../../../sonium-qa/goldens/miniqa/RESSORT/couple.json");
const STARTER_SHA: &str = "174a0c0e07509d422bcae0fffd43eadfef9c6c39f933aee3b60fc34a1379ae0b";
const ENGINE_SHA: &str = "2b1e8500c9b47174369447f89ddc905b78d3f10c937d6973b4645b7f8407f10b";
// Original TYPE8 property, in translation-X/Y/Z then rotation-X/Y/Z order.
const STIFFNESS: [f64; 6] = [1000.0, 100000.0, 100.0, 10.0, 10.0, 10.0];
const END: f64 = 1.0;
const DT: f64 = 1e-4;

#[derive(Clone, Copy)]
struct Sample {
    q: [f64; 6],
    restoring_force: [f64; 6],
    work: f64,
    velocity: f64,
    failed: bool,
}

impl Sample {
    fn channel_names() -> Vec<String> {
        let mut names: Vec<String> = [
            "ADDED MASS",
            "CONTACT ENERGY",
            "DAMPING CONTACT ENERGY",
            "ELASTIC CONTACT ENERGY",
            "FRICTIONAL CONTACT ENERGY",
            "HOURGLASS ENERGY",
            "INLET ENERGY",
            "INLET MASS",
            "NO NAME",
            "OUTLET ENERGY",
            "OUTLET MASS",
            "PERCENTAGE ADDED MASS",
            "PLASTIC WORK",
            "EXTERNAL WORK",
            "INTERNAL ENERGY",
            "SPRING ENERGY",
            "KINETIC ENERGY",
            "ROTATION ENERGY",
            "MASS",
            "X-MOMENTUM",
            "Y-MOMENTUM",
            "Z-MOMENTUM",
            "Spring selection for time history 1 ~1",
            "Spring selection for time history 1 ~14",
            "Spring selection for time history 1 ~15",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for i in 0..6 {
            names.push(format!("Node selection for time history 1 node 1 ~{}", i + 1));
            names.push(format!("Node selection for time history 2 node 2 ~{}", i + 1));
            names.push(format!("Spring selection for time history 1 ~{}", i + 2));
            names.push(format!("Spring selection for time history 1 ~{}", i + 8));
        }
        names.sort();
        names
    }

    fn value(&self, name: &str) -> f64 {
        let kinetic = 3.75 * self.velocity;
        let rotation = 0.75 * self.velocity;
        match name {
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
            | "PLASTIC WORK" => 0.0,
            "EXTERNAL WORK" => self.work + kinetic + rotation,
            "INTERNAL ENERGY" | "SPRING ENERGY" | "Spring selection for time history 1 ~14" => {
                self.work
            }
            "KINETIC ENERGY" => kinetic,
            "ROTATION ENERGY" => rotation,
            "MASS" => 5.0,
            "X-MOMENTUM" | "Y-MOMENTUM" | "Z-MOMENTUM" => 2.5 * self.velocity,
            "Spring selection for time history 1 ~1" => {
                if self.failed {
                    0.0
                } else {
                    1.0
                }
            }
            // Original node separation is (0,1,0); rotations do not change this length.
            "Spring selection for time history 1 ~15" => {
                (self.q[0].powi(2) + (1.0 + self.q[1]).powi(2) + self.q[2].powi(2)).sqrt()
            }
            _ => {
                if name.starts_with("Node selection for time history 1 node 1 ~") {
                    0.0
                } else if let Some(s) = name.strip_prefix("Node selection for time history 2 node 2 ~") {
                    let i = s.parse::<usize>().unwrap() - 1;
                    if i < 3 { self.q[i] } else { self.velocity }
                } else if let Some(s) = name.strip_prefix("Spring selection for time history 1 ~") {
                    let k = s.parse::<usize>().unwrap();
                    if (2..=7).contains(&k) {
                        -self.restoring_force[k - 2]
                    } else {
                        self.q[k - 8]
                    }
                } else {
                    panic!("unknown channel {name}")
                }
            }
        }
    }
}

struct Run {
    dt: f64,
    samples: Vec<Sample>,
    failure_time: f64,
    energy_balance: f64,
}

fn solve(dt: f64) -> Run {
    let spring = CoupledSpring6D::new(STIFFNESS, [0.0; 6], [1.0; 6], [f64::INFINITY; 6]);
    let mut state = CoupledSpringState::default();
    let steps = (END / dt).round() as usize;
    let mut samples = Vec::with_capacity(steps + 1);
    let mut failure_time = f64::NAN;
    let mut energy_balance: f64 = 0.0;
    let mut q = [0.0; 6];
    for step in 0..=steps {
        // The deck velocity function is identically one throughout [0, 1].
        if step > 0 {
            q.iter_mut().for_each(|x| *x += dt);
        }
        let response = spring.advance(&mut state, q, dt);
        if response.failed && failure_time.is_nan() {
            failure_time = step as f64 * dt;
        }
        energy_balance = energy_balance.max(
            (response.work - response.elastic_energy - response.dissipated_energy).abs()
                / response.work.abs().max(1.0),
        );
        let velocity = if step == 0 { 0.0 } else { 1.0 };
        samples.push(Sample {
            q,
            restoring_force: response.restoring_force,
            work: response.work,
            velocity,
            failed: response.failed,
        });
    }
    Run {
        dt,
        samples,
        failure_time,
        energy_balance,
    }
}

impl Run {
    fn at(&self, name: &str, time: f64) -> f64 {
        let index = (time / self.dt).floor() as usize;
        let next = (index + 1).min(self.samples.len() - 1);
        let weight = time / self.dt - index as f64;
        self.samples[index].value(name) * (1.0 - weight) + self.samples[next].value(name) * weight
    }
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "RESSORT/couple"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(ENGINE_SHA)
    {
        return Err("reference identity, deck hashes, or termination mismatch".into());
    }
    if golden.time.len() < 100
        || golden.time[0] != 0.0
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
        || *golden.time.last().unwrap() < 0.95 * END
    {
        return Err("incomplete or invalid reference time grid".into());
    }
    let solve_start = std::time::Instant::now();
    let coarse = solve(DT);
    let fine = solve(DT / 2.0);
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let expected: Vec<_> = golden
        .channels
        .keys()
        .filter(|k| k.as_str() != "TIME STEP")
        .cloned()
        .collect();
    if expected != Sample::channel_names() {
        return Err("physical channel set mismatch".into());
    }
    let mut parity: f64 = 0.0;
    let mut temporal: f64 = 0.0;
    for (name, channel) in &golden.channels {
        if channel.values.len() != golden.time.len()
            || !channel.values.iter().all(|x| x.is_finite())
        {
            return Err(format!("invalid reference channel {name}"));
        }
        if name == "TIME STEP" {
            continue;
        }
        let peak = channel.values.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for (&t, &reference) in golden.time.iter().zip(&channel.values) {
            let actual = fine.at(name, t);
            if !actual.is_finite() {
                return Err(format!("nonfinite native {name}"));
            }
            parity = parity.max((actual - reference).abs() / (1e-8 + 0.01 * peak));
            temporal = temporal.max((actual - coarse.at(name, t)).abs() / (1e-8 + 0.001 * peak));
        }
    }
    let active = &golden.channels["Spring selection for time history 1 ~1"].values;
    let failure = active
        .iter()
        .position(|x| *x == 0.0)
        .ok_or("reference never ruptures")?;
    if failure == 0
        || active[..failure].iter().any(|x| *x != 1.0)
        || active[failure..].iter().any(|x| *x != 0.0)
    {
        return Err("invalid reference rupture sequence".into());
    }
    let bracket_error = (golden.time[failure - 1] - fine.failure_time).max(0.0)
        + (fine.failure_time - golden.time[failure]).max(0.0);
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference("OpenCourant original RESSORT/couple checked-in full history")
        .reference_checksum(format!("sha256:{:x}", Sha256::digest(GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("two nodes, six prescribed relative coordinates, complete 1 s run")
        .formulation("linear six-mode spring, coupled quadratic irreversible rupture; original fixed-frame velocity boundary conditions")
        .tolerance("all physical history channels <=1% peak +1e-8; half-step <=0.1% peak +1e-8; rupture inside reference sample bracket; work balance <=1e-10")
        .metric("history_error_budget_fraction", parity).maximum("history_error_budget_fraction", 1.0)
        .metric("temporal_error_budget_fraction", temporal).maximum("temporal_error_budget_fraction", 1.0)
        .metric("rupture_bracket_error_s", bracket_error).maximum("rupture_bracket_error_s", 0.0)
        .metric("energy_balance", fine.energy_balance.max(coarse.energy_balance)).maximum("energy_balance", 1e-10)
        .metric("native_end_time", END).minimum("native_end_time", END)
        .metric("physical_channels_compared", expected.len() as f64)
        .metric("native_failure_time", fine.failure_time);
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
        .unwrap_or_else(|error| QaResult::failed(ID, error));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(json) => println!("QA_RESULT: {json}"),
        Err(error) => {
            eprintln!("FAILED: {error}");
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
    fn original_couple_case_matches_native_history() {
        let golden = serde_json::from_str(GOLDEN).unwrap();
        let result = compare(&golden).unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{:?}", result);
    }

    #[test]
    fn corrupted_reference_cannot_pass() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden
            .channels
            .get_mut("INTERNAL ENERGY")
            .unwrap()
            .values
            .iter_mut()
            .for_each(|x| *x *= 2.0);
        assert_eq!(compare(&golden).unwrap().status, QaStatus::Failed);
        golden.channels.remove("MASS");
        assert!(compare(&golden).is_err());
        golden.meta.deck_sha256.starter.clear();
        assert!(compare(&golden).is_err());
    }
}

#[test]
fn validation_gate() -> impl std::process::Termination {
    main()
}
