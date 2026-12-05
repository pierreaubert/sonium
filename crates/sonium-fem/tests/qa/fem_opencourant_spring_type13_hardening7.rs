//! Full native spatial trajectory for original Type13/Hardening7 miniqa.
//!
//! The native beam-spring integrates axial hysteresis, accumulated shear, free
//! transverse motion and free nodal rotation under original prescribed X motion.
//! Reference timestep values are used only to locate staggered observations;
//! native integration uses independent fixed full/half timesteps. No reference
//! kinematics or forces drive the native state. The native work balance is
//! checked independently of the reference diagnostic sampling conversion.

// Rust guideline compliant 2026-02-21

#[path = "support/spring_observation.rs"]
mod spring_observation;

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::{
    PlanarSpringBeam, PlanarSpringBeamState, SpringHardening, TabulatedSpring,
};
use sonium_fem::physics::solid::plasticity::funct::Funct1D;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.spring-type13-hardening7.native-parity.v1";
const GOLDEN: &str = include_str!(
    "../../../sonium-qa/goldens/miniqa/PROP/spring_beam_Hardening7/Type13/Hardening7.json"
);
const STARTER_SHA: &str = "9683f911bcfc86f09103f8416d94185ae0ad211cb6b20f5be1aa4cbb69726f01";
const ENGINE_SHA: &str = "d18a3c8a1622c03fdc14e8a6c02868beae392ab1eef26505af0ac952a87dece4";
const END: f64 = 8.0;
const DT: f64 = 1e-4;

#[derive(Clone, Copy)]
struct Sample {
    q: f64,
    y: f64,
    vy: f64,
    angle: f64,
    omega: f64,
    shear: f64,
    external: f64,
    v: f64,
    force: [f64; 5],
    work: f64,
}

fn curve(x: &[f64], y: &[f64]) -> Funct1D {
    Funct1D::new(x.to_vec(), y.to_vec()).unwrap()
}

fn solve(dt: f64) -> Vec<Sample> {
    // Original TYPE13 spring: total mass 4.55, total inertia 30.68.
    // X is prescribed; Y and the clockwise Z rotation are free.
    // Reflection symmetry leaves the remaining coordinates at zero.
    let velocity = velocity_curve();
    let grid = [-50.0, -20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0, 50.0];
    let axial = TabulatedSpring::new(
        500.0,
        curve(
            &grid,
            &[
                -391.202301,
                -299.573227,
                -230.258509,
                -160.943791,
                0.0,
                160.943791,
                230.258509,
                299.573227,
                391.202301,
            ],
        ),
        SpringHardening::ElasticHysteresis {
            unloading: curve(
                &grid,
                &[
                    -270.80502,
                    -179.175946,
                    -109.861228,
                    -40.5465108,
                    0.0,
                    40.5465108,
                    109.861228,
                    179.175946,
                    270.80502,
                ],
            ),
        },
    );
    let shear = TabulatedSpring::new(
        500.0,
        curve(
            &[-30.0, -20.0, -10.0, -3.0, 0.0, 3.0, 10.0, 20.0, 30.0],
            &[
                -500.0, -400.0, -200.0, -100.0, 0.0, 100.0, 200.0, 400.0, 500.0,
            ],
        ),
        SpringHardening::Elastic,
    );
    let beam = PlanarSpringBeam::new(axial, shear);
    let mut state = PlanarSpringBeamState::new([[0.0, 0.0], [0.0, 1.0]]);
    let mut output = vec![Sample {
        q: 0.0,
        y: 1.0,
        vy: 0.0,
        angle: 0.0,
        omega: 0.0,
        shear: 0.0,
        external: 0.0,
        v: 0.0,
        force: [0.0; 5],
        work: 0.0,
    }];
    let (mut x, mut y, mut vy, mut ay) = (0.0, 1.0, 0.0, 0.0);
    let (mut angle, mut omega, mut alpha) = (0.0, 0.0, 0.0);
    let (mut reaction_x, mut driving_work) = (0.0, 0.0);
    let mass = 4.55 / 2.0;
    let inertia = 30.68 / 2.0;
    for step in 1..=(END / dt).round() as usize {
        let t = step as f64 * dt;
        let vx = velocity.eval_extrapolated(t);
        let dx = 0.5 * dt * (velocity.eval_extrapolated(t - dt) + vx);
        x += dx;
        y += dt * vy + 0.5 * dt * dt * ay;
        angle += dt * omega + 0.5 * dt * dt * alpha;
        let response = beam.advance(&mut state, [[0.0, 0.0], [x, y]], [0.0, angle]);
        let next_ay = response.forces[1][1] / mass;
        let next_alpha = response.moments[1] / inertia;
        vy += 0.5 * dt * (ay + next_ay);
        omega += 0.5 * dt * (alpha + next_alpha);
        ay = next_ay;
        alpha = next_alpha;
        let next_reaction = response.forces[0][0];
        driving_work += 0.5 * (reaction_x + next_reaction) * dx;
        reaction_x = next_reaction;
        output.push(Sample {
            q: x,
            y,
            vy,
            angle,
            omega,
            shear: response.deformations[1],
            v: vx,
            force: [
                response.resultants[0],
                response.resultants[1],
                0.0,
                0.0,
                0.0,
            ],
            work: response.work,
            external: driving_work + 0.5 * mass * vx * vx,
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
    if let Some(suffix) = name.strip_prefix("Node selection for time history 1 fixed node ~") {
        return match suffix.parse::<usize>() {
            Ok(1..=6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Node selection for time history 2 moving node ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(sample.q),
            Ok(4) => Ok(sample.v),
            Ok(2) => Ok(sample.y - 1.0),
            Ok(5) => Ok(sample.vy),
            Ok(3 | 6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Spring selection for time history 1 ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(1.0),
            Ok(i @ 2..=6) => Ok(sample.force[i - 2]),
            Ok(7) => Ok(0.0),
            Ok(13) => Ok(sample.angle),
            Ok(8) => Ok(sample.q.hypot(sample.y) - 1.0),
            Ok(9) => Ok(sample.shear),
            Ok(10..=12) => Ok(0.0),
            Ok(14) => Ok(sample.work),
            Ok(15) => Ok(sample.q.hypot(sample.y)),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    match name {
        "MASS" => Ok(4.55),
        "KINETIC ENERGY" => Ok(1.1375 * (sample.v.powi(2) + sample.vy.powi(2))),
        "ROTATION ENERGY" => Ok(7.67 * sample.omega.powi(2)),
        "X-MOMENTUM" => Ok(2.275 * sample.v),
        "Y-MOMENTUM" => Ok(2.275 * sample.vy),
        "Z-MOMENTUM" => Ok(0.0),
        "INTERNAL ENERGY" | "SPRING ENERGY" => Ok(sample.work),
        "EXTERNAL WORK" => Ok(sample.external),
        "NO NAME" => Ok(sample.work
            + 1.1375 * (sample.v.powi(2) + sample.vy.powi(2))
            + 7.67 * sample.omega.powi(2)
            - sample.external),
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
        | "PLASTIC WORK" => Ok(0.0),
        _ => Err(format!("unknown channel {name}")),
    }
}

fn at(run: &[Sample], dt: f64, t: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    let t = if name.starts_with("Node selection for time history 2 moving node ~")
        && (name.ends_with("~4") || name.ends_with("~5") || name.ends_with("~6"))
        && t > 0.0
    {
        // Reference leapfrog TH/NODE velocities are at t-dt_ref/2, while
        // global diagnostics combine the neighboring half-step velocities.
        // This reference has adaptive timesteps. The supplied timestep is
        // observation metadata only; it never enters the native solve.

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
        reference_dt,
        2.275,
        &velocity_curve(),
        physical,
    ))
}

fn compare(golden: &Golden) -> Result<QaResult, String> {
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "PROP/spring_beam_Hardening7/Type13/Hardening7"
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
    let coarse = solve(DT);
    let fine = solve(DT / 2.0);
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original PROP/spring_beam_Hardening7/Type13/Hardening7 physical histories")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(GOLDEN.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("two spatial nodes, imposed X and free transverse/rotational motion, complete eight-second trajectory")
        .formulation("finite-rotation beam-spring H=7 axial and H=0 shear laws; free transverse and angular dynamics, independent driving-work integration")
        .tolerance("duration-weighted per-channel L2 <=1%; native half-step <=0.1%; zero channels absolute RMS <=1e-8; energy residual normalized by external work; residual identity <=2e-6 energy scale")
        .metric("native_end_time",(fine.len()-1) as f64*DT/2.0).minimum("native_end_time",END);
    let energy_error = fine
        .iter()
        .map(|sample| {
            (sample.work
                + 1.1375 * (sample.v.powi(2) + sample.vy.powi(2))
                + 7.67 * sample.omega.powi(2)
                - sample.external)
                .abs()
                / sample.external.abs().max(1.0)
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
    fn transverse_history_is_required_for_spatial_parity() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden
            .channels
            .get_mut("Node selection for time history 2 moving node ~2")
            .unwrap()
            .values
            .iter_mut()
            .for_each(|value| *value *= 1.1);
        assert_eq!(compare(&golden).unwrap().status, QaStatus::Failed);
    }

    #[test]
    fn rotational_history_is_required_for_beam_parity() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden
            .channels
            .get_mut("Spring selection for time history 1 ~13")
            .unwrap()
            .values
            .iter_mut()
            .for_each(|value| *value *= 1.1);
        assert_eq!(compare(&golden).unwrap().status, QaStatus::Failed);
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
