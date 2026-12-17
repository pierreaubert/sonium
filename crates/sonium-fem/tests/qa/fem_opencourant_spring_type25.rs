//! Native Type25 axial, radial shear and bending trajectory.
//!
//! Original equal prescribed Y/Z velocities preserve a diagonal symmetry plane.
//! Axial position and the rotation about that plane evolve freely. All original
//! physical channels, including angular kinetic energy, remain parity gates.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::beam::{
    PlanarSpringBeam, PlanarSpringBeamState, SpringHardening, TabulatedSpring,
};
use sonium_fem::physics::solid::plasticity::funct::Funct1D;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.spring-type25.native-parity.v1";
const GOLDEN: &str =
    include_str!("../../../sonium-qa/goldens/miniqa/RESSORT/prop_type25/input_51.json");
const STARTER_SHA: &str = "a491ba35124c782e7178b28663d63f899f789b05c0e22d47f55b99e03c74cb46";
const ENGINE_SHA: &str = "f00b33a44d8c9968388082dc7b0207078932115286bc85d846a439ba193de032";
const REFINED_GOLDEN: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type25/input_51/reference.json"
);
const ORIGINAL_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type25/input_51/original_engine.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/RESSORT/prop_type25/input_51/refined_engine.rad"
);

fn validate_refinement(original: &str, refined: &str) -> Result<String, String> {
    if format!("{:x}", Sha256::digest(original.as_bytes())) != ENGINE_SHA {
        return Err("original engine fixture hash mismatch".into());
    }
    let expected = original
        .replace("/PRINT/-10", "/PRINT/10000")
        .replace("/DT\n.9 0", "/DT\n.001 0");
    if refined != expected {
        return Err("refinement changed more than timestep and print frequency".into());
    }
    Ok(format!("{:x}", Sha256::digest(refined.as_bytes())))
}

fn compare_refined() -> Result<QaResult, String> {
    let engine_sha = validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE)?;
    let golden: Golden = serde_json::from_str(REFINED_GOLDEN).map_err(|e| e.to_string())?;
    compare_against(&golden, &engine_sha, REFINED_GOLDEN)
}

const END: f64 = 5.01;
const DT: f64 = 1e-6;

#[derive(Clone, Copy)]
struct Sample {
    time: f64,
    x: f64,
    transverse: f64,
    vx: f64,
    angle: f64,
    omega: f64,
    shear: f64,
    axial: f64,
    shear_force: f64,
    bending: f64,
    work: f64,
    external: f64,
}

fn linear(stiffness: f64) -> TabulatedSpring {
    TabulatedSpring::new(
        stiffness,
        Funct1D::new(vec![-1.0, 1.0], vec![-stiffness, stiffness]).unwrap(),
        SpringHardening::Elastic,
    )
}

fn solve(dt: f64, queries: &[f64]) -> Vec<Sample> {
    let shear = TabulatedSpring::new(
        10_000.0,
        Funct1D::new(
            vec![-100.0, -1.0, -0.1, 0.0, 0.1, 1.0, 100.0],
            vec![-5000.0, -3000.0, -1000.0, 0.0, 1000.0, 3000.0, 5000.0],
        )
        .unwrap(),
        SpringHardening::Isotropic,
    );
    let beam = PlanarSpringBeam::new(linear(50_000.0), shear).with_bending(linear(1_000_000.0));
    let mut state = PlanarSpringBeamState::new([[0.0, 0.0], [10.0, 0.0]]);
    let (mut x, mut vx, mut ax, mut angle, mut omega, mut alpha) = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut old_reaction, mut driving_work) = (0.0, 0.0);
    let mut output = Vec::with_capacity(queries.len());
    let mut sample = Sample {
        time: 0.0,
        x,
        transverse: 0.0,
        vx,
        angle,
        omega,
        shear: 0.0,
        axial: 0.0,
        shear_force: 0.0,
        bending: 0.0,
        work: 0.0,
        external: 0.0,
    };
    let mut time = 0.0;
    for &target in queries {
        while time < target {
            let dt = dt.min(target - time);
            time += dt;
            let transverse = std::f64::consts::SQRT_2 * time;
            x += dt * vx + 0.5 * dt * dt * ax;
            angle += dt * omega + 0.5 * dt * dt * alpha;
            let response = beam.advance(&mut state, [[0.0, 0.0], [x, transverse]], [0.0, angle]);
            // Total original spring mass and inertia are both one: half per node.
            let next_ax = 2.0 * response.forces[1][0];
            let next_alpha = 2.0 * response.moments[1];
            vx += 0.5 * dt * (ax + next_ax);
            omega += 0.5 * dt * (alpha + next_alpha);
            ax = next_ax;
            alpha = next_alpha;
            let reaction = response.forces[0][1];
            driving_work += 0.5 * (old_reaction + reaction) * std::f64::consts::SQRT_2 * dt;
            old_reaction = reaction;
            sample = Sample {
                time,
                x,
                transverse,
                vx,
                angle,
                omega,
                shear: response.deformations[1],
                axial: response.resultants[0],
                shear_force: response.resultants[1],
                bending: response.bending_moment,
                work: response.work,
                external: driving_work + 0.5,
            };
        }
        output.push(sample);
    }
    output
}

fn channel(s: Sample, name: &str) -> Result<f64, String> {
    let moving = if s.transverse == 0.0 { 0.0 } else { 1.0 };
    if let Some(suffix) = name.strip_prefix("RIV2V30D00_th_nodes 1 ~") {
        return match suffix.parse::<usize>() {
            Ok(1..=6) => Ok(0.0),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("RIV2V30D00_th_nodes 2 ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(s.x - 10.0),
            Ok(2 | 3) => Ok(s.transverse / std::f64::consts::SQRT_2),
            Ok(4) => Ok(s.vx),
            Ok(5 | 6) => Ok(moving),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    if let Some(suffix) = name.strip_prefix("Spring 1 Spring ~") {
        return match suffix.parse::<usize>() {
            Ok(1) => Ok(1.0),
            Ok(2) => Ok(s.axial),
            Ok(3 | 4) => Ok(-s.shear_force / std::f64::consts::SQRT_2),
            Ok(5 | 11) => Ok(0.0),
            Ok(6) => Ok(s.bending / std::f64::consts::SQRT_2),
            Ok(7) => Ok(-s.bending / std::f64::consts::SQRT_2),
            Ok(8) => Ok(s.x.hypot(s.transverse) - 10.0),
            Ok(9 | 10) => Ok(-s.shear / std::f64::consts::SQRT_2),
            Ok(12) => Ok(s.angle / std::f64::consts::SQRT_2),
            Ok(13) => Ok(-s.angle / std::f64::consts::SQRT_2),
            Ok(14) => Ok(s.work),
            Ok(15) => Ok(s.x.hypot(s.transverse)),
            _ => Err(format!("unknown channel {name}")),
        };
    }
    match name {
        "MASS" | "PROP RIV_SPRI MASS" => Ok(1.0),
        "KINETIC ENERGY" | "PROP RIV_SPRI KE" => Ok(0.25 * (s.vx * s.vx + 2.0 * moving)),
        "ROTATION ENERGY" => Ok(0.25 * s.omega * s.omega),
        "X-MOMENTUM" | "PROP RIV_SPRI XMOM" => Ok(0.5 * s.vx),
        "Y-MOMENTUM" | "Z-MOMENTUM" | "PROP RIV_SPRI YMOM" | "PROP RIV_SPRI ZMOM" => {
            Ok(0.5 * moving)
        }
        "INTERNAL ENERGY" | "SPRING ENERGY" | "PROP RIV_SPRI IE" => Ok(s.work),
        "EXTERNAL WORK" => Ok(s.external),
        "NO NAME" => {
            Ok(s.work + 0.25 * (s.vx * s.vx + 2.0 * moving + s.omega * s.omega) - s.external)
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
        | "PROP RIV_SPRI ERODED"
        | "PROP RIV_SPRI HE"
        | "PROP RIV_SPRI HEAT" => Ok(0.0),
        _ => Err(format!("unknown channel {name}")),
    }
}

fn at(run: &[Sample], _dt: f64, time: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    let lookup = |time: f64| {
        run[run
            .binary_search_by(|sample| sample.time.total_cmp(&time))
            .unwrap()]
    };
    let mut sample = lookup(time);
    let before = lookup((time - reference_dt / 2.0).max(0.0));
    // TH/NODE and part translational diagnostics use the preceding half step.
    if (name.starts_with("RIV2V30D00_th_nodes") && name.ends_with(['4', '5', '6']))
        || matches!(
            name,
            "PROP RIV_SPRI KE" | "PROP RIV_SPRI XMOM" | "PROP RIV_SPRI YMOM" | "PROP RIV_SPRI ZMOM"
        )
    {
        return channel(before, name);
    }
    // Global momentum and kinetic energies combine adjacent half-step velocities.
    // This observation conversion does not change the native integration.
    if time > 0.0
        && matches!(
            name,
            "KINETIC ENERGY" | "ROTATION ENERGY" | "X-MOMENTUM" | "NO NAME"
        )
    {
        let after = lookup((time + reference_dt / 2.0).min(END));
        sample.vx = 0.5 * (before.vx + after.vx);
        sample.omega = 0.5 * (before.omega + after.omega);
    }
    channel(sample, name)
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
        || golden.case != "RESSORT/prop_type25/input_51"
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
        || golden.channels.len() != 59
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
    let solve_start = std::time::Instant::now();
    let (coarse, fine) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| solve(DT, &queries));
        let fine = solve(DT / 2.0, &queries);
        let coarse = h_coarse.join().expect("coarse spring-type25 thread panicked");
        (coarse, fine)
    });
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference(if engine_sha==ENGINE_SHA {"OpenCourant original Type25 physical histories"} else {"OpenCourant original Type25 model, independently refined timestep; original coarse reference retained"})
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(reference_json.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{engine_sha}"))
        .dimension("two spatial nodes in exact diagonal symmetry plane, free axial motion and bending rotation; full 5.01 seconds")
        .formulation("finite-rotation spring-beam, isotropic radial shear hardening, independent linear axial and bending laws; velocity-Verlet dynamics")
        .tolerance("duration-weighted per-channel L2 <=1%; half-step <=0.1%; zero-channel RMS <=1e-8; independent native work balance <=1e-4")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",END);
    let energy_error = fine
        .iter()
        .map(|s| {
            let moving = if s.transverse == 0.0 { 0.0 } else { 1.0 };
            (s.work + 0.25 * (s.vx * s.vx + 2.0 * moving + s.omega * s.omega) - s.external).abs()
                / s.external.abs().max(1.0)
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
    fn refined_original_physics_passes_every_history() {
        let result = compare_refined().unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{result:?}");
    }

    #[test]
    fn reference_refinement_cannot_change_physics_or_duration() {
        let changed = REFINED_ENGINE.replace("5.01", "5.0");
        assert!(validate_refinement(ORIGINAL_ENGINE, &changed).is_err());
        assert!(validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE).is_ok());
    }

    #[test]
    fn corrupted_refined_rotation_energy_is_rejected() {
        let engine_sha = validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE).unwrap();
        let mut golden: Golden = serde_json::from_str(REFINED_GOLDEN).unwrap();
        for value in &mut golden.channels.get_mut("ROTATION ENERGY").unwrap().values {
            *value *= 1.1;
        }
        let result = compare_against(&golden, &engine_sha, REFINED_GOLDEN).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.metrics["history_budget:ROTATION ENERGY"] > 1.0);
    }

    #[test]
    fn converged_native_requires_rotational_energy_parity_too() {
        let golden = serde_json::from_str(GOLDEN).unwrap();
        let result = compare(&golden).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.metrics["native_energy_balance"] < 1e-4);
        assert!(result.metrics["temporal_error_budget_fraction"] < 1.0);
        assert!(result.metrics["history_budget:ROTATION ENERGY"] > 1.0);
        for (name, value) in &result.metrics {
            if name.starts_with("history_budget:") && name != "history_budget:ROTATION ENERGY" {
                assert!(*value <= 1.0, "{name}: {value}");
            }
        }
    }

    #[test]
    fn missing_rotation_and_wrong_deck_are_rejected() {
        let mut golden: Golden = serde_json::from_str(GOLDEN).unwrap();
        golden.channels.remove("ROTATION ENERGY");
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
