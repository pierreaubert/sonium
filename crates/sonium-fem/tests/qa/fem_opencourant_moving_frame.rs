//! Full native rotating-skew history for the original moving-frame miniqa.
//!
//! Both deck entries named FRAME and SKEW are /SKEW/MOV cards: they rotate
//! global displacement/position/velocity/acceleration vectors without moving
//! their origin. The native rigid body and independent ballistic node evolve
//! from original inputs; reference data only supplies comparison epochs.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::joints::FiniteRigidBody;
use sonium_qa::rad::oc_golden::Golden;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.moving-frame.native-parity.v1";
const GOLDEN: &str =
    include_str!("../../../sonium-qa/goldens/miniqa/OPTIONS/frame_or_skew/MOV/frame.json");
const REFINED_GOLDEN: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/frame_or_skew/MOV/frame/reference.json"
);
const ORIGINAL_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/frame_or_skew/MOV/frame/original_engine.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/frame_or_skew/MOV/frame/refined_engine.rad"
);
const STARTER_SHA: &str = "93f5875d421c9ef72e5abad72b7eb3fb896b728514853d4eee29877c4e7d9197";
const ENGINE_SHA: &str = "5ecfbf9ae9ff8d4a0cd90c0b41b4e5ab4fa2014dd747e6547eba52acf73a3ff9";
const END: f64 = 6.29;
const DT: f64 = 1e-4;

fn validate_refinement(original: &str, refined: &str) -> Result<String, String> {
    if format!("{:x}", Sha256::digest(original.as_bytes())) != ENGINE_SHA {
        return Err("original engine hash mismatch".into());
    }
    if refined
        != original
            .replace("/DTIX\n0.01 0.01", "/DTIX\n0.001 0.001")
            .replace("/PRINT/-1/55", "/PRINT/100/55")
    {
        return Err("refinement changed more than numerical controls".into());
    }
    Ok(format!("{:x}", Sha256::digest(refined.as_bytes())))
}
fn compare_refined() -> Result<QaResult, String> {
    let sha = validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE)?;
    let golden = serde_json::from_str(REFINED_GOLDEN).map_err(|e| e.to_string())?;
    compare_against(&golden, &sha, REFINED_GOLDEN)
}

#[derive(Clone, Copy)]
struct Sample {
    p: [f64; 3],
    v: [f64; 3],
    a: [f64; 3],
    free: [f64; 3],
    axes: [[f64; 3]; 3],
    defect: f64,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(v: [f64; 3]) -> [f64; 3] {
    let norm = dot(v, v).sqrt();
    v.map(|x| x / norm)
}

fn solve(dt: f64) -> Vec<Sample> {
    // Original node IDs 10,11,12,13 are mapped to compact indices 0..3.
    let reference = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 1.0, 1.0],
    ];
    let mut body =
        FiniteRigidBody::new(0, vec![1, 2, 3], reference).with_angular_velocity([0.0, 0.0, 1.0]);
    let mut output = Vec::with_capacity((END / dt).round() as usize + 1);
    let mut free = [0.0; 3];
    for step in 0..=(END / dt).round() as usize {
        if step > 0 {
            body.advance_rotation(dt);
            free[0] += dt;
        }
        let p1 = body.slave_position(1, [0.0; 3]);
        let p = body.slave_position(2, [0.0; 3]);
        let p3 = body.slave_position(3, [0.0; 3]);
        let e1 = normalize(std::array::from_fn(|i| p[i] - p1[i]));
        let arm = std::array::from_fn(|i| p3[i] - p1[i]);
        let e3 = normalize(cross(e1, arm));
        let e2 = cross(e3, e1);
        let v = body.slave_velocity(2, [0.0; 3]);
        let a = cross(body.angular_velocity(), v);
        let defect = (dot(p, p) - 4.0)
            .abs()
            .max((body.determinant() - 1.0).abs());
        output.push(Sample {
            p,
            v,
            a,
            free,
            axes: [e1, e2, e3],
            defect,
        });
    }
    output
}
fn sample_at(run: &[Sample], dt: f64, time: f64) -> Sample {
    let i = (time / dt).floor() as usize;
    let j = (i + 1).min(run.len() - 1);
    let w = time / dt - i as f64;
    let lerp = |a: [f64; 3], b: [f64; 3]| std::array::from_fn(|k| (1.0 - w) * a[k] + w * b[k]);
    Sample {
        p: lerp(run[i].p, run[j].p),
        v: lerp(run[i].v, run[j].v),
        a: lerp(run[i].a, run[j].a),
        free: lerp(run[i].free, run[j].free),
        axes: std::array::from_fn(|k| normalize(lerp(run[i].axes[k], run[j].axes[k]))),
        defect: run[i].defect.max(run[j].defect),
    }
}
fn at(run: &[Sample], dt: f64, time: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    let s = sample_at(run, dt, time);
    if let Some((label, suffix)) = name.rsplit_once(" ~") {
        let component = suffix.parse::<usize>().map_err(|e| e.to_string())?;
        if !(1..=6).contains(&component) {
            return Err(format!("unknown channel {name}"));
        }
        const LABELS: [&str; 8] = [
            "DEF node 100 wrto FRAME ID 1 100 with respect to FRAME ID 1",
            "DEF node XLocal=1 wrto FRAME ID 1 12 with respect to FRAME ID 1",
            "DEF node XLocal=1 wrto SKEW ID 2 12 with respect to SKEW ID 2",
            "DEF node XLocal=1 wrto global FRAME 12 with respect to global FRAME",
            "X,A node 100 wrto FRAME ID 1 100 with respect to FRAME ID 1",
            "X,A node XLocal=1 wrto FRAME ID 1 12 with respect to FRAME ID 1",
            "X,A nodes XLocal=1 wrto SKEW ID 2 12 with respect to SKEW ID 2",
            "X,A nodes XLocal=1 wrto global FRAME 12 with respect to global FRAME",
        ];
        if !LABELS.contains(&label) {
            return Err(format!("unknown channel {name}"));
        }
        let free = label.contains(" 100 with respect");
        let global = label.contains("global FRAME");
        let xyz = label.starts_with("X,A ");
        if !(xyz || label.starts_with("DEF "))
            || !(label.contains("FRAME") || label.contains("SKEW"))
        {
            return Err(format!("unknown channel {name}"));
        }
        let vector = if xyz {
            if component <= 3 {
                if free { [0.0; 3] } else { s.a }
            } else if free {
                s.free
            } else {
                s.p
            }
        } else if component <= 3 {
            if free {
                s.free
            } else {
                [s.p[0], s.p[1] - 2.0, s.p[2]]
            }
        } else if free {
            [1.0, 0.0, 0.0]
        } else {
            sample_at(run, dt, (time - reference_dt / 2.0).max(0.0)).v
        };
        let result = if global {
            vector
        } else {
            s.axes.map(|axis| dot(axis, vector))
        };
        return Ok(result[(component - 1) % 3]);
    }
    match name {
        "MASS" => Ok(10.0),
        "ROTATION ENERGY" | "NO NAME" => Ok(0.5),
        "ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "EXTERNAL WORK"
        | "FRICTIONAL CONTACT ENERGY"
        | "HOURGLASS ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "INTERNAL ENERGY"
        | "KINETIC ENERGY"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PERCENTAGE ADDED MASS"
        | "PLASTIC WORK"
        | "SPRING ENERGY"
        | "X-MOMENTUM"
        | "Y-MOMENTUM"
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
        || golden.case != "OPTIONS/frame_or_skew/MOV/frame"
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
        || golden.channels.len() != 71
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
            .all(|h| h.is_finite() && *h > 0.0 && *h <= 0.01)
    {
        return Err("reference timestep does not match original sampling convention".into());
    }
    let coarse = solve(DT);
    let fine = solve(DT / 2.0);
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original moving-skew rigid body and ballistic node; timestep-refined engine controls only")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(reference_json.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{engine_sha}"))
        .dimension("five original spatial nodes, imposed rigid spin and free ballistic point, full 6.29 seconds")
        .formulation("native finite rigid-body rotation and slave kinematics; skew bases rebuilt from moving nodes; initial spin energy conserved")
        .tolerance("duration-weighted per-channel L2 <=1%; native half-step <=0.1%; zero-channel RMS <=1e-8; rigid length/rotation invariant <=1e-8")
        .metric("native_end_time",(fine.len()-1) as f64*DT/2.0).minimum("native_end_time",END)
        .metric("native_rigid_invariant",fine.iter().map(|s|s.defect).fold(0.0_f64,f64::max)).maximum("native_rigid_invariant",1e-8);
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
    fn refined_original_motion_passes_all_histories() {
        let result = compare_refined().unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{result:?}");
    }

    #[test]
    fn skew_projects_vectors_without_translating_the_origin() {
        let run = solve(DT);
        let name = "X,A node XLocal=1 wrto FRAME ID 1 12 with respect to FRAME ID 1 ~4";
        assert!((at(&run, DT, 1.0, name, 0.001).unwrap() - 2.0).abs() < 1e-10);
        let name = "DEF node XLocal=1 wrto FRAME ID 1 12 with respect to FRAME ID 1 ~1";
        assert!(
            (at(&run, DT, 1.0, name, 0.001).unwrap() - 2.0 * (1.0 - 1.0_f64.cos())).abs() < 1e-10
        );
    }

    #[test]
    fn ballistic_and_rigid_histories_are_both_required() {
        let sha = validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE).unwrap();
        for name in [
            "DEF node 100 wrto FRAME ID 1 100 with respect to FRAME ID 1 ~3",
            "DEF node XLocal=1 wrto global FRAME 12 with respect to global FRAME ~4",
        ] {
            let mut golden: Golden = serde_json::from_str(REFINED_GOLDEN).unwrap();
            for value in &mut golden.channels.get_mut(name).unwrap().values {
                *value *= 1.1;
            }
            let result = compare_against(&golden, &sha, REFINED_GOLDEN).unwrap();
            assert_eq!(result.status, QaStatus::Failed);
            assert!(result.metrics[&format!("history_budget:{name}")] > 1.0);
        }
    }

    #[test]
    fn changed_duration_and_unknown_observation_are_rejected() {
        assert!(
            validate_refinement(ORIGINAL_ENGINE, &REFINED_ENGINE.replace("6.29", "6.0")).is_err()
        );
        let run = solve(DT);
        assert!(at(&run, DT, 1.0, "DEF unknown FRAME ~1", 0.001).is_err());
        let mut golden: Golden = serde_json::from_str(REFINED_GOLDEN).unwrap();
        golden.channels.remove("MASS");
        let sha = validate_refinement(ORIGINAL_ENGINE, REFINED_ENGINE).unwrap();
        assert!(compare_against(&golden, &sha, REFINED_GOLDEN).is_err());
    }
}

#[test]
fn validation_gate() -> impl std::process::Termination {
    main()
}
