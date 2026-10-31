//! Full native parity for both original composite-shell damping panels.
//!
//! All physical histories are compared. Numerical reference refinement retains
//! the starter and inactive mass-scaling condition; original-reference mode
//! remains available. Neither reference responses nor timesteps drive the native solve.

// Rust guideline compliant 2026-02-21

#[path = "support/damped_composite.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.damped-composite.native-parity.v1";
const ORIGINAL: &str = include_str!("../goldens/miniqa/OPTIONS/damp/new_test_v11.json");
const REFINED: &str =
    include_str!("../goldens/miniqa-refined/OPTIONS/damp/new_test_v11/reference.json");
const ORIGINAL_ENGINE: &str =
    include_str!("../goldens/miniqa-refined/OPTIONS/damp/new_test_v11/original_engine.rad");
const REFINED_ENGINE: &str =
    include_str!("../goldens/miniqa-refined/OPTIONS/damp/new_test_v11/refined_engine.rad");
const STARTER_SHA: &str = "d3a36092354a6786f56330c37e8eb35223cbbaa806d27cf71f8558ee5ddde997";
const ENGINE_SHA: &str = "f7e786e7222d4a9497feaa38359d8ddf03ebff4782c10b41299b588c059ddf08";
const DT: f64 = 1e-6;

fn checksum(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn reference(original: bool) -> Result<(Golden, &'static str, String), String> {
    if checksum(ORIGINAL_ENGINE) != ENGINE_SHA {
        return Err("original engine hash mismatch".into());
    }
    let expected = ORIGINAL_ENGINE
        .replace("/VERS/100", "/VERS/100\n/DT\n9.000000e-004 0.000000e+000")
        .replace("0.000000e+000 2.000000e-004", "0.000000e+000 2.000000e-007")
        .replace("/PRINT/-1", "/PRINT/100000");
    if expected != REFINED_ENGINE {
        return Err(
            "refinement changes more than the permitted timestep and logging controls".into(),
        );
    }
    let source = if original { ORIGINAL } else { REFINED };
    let engine = if original {
        ENGINE_SHA.to_string()
    } else {
        checksum(REFINED_ENGINE)
    };
    let golden: Golden = serde_json::from_str(source).map_err(|e| e.to_string())?;
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "OPTIONS/damp/new_test_v11"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(engine.as_str())
        || golden.channels.keys().ne(original.channels.keys())
        || golden.channels.len() != 189
    {
        return Err(
            "reference identity, termination, deck hashes or physical-channel coverage mismatch"
                .into(),
        );
    }
    if golden.time.len() < 11
        || golden.time[0] != 0.0
        || *golden.time.last().unwrap() < 0.99 * native::END
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete reference time history".into());
    }
    for (name, channel) in &golden.channels {
        if channel.values.len() != golden.time.len()
            || !channel.values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid reference history {name}"));
        }
    }
    if golden.channels["MASS"]
        .values
        .iter()
        .any(|m| (m - 4.017).abs() > 1e-10)
        || golden.channels["ADDED MASS"]
            .values
            .iter()
            .any(|m| m.abs() > 1e-12)
    {
        return Err("reference refinement activated mass scaling".into());
    }
    Ok((golden, source, engine))
}

fn at(samples: &[native::Sample], time: f64, name: &str) -> Result<f64, String> {
    if samples.is_empty()
        || !time.is_finite()
        || time < samples[0].time
        || time > samples.last().unwrap().time
    {
        return Err("requested observation outside native history".into());
    }
    let right = samples
        .partition_point(|s| s.time < time)
        .min(samples.len() - 1);
    let left = right.saturating_sub(1);
    let span = samples[right].time - samples[left].time;
    let fraction = if span > 0.0 {
        (time - samples[left].time) / span
    } else {
        0.0
    };
    let a = samples[left]
        .channel(name)
        .ok_or_else(|| format!("unsupported native channel {name}"))?;
    let b = samples[right]
        .channel(name)
        .ok_or_else(|| format!("unsupported native channel {name}"))?;
    let value = a + fraction * (b - a);
    if !value.is_finite() {
        return Err(format!("nonfinite native history {name}"));
    }
    Ok(value)
}

fn compare(
    golden: &Golden,
    source: &str,
    engine: &str,
    coarse: &[native::Sample],
    fine: &[native::Sample],
) -> Result<QaResult, String> {
    for samples in [coarse, fine] {
        if samples.len() < 2
            || samples[0].time != 0.0
            || !samples.iter().all(|s| s.time.is_finite())
            || !samples.iter().all(|s| {
                [
                    s.wall_work,
                    s.contact_loss,
                    s.damping_work,
                    s.projection_energy,
                ]
                .iter()
                .all(|v| v.is_finite())
            })
            || !samples.windows(2).all(|w| w[1].time > w[0].time)
        {
            return Err("invalid native observation grid".into());
        }
    }
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original OPTIONS/damp/new_test_v11, with documented numerical timestep refinement")
        .reference_checksum(format!("sha256:{}",checksum(source)))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{engine}"))
        .dimension("two ten-quad 15-ply panels, 264 shell DOFs, six cylindrical walls, full 1.001 seconds")
        .formulation("native corotational one-point laminate shells, type-4 quadratic hourglass stabilization, cylindrical impulse contact, original capped force-difference damping")
        .tolerance("each physical history: duration-weighted L2 <=1%; half-step <=0.1%; absolute RMS floor 1e-8; independent native energy balance <=1e-4")
        .metric("native_end_time",fine.last().ok_or("empty native history")?.time)
        .minimum("native_end_time",native::END-1e-12);
    let peak_work = fine
        .iter()
        .map(|s| s.wall_work.abs())
        .fold(0.0_f64, f64::max);
    if peak_work <= 0.0 {
        return Err("native run has no imposed wall work".into());
    }
    let energy_error = fine
        .iter()
        .map(|s| {
            let energy: f64 = s
                .internal
                .iter()
                .chain(&s.kinetic)
                .chain(&s.rotation)
                .chain(&s.hourglass)
                .sum();
            (energy + s.contact_loss + s.damping_work - s.projection_energy - s.wall_work).abs()
                / peak_work
        })
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_energy_balance", energy_error)
        .maximum("native_energy_balance", 1e-4);
    let peak_reference = golden.channels["NO NAME"]
        .values
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let mut reference_balance: f64 = 0.0;
    for i in 0..golden.time.len() {
        let get = |name: &str| golden.channels[name].values[i];
        let identity = get("INTERNAL ENERGY")
            + get("KINETIC ENERGY")
            + get("ROTATION ENERGY")
            + get("HOURGLASS ENERGY")
            - get("EXTERNAL WORK");
        reference_balance =
            reference_balance.max((get("NO NAME") - identity).abs() / peak_reference.max(1e-30));
    }
    result = result
        .metric("reference_balance_identity", reference_balance)
        .maximum("reference_balance_identity", 2e-6);
    let mut temporal: f64 = 0.0;
    for (name, reference) in &golden.channels {
        if name == "TIME STEP" {
            continue;
        }
        let mut squared = 0.0;
        let mut scale = 0.0;
        let mut change = 0.0;
        for (i, &time) in golden.time.iter().enumerate() {
            let left = if i == 0 { time } else { golden.time[i - 1] };
            let right = golden.time.get(i + 1).copied().unwrap_or(time);
            let weight = 0.5 * (right - left);
            let actual = at(fine, time, name)?;
            let previous = at(coarse, time, name)?;
            squared += weight * (actual - reference.values[i]).powi(2);
            scale += weight * reference.values[i].powi(2);
            change += weight * (actual - previous).powi(2);
        }
        let floor = 1e-8 * golden.time.last().unwrap().sqrt();
        let metric = format!("history_budget:{name}");
        result = result
            .metric(&metric, squared.sqrt() / (floor + 0.01 * scale.sqrt()))
            .maximum(metric, 1.0);
        temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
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

fn run(original: bool) -> Result<QaResult, String> {
    let (golden, source, engine) = reference(original)?;
    let coarse = native::solve(DT, 0.001, true, false)?;
    let fine = native::solve(DT / 2.0, 0.001, true, false)?;
    compare(&golden, source, &engine, &coarse, &fine)
}
fn main() -> ExitCode {
    let result = run(std::env::args().any(|arg| arg == "--original-reference"))
        .unwrap_or_else(|error| QaResult::failed(ID, error));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(json) => println!("QA_RESULT: {json}"),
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

    fn snapshot(time: f64) -> native::Sample {
        native::Sample {
            time,
            internal: [0.0; 2],
            kinetic: [0.0; 2],
            rotation: [0.0; 2],
            wall_impulse: [[0.0; 3]; 6],
            wall_work: 0.0,
            contact_loss: 0.0,
            damping_work: 0.0,
            projection_energy: 0.0,
            max_ply_strain: 0.0,
            strains: [[0.0; 6]; 4],
            shells: [[0.0; 25]; 4],
            momentum: [[0.0; 3]; 2],
            hourglass: [0.0; 2],
        }
    }

    #[test]
    fn pinned_references_retain_all_original_channels_and_mass() {
        for original in [false, true] {
            let (golden, _, _) = reference(original).unwrap();
            assert_eq!(golden.channels.len(), 189);
        }
    }

    #[test]
    fn observations_reject_missing_channels_and_extrapolation() {
        let samples = [snapshot(0.0), snapshot(native::END)];
        assert!(at(&[], 0.0, "MASS").is_err());
        assert!(at(&samples, native::END + 0.01, "MASS").is_err());
        assert!(at(&samples, 0.5, "unknown").is_err());
        assert_eq!(at(&samples, 0.5, "MASS").unwrap(), 4.017);
    }

    #[test]
    fn fabricated_trajectory_cannot_pass_on_reference_health() {
        let (golden, source, engine) = reference(false).unwrap();
        let mut samples = [snapshot(0.0), snapshot(native::END)];
        assert!(compare(&golden, source, &engine, &samples, &samples).is_err());
        samples[1].wall_work = 1.0;
        let result = compare(&golden, source, &engine, &samples, &samples).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
        samples[1].contact_loss = f64::NAN;
        assert!(compare(&golden, source, &engine, &samples, &samples).is_err());
    }
}
