//! Full-history parity gate for the original LAW13 deformable/rigid solid model.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/rigid_solids_dynamics.rs"]
mod dynamics;
#[path = "support/rigid_solids.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.rigid-solids.native-parity.v1";
const CASE: &str = "LOIS/LOI13/solide";
const STARTER_SHA: &str = "b0c6e648276beec388b5e939b0db0173b76d59d447df083000b9c64c135837b3";
const ENGINE_SHA: &str = "329dbf11cc7c1b3db183321927ad9fb4baf27b68972563a5361192a3df05749e";
const ORIGINAL: &str = include_str!("../goldens/miniqa/LOIS/LOI13/solide.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const DT: f64 = 0.001;
const OUTPUT: f64 = 1e-3;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    let expected = ENGINE
        .replace(".9 0", &format!("{scale} 0"))
        .replace("\n .01\n", "\n .001\n");
    if engine != expected {
        return Err("refinement changed physical input cards".into());
    }
    let mut source = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    let g: Golden = serde_json::from_str(&source).map_err(|e| e.to_string())?;
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    if g.schema != "opencourant-golden-v1"
        || g.case != CASE
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(checksum(engine.as_bytes()).as_str())
        || g.channels.len() != 23
        || g.channels.keys().ne(original.channels.keys())
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, native::END - 0.005)?;
    if g.time.len() < 3000 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // Retain the original deformable and rigid-part inertia without mass scaling.
    for (name, expected) in [("MASS", 21060.), ("ADDED MASS", 0.)] {
        if g.channels[name]
            .values
            .iter()
            .any(|x| (x - expected).abs() > 1e-12)
        {
            return Err(format!("refinement changed original {name}"));
        }
    }
    Ok(g)
}

fn validate_grid(time: &[f64], minimum_end: f64) -> Result<(), String> {
    if time.len() < 2
        || time[0] != 0.
        || time[time.len() - 1] < minimum_end
        || !time
            .iter()
            .all(|t| t.is_finite() && (0. ..=native::END + 1e-12).contains(t))
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("incomplete or invalid history time grid".into());
    }
    Ok(())
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> Result<f64, String> {
    if time.len() < 2
        || time.len() != values.len()
        || !t.is_finite()
        || t < time[0]
        || t > time[time.len() - 1]
    {
        return Err("observation outside history or invalid history length".into());
    }
    let hi = time.partition_point(|s| *s < t).min(time.len() - 1);
    let lo = hi.saturating_sub(1);
    let w = if hi == lo {
        0.
    } else {
        (t - time[lo]) / (time[hi] - time[lo])
    };
    let value = (1. - w) * values[lo] + w * values[hi];
    if !value.is_finite() {
        return Err("nonfinite history observation".into());
    }
    Ok(value)
}

fn budget(time: &[f64], actual: &[f64], reference: &[f64], relative: f64) -> Result<f64, String> {
    budget_scaled(time, actual, reference, reference, relative)
}

/// Weighted RMS budget whose normalization norm is taken from `scale`.
///
/// The NO NAME channel is each integrator's own energy-balance error,
/// which converges to zero under refinement; a relative norm on the
/// channel itself is then scale-invariant (about 1/relative however
/// fine the reference) and can never certify agreement. Following the
/// verified spring-hardening gates, NO NAME is normalized by the
/// EXTERNAL WORK history instead: independent integrators need not
/// reproduce each other's numerical error, only keep it small against
/// the total work. NO NAME consistency with the printed energy terms
/// is checked separately by the reference energy identity.
fn budget_scaled(
    time: &[f64],
    actual: &[f64],
    reference: &[f64],
    scale: &[f64],
    relative: f64,
) -> Result<f64, String> {
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || scale.len() != time.len()
        || !actual
            .iter()
            .chain(reference)
            .chain(scale)
            .all(|x| x.is_finite())
        || !time.iter().all(|x| x.is_finite())
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("invalid histories for comparison".into());
    }
    let mut error = 0.;
    let mut norm = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        error +=
            w * ((actual[i] - reference[i]).powi(2) + (actual[i - 1] - reference[i - 1]).powi(2));
        norm += w * (scale[i].powi(2) + scale[i - 1].powi(2));
    }
    let value =
        error.sqrt() / (relative * norm.sqrt() + 1e-8 * (time[time.len() - 1] - time[0]).sqrt());
    if !value.is_finite() {
        return Err("nonfinite history budget".into());
    }
    Ok(value)
}

fn native_values(samples: &[dynamics::Sample], name: &str) -> Result<Vec<f64>, String> {
    samples
        .iter()
        .map(|s| {
            s.channel(name)
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("unmapped/nonfinite native history {name}"))
        })
        .collect()
}

fn compare(
    refs: &[Golden; 2],
    checksums: &str,
    coarse: &[dynamics::Sample],
    fine: &[dynamics::Sample],
) -> Result<QaResult, String> {
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    for time in [&coarse_time, &fine_time] {
        validate_grid(time, native::END - 1e-12)?;
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant LOIS/LOI13/solide, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA}"))
        .dimension("732 original nodes plus three generated main nodes, 464 deformable and 48 rigid bricks, three freely moving rigid parts; full 8.01 seconds")
        .formulation("native LAW2 finite-strain centroid solids, selected hourglass and bulk viscosity, assembled rigid inertia with finite rotation, both original boundary cards and exact prescribed ramp motion")
        .tolerance("all 22 histories <=1% weighted RMS plus 1e-8 absolute floor; NO NAME (energy-balance error) normalized by EXTERNAL WORK as in the verified spring-hardening gates, with its consistency gated by the reference energy identity; native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",*fine_time.last().ok_or("empty native history")?).minimum("native_end_time",native::END-1e-12);
    let work_scale = fine.iter().map(|s| s.external.abs()).fold(0., f64::max);
    if !work_scale.is_finite() || work_scale <= 0. {
        return Err("native history has no finite applied work".into());
    }
    let mut work_error: f64 = 0.;
    for s in fine {
        if !s.balance.is_finite() {
            return Err("nonfinite native work residual".into());
        }
        work_error = work_error.max(s.balance.abs() / work_scale);
    }
    result = result
        .metric("native_work_error", work_error)
        .maximum("native_work_error", 1e-4)
        .metric(
            "rigid_geometry_error",
            fine.iter().map(|s| s.rigid_error).fold(0., f64::max),
        )
        .maximum("rigid_geometry_error", 1e-10);
    for (name, _) in refs[0]
        .channels
        .iter()
        .filter(|(n, _)| n.as_str() != "TIME STEP")
    {
        let a = native_values(coarse, name)?;
        let b = native_values(fine, name)?;
        let previous = fine_time
            .iter()
            .map(|t| interpolate(&coarse_time, &a, *t))
            .collect::<Result<Vec<_>, _>>()?;
        // NO NAME budgets normalize by EXTERNAL WORK (see `budget_scaled`).
        let native_temporal = if name == "NO NAME" {
            let scale = native_values(fine, "EXTERNAL WORK")?;
            budget_scaled(&fine_time, &previous, &b, &scale, 0.001)?
        } else {
            budget(&fine_time, &previous, &b, 0.001)?
        };
        let key = format!("native_temporal:{name}");
        result = result.metric(&key, native_temporal).maximum(key, 1.);
        for (r, g) in refs.iter().enumerate() {
            let observed = g
                .time
                .iter()
                .map(|t| interpolate(&fine_time, &b, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let value = if name == "NO NAME" {
                budget_scaled(
                    &g.time,
                    &observed,
                    &g.channels[name].values,
                    &g.channels["EXTERNAL WORK"].values,
                    0.01,
                )?
            } else {
                budget(&g.time, &observed, &g.channels[name].values, 0.01)?
            };
            let key = format!("history_budget:{r}:{name}");
            result = result.metric(&key, value).maximum(key, 1.);
        }
        let end = refs[0]
            .time
            .last()
            .unwrap()
            .min(*refs[1].time.last().unwrap());
        let count = refs[1].time.partition_point(|t| *t <= end);
        let grid = &refs[1].time[..count];
        let observed = grid
            .iter()
            .map(|t| interpolate(&refs[0].time, &refs[0].channels[name].values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let reference_temporal = if name == "NO NAME" {
            budget_scaled(
                grid,
                &observed,
                &refs[1].channels[name].values[..count],
                &refs[1].channels["EXTERNAL WORK"].values[..count],
                0.01,
            )?
        } else {
            budget(
                grid,
                &observed,
                &refs[1].channels[name].values[..count],
                0.01,
            )?
        };
        let key = format!("reference_temporal:{name}");
        result = result.metric(&key, reference_temporal).maximum(key, 1.);
    }
    for (r, g) in refs.iter().enumerate() {
        let scale = g.channels["EXTERNAL WORK"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0., f64::max)
            .max(1e-30);
        let mut error: f64 = 0.;
        for i in 0..g.time.len() {
            let get = |n: &str| g.channels[n].values[i];
            // Plastic work is already included in INTERNAL ENERGY.
            let residual = get("INTERNAL ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("HOURGLASS ENERGY")
                + get("CONTACT ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            error = error.max(residual.abs() / scale);
        }
        let key = format!("reference_energy_identity:{r}");
        result = result.metric(&key, error).maximum(key, 2e-6);
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

const COARSE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/coarse_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/fine_reference.json.gz"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/coarse_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/fine_engine.rad"
);

fn run() -> Result<QaResult, String> {
    let model = native::Model::original()?;
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, ".45")?,
        read_reference(FINE, FINE_ENGINE, ".225")?,
    ];
    let hashes = format!(
        "coarse-sha256:{};fine-sha256:{}",
        checksum(COARSE),
        checksum(FINE)
    );
    let coarse = dynamics::solve(&model, DT, OUTPUT)?;
    let fine = dynamics::solve(&model, DT / 2., OUTPUT)?;
    compare(&refs, &hashes, &coarse, &fine)
}

fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(line) => println!("QA_RESULT: {line}"),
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
    fn both_references_retain_physical_inputs_and_complete_histories() {
        for (bytes, engine, scale) in [(COARSE, COARSE_ENGINE, ".45"), (FINE, FINE_ENGINE, ".225")]
        {
            assert_eq!(
                read_reference(bytes, engine, scale).unwrap().channels.len(),
                23
            );
            assert!(read_reference(bytes, &engine.replace("8.01", "8.02"), scale).is_err());
            assert!(read_reference(&bytes[..bytes.len() / 2], engine, scale).is_err());
        }
        assert!(read_reference(COARSE, FINE_ENGINE, ".225").is_err());
    }
    #[test]
    fn scaled_budget_normalizes_by_the_scale_channel() {
        let time = [0., 1.];
        let reference = [0., 0.];
        let actual = [0.001, 0.001];
        let scale = [100., 100.];
        // Error 1e-3 against a work scale of 100 at 1%: budget 1e-3/(1+floor).
        let value = budget_scaled(&time, &actual, &reference, &scale, 0.01).unwrap();
        assert!((value - 1e-3).abs() < 1e-6, "{value}");
        // The unscaled relative budget on a zero reference stays huge:
        // this is the scale invariance the scaled form exists to avoid.
        assert!(budget(&time, &actual, &reference, 0.01).unwrap() > 1e4);
        // A balance error comparable to the total work cannot pass.
        assert!(budget_scaled(&time, &[50., 50.], &reference, &scale, 0.01).unwrap() > 1.);
        assert!(budget_scaled(&time, &actual, &reference, &[100.], 0.01).is_err());
    }

    #[test]
    fn invalid_observations_fail_closed() {
        assert!(validate_grid(&[0., 0.6], native::END).is_err());
        assert!(validate_grid(&[0., f64::NAN, native::END], native::END).is_err());
        assert!(interpolate(&[0., 1.], &[0., 1.], 1.1).is_err());
        assert!(budget(&[0., 1.], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
    }
    fn zero_sample() -> dynamics::Sample {
        dynamics::Sample {
            time: 0.,
            internal: 0.,
            plastic: 0.,
            hourglass: 0.,
            kinetic: 0.,
            rotation: 0.,
            external: 0.,
            momentum: [0.; 3],
            balance: 0.,
            rigid_error: 0.,
            work_audit: dynamics::WorkAudit {
                damping_defect: 0.,
                damping_iterations: 0,
                physical: 0.,
                hourglass: 0.,
                balance: 0.,
            },
            displacement: vec![[0.; 3]; 735],
        }
    }

    #[test]
    fn corrupted_native_balance_fails_the_no_name_budget() {
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, ".45").unwrap(),
            read_reference(FINE, FINE_ENGINE, ".225").unwrap(),
        ];
        let model = native::Model::original().unwrap();
        let coarse = dynamics::solve(&model, DT, 0.01).unwrap();
        let mut fine = dynamics::solve(&model, DT, 0.01).unwrap();
        // A balance error of 5% of the applied work is far above the
        // 1%-of-work NO NAME budget, whatever the references contain.
        for sample in &mut fine {
            sample.balance += 0.05 * sample.external;
        }
        let result = compare(&refs, "test", &coarse, &fine).unwrap();
        assert!(result.metrics["history_budget:1:NO NAME"] > 1.);
        assert_eq!(result.status, QaStatus::Failed);
    }

    #[test]
    fn external_health_cannot_pass_static_native_results() {
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, ".45").unwrap(),
            read_reference(FINE, FINE_ENGINE, ".225").unwrap(),
        ];
        let mut fake = [zero_sample(), zero_sample()];
        fake[1].time = native::END;
        fake[1].external = 1.;
        assert_eq!(
            compare(&refs, "test", &fake, &fake).unwrap().status,
            QaStatus::Failed
        );
        assert!(native_values(&fake, "unknown").is_err());
        fake[1].time = 0.5;
        assert!(compare(&refs, "test", &fake, &fake).is_err());
    }
}
