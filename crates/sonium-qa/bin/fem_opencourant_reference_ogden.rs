//! Full-history parity gate for the original LAW42 reference-state solid model.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/reference_ogden_dynamics.rs"]
mod dynamics;
#[path = "support/reference_ogden.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.reference-ogden.native-parity.v1";
const CASE: &str = "REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42";
const STARTER_SHA: &str = "2c43a69c0d9bee640bdf13474cb58431593088bea966ab9f18eb45880d10b7da";
const ENGINE_SHA: &str = "8c7c472b4527f008f81e86d13cb462de30e3cb079d6e86247325d06df44fc3cd";
const ORIGINAL: &str =
    include_str!("../goldens/miniqa/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const DT: f64 = 0.000015625;
const OUTPUT: f64 = 1e-3;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    let expected = ENGINE.replace(" 0.67 0.", &format!(" {scale} 0."));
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
    validate_grid(&g.time, native::END - 0.00005)?;
    if g.time.len() < 40000 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // Retain the original reference-volume mass without mass scaling.
    for (name, expected) in [("MASS", 940000.), ("ADDED MASS", 0.)] {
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
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || !actual.iter().chain(reference).all(|x| x.is_finite())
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
        norm += w * (reference[i].powi(2) + reference[i - 1].powi(2));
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
        .reference("original OpenCourant REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA}"))
        .dimension("1331 original nodes, 1000 deformable solids, full reference mesh and 121 original Z constraints; full 1.01 seconds")
        .formulation("native LAW42 incremental Ogden solids, 1000-increment reference-state initialization, selected hourglass and bulk viscosity, original constraints and kinetic relaxation")
        .tolerance("all 22 histories <=1% weighted RMS plus 1e-8 absolute floor; native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",*fine_time.last().ok_or("empty native history")?).minimum("native_end_time",native::END-1e-12);
    let initial_energy = fine[0].internal;
    let work_scale = fine
        .iter()
        .map(|s| s.external.abs())
        .fold(initial_energy.abs(), f64::max);
    if !work_scale.is_finite() || work_scale <= 0. {
        return Err("native history has no finite applied work".into());
    }
    let mut work_error: f64 = 0.;
    for s in fine {
        if !s.balance.is_finite() {
            return Err("nonfinite native work residual".into());
        }
        work_error = work_error.max((s.balance - initial_energy).abs() / work_scale);
    }
    result = result
        .metric("native_work_error", work_error)
        .maximum("native_work_error", 1e-4);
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
        let key = format!("native_temporal:{name}");
        result = result
            .metric(&key, budget(&fine_time, &previous, &b, 0.001)?)
            .maximum(key, 1.);
        for (r, g) in refs.iter().enumerate() {
            let observed = g
                .time
                .iter()
                .map(|t| interpolate(&fine_time, &b, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let key = format!("history_budget:{r}:{name}");
            result = result
                .metric(
                    &key,
                    budget(&g.time, &observed, &g.channels[name].values, 0.01)?,
                )
                .maximum(key, 1.);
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
        let key = format!("reference_temporal:{name}");
        result = result
            .metric(
                &key,
                budget(
                    grid,
                    &observed,
                    &refs[1].channels[name].values[..count],
                    0.01,
                )?,
            )
            .maximum(key, 1.);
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
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/1024_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/2048_reference.json.gz"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/1024_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/2048_engine.rad"
);

fn run() -> Result<QaResult, String> {
    let model = native::Model::original()?;
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, "0.0003271484375")?,
        read_reference(FINE, FINE_ENGINE, "0.00016357421875")?,
    ];
    let hashes = format!(
        "coarse-sha256:{};fine-sha256:{}",
        checksum(COARSE),
        checksum(FINE)
    );
    let (coarse, fine) = rayon::join(
        || dynamics::solve(&model, DT, OUTPUT),
        || dynamics::solve(&model, DT / 2., OUTPUT),
    );
    compare(&refs, &hashes, &coarse?, &fine?)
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
        for (bytes, engine, scale) in [
            (COARSE, COARSE_ENGINE, "0.0003271484375"),
            (FINE, FINE_ENGINE, "0.00016357421875"),
        ] {
            assert_eq!(
                read_reference(bytes, engine, scale).unwrap().channels.len(),
                23
            );
            assert!(read_reference(bytes, &engine.replace("1.01", "1.02"), scale).is_err());
            assert!(read_reference(&bytes[..bytes.len() / 2], engine, scale).is_err());
        }
        assert!(read_reference(COARSE, FINE_ENGINE, "0.00016357421875").is_err());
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
            hourglass: 0.,
            kinetic: 0.,
            external: 0.,
            momentum: [0.; 3],
            balance: 0.,
            mass: 940000.,
            relaxation_events: 0,
            displacement: vec![[0.; 3]; 1331],
        }
    }

    #[test]
    fn external_health_cannot_pass_static_native_results() {
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, "0.0003271484375").unwrap(),
            read_reference(FINE, FINE_ENGINE, "0.00016357421875").unwrap(),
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
