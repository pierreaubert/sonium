//! Full-history parity gate for the original ACCELEROMETRES shell model.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/accelerometer_dynamics.rs"]
mod dynamics;
#[path = "support/accelerometers.rs"]
mod native;
#[path = "support/accelerometer_filter.rs"]
mod observation;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.accelerometers.native-parity.v1";
const CASE: &str = "ACCELEROMETRES";
const STARTER_SHA: &str = "3fe4665454b18d4dcd93ab16bad14b13fbe609f2802dad4117442241bb281e2f";
const ENGINE_SHA: &str = "6ce01c3e9bd77d97ec8fa19bfa94950d88ef05f8630a0bfad931925b0686f462";
const ORIGINAL: &str = include_str!("../goldens/miniqa/ACCELEROMETRES.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const END: f64 = 0.02551;
const DT: f64 = 0.0000025;
const OUTPUT: f64 = 0.000025;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    let expected = ENGINE
        .replace("0.900000 0.000000", &format!("{scale} 0.000000"))
        .replace("0.002538", "0.000025");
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
        || g.channels.len() != 111
        || g.channels.keys().ne(original.channels.keys())
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, END - OUTPUT)?;
    if g.time.len() < 1000 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // Retain the original shell mass without mass scaling.
    for (name, expected) in [("MASS", 0.1607635), ("ADDED MASS", 0.)] {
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
            .all(|t| t.is_finite() && (0. ..=END + 1e-12).contains(t))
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

// Preserve all interpolation knots from both trajectories on their common domain.
fn history_budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], rel: f64) -> Result<f64, String> {
    if ta.len() < 2 || tb.len() < 2 {
        return Err("missing history grid".into());
    }
    let end = ta[ta.len() - 1].min(tb[tb.len() - 1]);
    let mut grid: Vec<_> = ta.iter().chain(tb).copied().filter(|t| *t <= end).collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let a = grid
        .iter()
        .map(|t| interpolate(ta, a, *t))
        .collect::<Result<Vec<_>, _>>()?;
    let b = grid
        .iter()
        .map(|t| interpolate(tb, b, *t))
        .collect::<Result<Vec<_>, _>>()?;
    budget(&grid, &a, &b, rel)
}

fn validate_native(samples: &[dynamics::Sample]) -> Result<(), String> {
    let model = native::Model::original()?;
    let ids: Vec<_> = model.nodes.keys().copied().collect();
    if samples.len() < 1000 {
        return Err("native full history is missing".into());
    }
    for s in samples {
        if s.node_ids != ids
            || s.displacement.len() != 207
            || s.velocity.len() != 207
            || !s
                .displacement
                .iter()
                .chain(&s.velocity)
                .flatten()
                .all(|v| v.is_finite())
            || s.shells.keys().copied().collect::<Vec<_>>() != model.observed_shells
            || s.rigid.keys().copied().collect::<Vec<_>>() != vec![207, 208]
        {
            return Err("incomplete or nonfinite original native spatial trajectory".into());
        }
    }
    Ok(())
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
    validate_native(coarse)?;
    validate_native(fine)?;
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    for time in [&coarse_time, &fine_time] {
        validate_grid(time, END - 1e-12)?;
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant ACCELEROMETRES, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA}"))
        .dimension("207 original nodes, 160 shells with five material points, two rigid grips and 810 unconstrained spatial DOFs; full 0.02551 seconds")
        .formulation("native LAW36 plane-stress Q4 shells, V4 frame, original thickness override, rotary inertia, hourglass stabilization, prescribed grips and accelerometer filter")
        .tolerance("all 110 histories <=1% weighted RMS plus 1e-8 absolute floor; native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",*fine_time.last().ok_or("empty native history")?).minimum("native_end_time",END-1e-12);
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
    for name in refs[0]
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let a = native_values(coarse, name)?;
        let b = native_values(fine, name)?;
        let key = format!("native_temporal:{name}");
        result = result
            .metric(
                &key,
                history_budget(&coarse_time, &a, &fine_time, &b, 0.001)?,
            )
            .maximum(key, 1.);
        for (r, g) in refs.iter().enumerate() {
            for (n, (time, values)) in [(&coarse_time, &a), (&fine_time, &b)]
                .into_iter()
                .enumerate()
            {
                let key = format!("history_budget:{r}:{n}:{name}");
                result = result
                    .metric(
                        &key,
                        history_budget(time, values, &g.time, &g.channels[name].values, 0.01)?,
                    )
                    .maximum(key, 1.);
            }
        }
        let key = format!("reference_temporal:{name}");
        result = result
            .metric(
                &key,
                history_budget(
                    &refs[0].time,
                    &refs[0].channels[name].values,
                    &refs[1].time,
                    &refs[1].channels[name].values,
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
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/1024_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/2048_reference.json.gz"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/1024_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/2048_engine.rad"
);

fn run() -> Result<QaResult, String> {
    let model = native::Model::original()?;
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, "0.0004394531250")?,
        read_reference(FINE, FINE_ENGINE, "0.0002197265625")?,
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
            (COARSE, COARSE_ENGINE, "0.0004394531250"),
            (FINE, FINE_ENGINE, "0.0002197265625"),
        ] {
            assert_eq!(
                read_reference(bytes, engine, scale).unwrap().channels.len(),
                111
            );
            assert!(read_reference(bytes, &engine.replace("0.02551", "0.02"), scale).is_err());
            assert!(read_reference(&bytes[..bytes.len() / 2], engine, scale).is_err());
        }
        assert!(read_reference(COARSE, FINE_ENGINE, "0.0002197265625").is_err());
    }
    #[test]
    fn invalid_observations_fail_closed() {
        assert!(validate_grid(&[0., 0.02], END).is_err());
        assert!(validate_grid(&[0., f64::NAN, END], END).is_err());
        assert!(interpolate(&[0., 1.], &[0., 1.], 1.1).is_err());
        assert!(budget(&[0., 1.], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
    }
    fn zero_sample() -> dynamics::Sample {
        let m = native::Model::original().unwrap();
        dynamics::Sample {
            time: 0.,
            node_ids: m.nodes.keys().copied().collect(),
            displacement: vec![[0.; 6]; 207],
            velocity: vec![[0.; 6]; 207],
            internal: 0.,
            kinetic: 0.,
            rotation: 0.,
            hourglass: 0.,
            plastic: 0.,
            external: 0.,
            balance: 0.,
            mass: 0.16076349753152677,
            momentum: [0.; 3],
            accelerometer: [0.; 3],
            shells: m
                .observed_shells
                .into_iter()
                .map(|n| (n, [0.; 11]))
                .collect(),
            rigid: [(207, [0.; 9]), (208, [0.; 9])].into_iter().collect(),
        }
    }

    #[test]
    fn external_health_cannot_pass_static_native_results() {
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, "0.0004394531250").unwrap(),
            read_reference(FINE, FINE_ENGINE, "0.0002197265625").unwrap(),
        ];
        let mut fake: Vec<_> = (0..=1021)
            .map(|i| {
                let mut s = zero_sample();
                s.time = END * i as f64 / 1021.;
                s.external = i as f64 / 1021.;
                s
            })
            .collect();
        assert_eq!(
            compare(&refs, "test", &fake, &fake).unwrap().status,
            QaStatus::Failed
        );
        assert!(native_values(&fake, "unknown").is_err());
        fake.last_mut().unwrap().displacement.clear();
        assert!(compare(&refs, "test", &fake, &fake).is_err());
        assert!(compare(&refs, "test", &[], &[]).is_err());
    }
}
