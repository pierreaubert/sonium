//! Full-history parity gate for the original final-geometry shell model.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/imposed_geometry_dynamics.rs"]
mod dynamics;
#[path = "support/imposed_geometry.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.imposed-geometry.native-parity.v1";
const CASE: &str = "IMPOSED/IMPDISP_FGEO";
const STARTER_SHA: &str = "ad841cab2870a1df0418df09dc35a6ee8aca732a682769aa513151c39b24b50d";
const ENGINE_SHA: &str = "e4f6873eb903ac7f059814d62130fd891b272398103564df05ed6ed804813f66";
const ORIGINAL: &str = include_str!("../goldens/miniqa/IMPOSED/IMPDISP_FGEO.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const END: f64 = 25.;
const DT: f64 = 0.001;
const OUTPUT: f64 = 0.001;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    // Only the independent integration cap changes. Original mass-scaling
    // factor .9 and target .002 remain byte-for-byte unchanged.
    let expected = ENGINE.replace(
        "/DTIX\n0.002000000000000    0.002000000000000",
        &format!("/DTIX\n{scale}    {scale}"),
    );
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
        || g.channels.len() != 41
        || g.channels.keys().ne(original.channels.keys())
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, END - OUTPUT)?;
    if g.time.len() < 24999 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // Both external refinements retain the original initial scaled mass.
    for (name, expected) in [("MASS", 21.41293), ("ADDED MASS", 0.5427099)] {
        if (g.channels[name].values[0] - expected).abs() > 1e-10 {
            return Err(format!("refinement changed original initial {name}"));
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

#[cfg(test)]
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
/// is checked separately by the reference energy identity, and the
/// native balance additionally by `native_work_error`.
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

// Preserve all interpolation knots from both trajectories on their common domain.
fn history_budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], rel: f64) -> Result<f64, String> {
    history_budget_scaled(ta, a, tb, b, tb, b, rel)
}

/// [`history_budget`] with the normalization norm taken from `(ts, s)`.
fn history_budget_scaled(
    ta: &[f64],
    a: &[f64],
    tb: &[f64],
    b: &[f64],
    ts: &[f64],
    s: &[f64],
    rel: f64,
) -> Result<f64, String> {
    if ta.len() < 2 || tb.len() < 2 || ts.len() < 2 {
        return Err("missing history grid".into());
    }
    let end = ta[ta.len() - 1].min(tb[tb.len() - 1]).min(ts[ts.len() - 1]);
    let mut grid: Vec<_> = ta
        .iter()
        .chain(tb)
        .chain(ts)
        .copied()
        .filter(|t| *t <= end)
        .collect();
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
    let s = grid
        .iter()
        .map(|t| interpolate(ts, s, *t))
        .collect::<Result<Vec<_>, _>>()?;
    budget_scaled(&grid, &a, &b, &s, rel)
}

fn validate_native(solution: &dynamics::Solution) -> Result<(), String> {
    let model = native::Model::original()?;
    let ids: Vec<_> = model.nodes.keys().copied().collect();
    if solution.samples.len() < 25000
        || solution.node_ids != ids
        || solution.displacement.len() != ids.len()
        || solution.velocity.len() != ids.len()
        || solution.inertia.len() != ids.len()
        || !solution
            .displacement
            .iter()
            .chain(&solution.velocity)
            .flatten()
            .all(|v| v.is_finite())
        || !solution
            .inertia
            .iter()
            .flatten()
            .all(|v| v.is_finite() && *v > 0.)
    {
        return Err("incomplete or nonfinite full original native trajectory".into());
    }
    for (i, id) in ids.iter().enumerate() {
        if model.target.contains_key(id) {
            let expected = model.prescribed(*id, END)?;
            for d in 0..3 {
                if (model.nodes[id][d] + solution.displacement[i][d] - expected[0][d]).abs() > 1e-8
                {
                    return Err("original final-geometry constraint was not enforced".into());
                }
            }
        }
    }
    for sample in &solution.samples {
        if sample.observed.keys().copied().collect::<Vec<_>>() != model.observed_nodes {
            return Err("missing native original observation".into());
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
    coarse: &dynamics::Solution,
    fine: &dynamics::Solution,
) -> Result<QaResult, String> {
    validate_native(coarse)?;
    validate_native(fine)?;
    let coarse = &coarse.samples;
    let fine = &fine.samples;
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    for time in [&coarse_time, &fine_time] {
        validate_grid(time, END - 1e-12)?;
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant IMPOSED/IMPDISP_FGEO, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA}"))
        .dimension("8428 original nodes, 8200 Q4 shells, 4214 original final-coordinate constraints and 37926 unconstrained spatial DOFs; full 25 seconds")
        .formulation("native elastic Q4 shells, symmetric V5 frame, original rotary inertia and dynamic mass scaling, ISHELL=1 hourglass stabilization and final-geometry displacement constraints")
        .tolerance("all 40 histories <=1% weighted RMS plus 1e-8 absolute floor; NO NAME (energy-balance error) normalized by EXTERNAL WORK as in the verified spring-hardening gates, with its consistency gated by the reference energy identity and native work error; native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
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
        // NO NAME budgets normalize by EXTERNAL WORK (see `budget_scaled`).
        let scaled = name == "NO NAME";
        let native_temporal = if scaled {
            let scale = native_values(fine, "EXTERNAL WORK")?;
            history_budget_scaled(&coarse_time, &a, &fine_time, &b, &fine_time, &scale, 0.001)?
        } else {
            history_budget(&coarse_time, &a, &fine_time, &b, 0.001)?
        };
        let key = format!("native_temporal:{name}");
        result = result.metric(&key, native_temporal).maximum(key, 1.);
        for (r, g) in refs.iter().enumerate() {
            for (n, (time, values)) in [(&coarse_time, &a), (&fine_time, &b)]
                .into_iter()
                .enumerate()
            {
                let value = if scaled {
                    history_budget_scaled(
                        time,
                        values,
                        &g.time,
                        &g.channels[name].values,
                        &g.time,
                        &g.channels["EXTERNAL WORK"].values,
                        0.01,
                    )?
                } else {
                    history_budget(time, values, &g.time, &g.channels[name].values, 0.01)?
                };
                let key = format!("history_budget:{r}:{n}:{name}");
                result = result.metric(&key, value).maximum(key, 1.);
            }
        }
        let reference_temporal = if scaled {
            history_budget_scaled(
                &refs[0].time,
                &refs[0].channels[name].values,
                &refs[1].time,
                &refs[1].channels[name].values,
                &refs[1].time,
                &refs[1].channels["EXTERNAL WORK"].values,
                0.01,
            )?
        } else {
            history_budget(
                &refs[0].time,
                &refs[0].channels[name].values,
                &refs[1].time,
                &refs[1].channels[name].values,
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
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/coarse_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/fine_reference.json.gz"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/coarse_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/fine_engine.rad"
);

fn run() -> Result<QaResult, String> {
    let model = native::Model::original()?;
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, "0.001000000000000")?,
        read_reference(FINE, FINE_ENGINE, "0.000500000000000")?,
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
    fn references_preserve_original_mass_scaling_and_history_coverage() {
        for (bytes, engine, cap) in [
            (COARSE, COARSE_ENGINE, "0.001000000000000"),
            (FINE, FINE_ENGINE, "0.000500000000000"),
        ] {
            assert_eq!(
                read_reference(bytes, engine, cap).unwrap().channels.len(),
                41
            );
            assert!(
                read_reference(
                    bytes,
                    &engine.replace("25.0000000000000", "24.0000000000000"),
                    cap
                )
                .is_err()
            );
            assert!(
                read_reference(
                    bytes,
                    &engine.replace("0.900000000000000", "0.450000000000000"),
                    cap
                )
                .is_err()
            );
            assert!(read_reference(&bytes[..bytes.len() / 2], engine, cap).is_err());
        }
        assert!(read_reference(COARSE, FINE_ENGINE, "0.000500000000000").is_err());
    }

    #[test]
    fn scaled_history_budget_normalizes_by_the_scale_channel() {
        let ta = [0., 0.5, 1.];
        let tb = [0., 1.];
        let zeros = [0., 0., 0.];
        let tiny = [0.001, 0.001, 0.001];
        let scale = [100., 100.];
        // Error 1e-3 against a work scale of 100 at 1%: budget about 1e-3.
        let value = history_budget_scaled(&ta, &tiny, &tb, &[0., 0.], &tb, &scale, 0.01).unwrap();
        assert!((value - 1e-3).abs() < 1e-5, "{value}");
        // The unscaled relative budget on a zero reference stays huge.
        assert!(history_budget(&ta, &tiny, &tb, &[0., 0.], 0.01).unwrap() > 1e4);
        // A balance error comparable to the total work cannot pass.
        let big = [50., 50., 50.];
        assert!(history_budget_scaled(&ta, &big, &tb, &[0., 0.], &tb, &scale, 0.01).unwrap() > 1.);
        assert!(history_budget_scaled(&ta, &zeros, &tb, &[0., 0.], &[0.], &[1.], 0.01).is_err());
    }

    #[test]
    fn invalid_histories_and_missing_native_leg_fail_closed() {
        assert!(validate_grid(&[0., 24.], END).is_err());
        assert!(interpolate(&[0., 1.], &[0., 1.], 1.1).is_err());
        assert!(budget(&[0., 1.], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
        let empty = dynamics::Solution {
            samples: vec![],
            node_ids: vec![],
            displacement: vec![],
            velocity: vec![],
            inertia: vec![],
            max_work_residual: 0.,
        };
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, "0.001000000000000").unwrap(),
            read_reference(FINE, FINE_ENGINE, "0.000500000000000").unwrap(),
        ];
        assert!(compare(&refs, "test", &empty, &empty).is_err());
    }

    #[test]
    fn static_native_motion_cannot_pass_on_external_health() {
        let m = native::Model::original().unwrap();
        let inertia = dynamics::initial_inertia(&m).unwrap();
        let samples = (0..=25000)
            .map(|i| dynamics::Sample {
                time: i as f64 / 1000.,
                internal: 0.,
                hourglass: 0.,
                kinetic: 0.,
                rotation: 0.,
                external: i as f64 / 1000.,
                mass: 21.41293,
                added_mass: 0.5427099,
                momentum: [0.; 3],
                balance: 0.,
                scaling_work: 0.,
                observed: m.observed_nodes.iter().map(|&id| (id, [0.; 6])).collect(),
            })
            .collect();
        let mut fake = dynamics::Solution {
            samples,
            node_ids: inertia.node_ids,
            displacement: vec![[0.; 6]; 8428],
            velocity: vec![[0.; 6]; 8428],
            inertia: inertia.scaled,
            max_work_residual: 0.,
        };
        assert!(validate_native(&fake).is_err());
        for (i, id) in fake.node_ids.iter().enumerate() {
            if let Some(target) = m.target.get(id) {
                for d in 0..3 {
                    fake.displacement[i][d] = target[d] - m.nodes[id][d];
                }
            }
        }
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, "0.001000000000000").unwrap(),
            read_reference(FINE, FINE_ENGINE, "0.000500000000000").unwrap(),
        ];
        assert_eq!(
            compare(&refs, "test", &fake, &fake).unwrap().status,
            QaStatus::Failed
        );
        assert!(native_values(&fake.samples, "unknown").is_err());
        fake.samples[0].observed.remove(&1);
        assert!(validate_native(&fake).is_err());
    }
}
