//! Fail-closed full-history gates for both original NEW_BOX models.

// Rust guideline compliant 2026-02-21
use super::native::{
    self, Case,
    dynamics::{self, Solution},
};
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};
const END: f64 = 0.01;
fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn identity(case: Case) -> (&'static str, &'static str) {
    match case {
        Case::Brick => (
            "fem.opencourant.new-box-grbrick.native-parity.v1",
            "OPTIONS/NEW_BOX_V11/BOX_GRBRICK",
        ),
        Case::Shell => (
            "fem.opencourant.new-box-grshel.native-parity.v1",
            "OPTIONS/NEW_BOX_V11/BOX_GRSHEL",
        ),
    }
}
fn artifacts(case: Case) -> [(&'static [u8], &'static str); 2] {
    match case {
        Case::Brick => [
            (
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/coarse_reference.json.gz"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/coarse_engine.rad"
                ),
            ),
            (
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/fine_reference.json.gz"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/fine_engine.rad"
                ),
            ),
        ],
        Case::Shell => [
            (
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/coarse_reference.json.gz"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/coarse_engine.rad"
                ),
            ),
            (
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/fine_reference.json.gz"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/fine_engine.rad"
                ),
            ),
        ],
    }
}
fn references(case: Case) -> Result<[Golden; 2], String> {
    let model = native::Model::original(case)?;
    let expected = match case {
        Case::Brick => [vec![246], (241..=248).collect(), (241..=248).collect()],
        Case::Shell => {
            let intersection = vec![
                3046, 3058, 3066, 3082, 3097, 3109, 3119, 3138, 3145, 3165, 3176, 3195, 3219, 3237,
                3825, 3846, 3867, 3889, 3907, 3919, 3924, 3947, 3965, 3980, 3999, 4019, 4030,
            ];
            [(2813..=4240).collect(), intersection.clone(), intersection]
        }
    };
    let groups = model.box_groups()?;
    if groups.len() != 3
        || expected
            .iter()
            .enumerate()
            .any(|(i, ids)| groups.get(&(1001 + i)) != Some(ids))
    {
        return Err("geometric element selection differs from starter admission".into());
    }
    let (starter, original_engine) = case.sources();
    let mut result = Vec::new();
    for ((bytes, engine), step) in artifacts(case)
        .into_iter()
        .zip(["0.000050000000000", "0.000025000000000"])
    {
        if engine
            != format!("{original_engine}/DTIX\n{step}    {step}\n/TFILE\n0.000100000000000\n")
        {
            return Err("reference changed original physical deck".into());
        }
        let mut source = String::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_string(&mut source)
            .map_err(|e| e.to_string())?;
        let g: Golden = serde_json::from_str(&source).map_err(|e| e.to_string())?;
        if g.schema != "opencourant-golden-v1"
            || g.case != identity(case).1
            || !g.meta.normal_termination
            || g.meta.deck_sha256.starter != checksum(starter.as_bytes())
            || g.meta.deck_sha256.engine.as_deref() != Some(checksum(engine.as_bytes()).as_str())
            || g.channels.len() != 41
            || g.time.len() < 100
        {
            return Err("reference identity, termination, or coverage mismatch".into());
        }
        validate_grid(&g.time, 0.0099 - 1e-12)?;
        for (name, c) in &g.channels {
            if c.values.len() != g.time.len() || c.values.iter().any(|v| !v.is_finite()) {
                return Err(format!("invalid reference channel {name}"));
            }
        }
        result.push(g);
    }
    let refs: [Golden; 2] = result
        .try_into()
        .map_err(|_| "missing reference refinement")?;
    if refs[0].channels.keys().ne(refs[1].channels.keys()) {
        return Err("reference channel mismatch".into());
    }
    Ok(refs)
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

fn validate_native(case: Case, s: &Solution) -> Result<(), String> {
    let model = native::Model::original(case)?;
    if s.end != END
        || s.steps == 0
        || s.samples.len() != s.steps + 1
        || s.nodes != 4906
        || s.bricks != 2800
        || s.rigid_shells != 1440
        || s.wall_shells != 1
        || s.evaluated_bricks != s.steps * 2800
        || s.evaluated_interfaces != s.steps * 3
        || s.element_ids != model.bricks.iter().map(|e| e.id).collect::<Vec<_>>()
        || s.final_strain.len() != 2800
        || s.final_stress.len() != 2800
        || s.displacement.keys().ne(model.nodes.keys())
        || s.velocity.keys().ne(model.nodes.keys())
    {
        return Err("incomplete native spatial model or evaluation history".into());
    }
    if s.final_strain
        .iter()
        .chain(&s.final_stress)
        .flatten()
        .any(|x| !x.is_finite())
        || s.displacement
            .values()
            .chain(s.velocity.values())
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err("nonfinite native state".into());
    }
    for n in &model.groups[&18] {
        if s.displacement[n] != s.displacement[&6144] || s.velocity[n] != s.velocity[&6144] {
            return Err("rigid constraint violated".into());
        }
    }
    for n in &model.groups[&100] {
        if s.displacement[n] != [0.; 3] || s.velocity[n] != [0.; 3] {
            return Err("wall constraint violated".into());
        }
    }
    for d in [0, 2] {
        if s.displacement[&6144][d] != 0. || s.velocity[&6144][d] != 0. {
            return Err("rigid translation constraint violated".into());
        }
    }
    let t: Vec<_> = s.samples.iter().map(|s| s.time).collect();
    validate_grid(&t, END - 1e-12)?;
    for (i, sample) in s.samples.iter().enumerate() {
        if (sample.time - i as f64 * s.dt).abs() > 1e-12
            || !sample.work_residual.is_finite()
            || !sample.contact_work_defect.is_finite()
            || !sample.interpolation_work_defect.is_finite()
        {
            return Err("invalid native time grid or work ledger".into());
        }
    }
    Ok(())
}
fn values(s: &Solution, name: &str) -> Result<Vec<f64>, String> {
    s.samples
        .iter()
        .map(|p| {
            p.channel(name, s.mass)
                .ok_or_else(|| format!("unmapped/nonfinite physical channel {name}"))
        })
        .collect()
}
fn compare(case: Case, refs: &[Golden; 2], native: &[Solution; 2]) -> Result<QaResult, String> {
    for s in native {
        validate_native(case, s)?;
    }
    let (id, _) = identity(case);
    let mut result=QaResult::passed(id).requested_backend("cpu").actual_backend("cpu")
        .reference("original full-mesh OpenCourant NEW_BOX; two independent temporal refinements; compiled I7FOR3 normal-force controls")
        .input_checksum(format!("starter:{};engine:{}",checksum(case.sources().0.as_bytes()),checksum(case.sources().1.as_bytes())))
        .reference_checksum(format!("{};type7:{}",artifacts(case).iter().map(|(b,_)|checksum(b)).collect::<Vec<_>>().join(";"),native::contact::SOURCE_NORMAL_CONTROL_SHA256))
        .dimension("4906 nodes, 2800 foam HEX8, 1440 rigid sphere shells, fixed wall, three TYPE7 interfaces; END=.01")
        .formulation("full small-strain LAW70 bricks with rate filtering and hourglass dissipation, original rigid-body constraints, gravity and TYPE7 contact")
        .tolerance("40 physical histories: 1% RMS + 1e-8 absolute; native temporal .1%; external temporal 1%; work 1e-4; reference energy identity 2e-6; source normal operator 1e-11");
    for (label, error) in native::contact::source_normal_control_errors()? {
        let key = format!("source_normal_operator:{label}");
        result = result.metric(&key, error).maximum(key, 1e-11);
    }
    let times = native
        .each_ref()
        .map(|s| s.samples.iter().map(|p| p.time).collect::<Vec<_>>());
    for (i, s) in native.iter().enumerate() {
        let scale = s
            .samples
            .iter()
            .map(|p| p.external_work.abs())
            .fold(0_f64, f64::max);
        if scale <= 0. {
            return Err("native gravity work was not executed".into());
        }
        let error = s
            .samples
            .iter()
            .map(|p| p.work_residual.abs() / scale)
            .fold(0_f64, f64::max);
        let key = format!("native_work_error:{i}");
        result = result.metric(&key, error).maximum(key, 1e-4);
    }
    for name in refs[0]
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let a = values(&native[0], name)?;
        let b = values(&native[1], name)?;
        let key = format!("native_temporal:{name}");
        result = result
            .metric(&key, history_budget(&times[0], &a, &times[1], &b, 0.001)?)
            .maximum(key, 1.);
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
        for (r, g) in refs.iter().enumerate() {
            for (n, v) in [&a, &b].into_iter().enumerate() {
                let key = format!("history_budget:{r}:{n}:{name}");
                result = result
                    .metric(
                        &key,
                        history_budget(&times[n], v, &g.time, &g.channels[name].values, 0.01)?,
                    )
                    .maximum(key, 1.);
            }
        }
    }
    for (r, g) in refs.iter().enumerate() {
        let scale = g.channels["EXTERNAL WORK"]
            .values
            .iter()
            .copied()
            .fold(0_f64, f64::max);
        if scale <= 0. {
            return Err("missing external gravity work".into());
        }
        let mut error = 0_f64;
        for i in 0..g.time.len() {
            let get = |n: &str| g.channels[n].values[i];
            let residual = get("KINETIC ENERGY")
                + get("INTERNAL ENERGY")
                + get("HOURGLASS ENERGY")
                + get("ROTATION ENERGY")
                + get("CONTACT ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            error = error.max(residual.abs() / scale);
        }
        let key = format!("reference_energy_identity:{r}");
        result = result.metric(&key, error).maximum(key, 2e-6);
    }
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(e);
    }
    Ok(result)
}
fn run(case: Case) -> Result<QaResult, String> {
    let refs = references(case)?;
    let coarse = dynamics::solve(case, 0.00005)?;
    let fine = dynamics::solve(case, 0.000025)?;
    compare(case, &refs, &[coarse, fine])
}
pub fn main(case: Case) -> ExitCode {
    let result = run(case).unwrap_or_else(|e| QaResult::failed(identity(case).0, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(line) => println!("QA_RESULT: {line}"),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    if passed {
        println!("SUCCESS");
        ExitCode::SUCCESS
    } else {
        println!("FAILED");
        ExitCode::FAILURE
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_hashes_and_full_history_coverage_are_required() {
        for case in [Case::Brick, Case::Shell] {
            let r = references(case).unwrap();
            assert_eq!(r[0].channels.len(), 41);
        }
    }
    #[test]
    fn missing_and_nonfinite_histories_fail_closed() {
        assert!(history_budget(&[], &[], &[0., END], &[0., 0.], 0.01).is_err());
        assert!(budget(&[0., END], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
    }
    #[test]
    fn frozen_full_model_cannot_pass_on_external_health() {
        let refs = references(Case::Brick).unwrap();
        let mut a = dynamics::solve(Case::Brick, 0.0001).unwrap();
        let b = dynamics::solve(Case::Brick, 0.0001).unwrap();
        for s in &mut a.samples {
            s.kinetic = 0.;
            s.external_work = 0.;
            s.momentum = [0.; 3];
        }
        assert!(compare(Case::Brick, &refs, &[a, b]).is_err());
    }
}
