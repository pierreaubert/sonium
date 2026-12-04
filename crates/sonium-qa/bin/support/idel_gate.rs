//! Qualifies original IDEL with fresh full-model solves and all seventy histories.

// Rust guideline compliant 2026-10-09
use super::{history, native, work};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufReader, BufWriter, Write},
    path::PathBuf,
    process::ExitCode,
};

const ID: &str = "fem.opencourant.idel.native-parity.v1";
const CASE: &str = "INTERF/INT_7/idel7=2";
const END: f64 = 0.05;
// Deeper31.25ns/15.625ns diagnostic still fails one small friction impulse.
// The next halving must pass every unchanged gate before case registration.
const STEPS: [f64; 2] = [1.5625e-8, 7.8125e-9];
// The finer full-duration solve needs6.4million drifts, plus its final epoch.
const MAX_NATIVE_CYCLES: usize = 10_000_000;
const STARTER: &str = "09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48";
const ENGINE: &str = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df";
const PIN: &str = "33e685176cccf0c539a3ce07aa2096985a284e2a";
const REFERENCE_HASHES: [&str; 2] = [
    "75d7adba4737815c1e47e331e2a8923ceae5b6b5e0105e5d1db7e85df2cfee78",
    "d1a631fe05e9b976422e40aa71f8d085dc3a65f2bcd668d2c575796732f38c85",
];
const ORIGINAL_HASH: &str = "854f2b0d78437e39fe0e3601f9c1b2eddf92bec2bf0ecbe6c1b840801ed5f7c0";
const ORIGINAL_REFERENCE: &[u8] = include_bytes!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/original_dense_reference.json.gz"
);
const REFERENCES: [&[u8]; 2] = [
    include_bytes!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/source_dense_v1_coarse_reference.json.gz"
    ),
    include_bytes!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/source_dense_v1_fine_reference.json.gz"
    ),
];

#[derive(Debug, Clone)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}
#[derive(Debug, Deserialize)]
struct Channel {
    values: Vec<f64>,
}
#[derive(Debug, Deserialize)]
struct Golden {
    case: String,
    schema: String,
    meta: Value,
    time: Vec<f64>,
    channels: BTreeMap<String, Channel>,
}

fn names() -> BTreeSet<String> {
    let original: Value = serde_json::from_str(include_str!(
        "../../goldens/miniqa/INTERF/INT_7/idel7=2.json"
    ))
    .expect("embedded original history schema");
    original["channels"]
        .as_object()
        .expect("embedded original channels")
        .keys()
        .filter(|k| !matches!(k.as_str(), "TIME STEP" | "TIMESTEP"))
        .cloned()
        .collect()
}

fn validate(s: &Series, minimum_end: f64) -> Result<(), String> {
    if s.channels.len() != 70
        || s.channels.keys().cloned().collect::<BTreeSet<_>>() != names()
        || s.time.len() < 2
        || s.time.first() != Some(&0.)
        || s.time
            .last()
            .is_none_or(|t| *t < minimum_end || *t > END + 1e-14)
        || s.time.iter().any(|t| !t.is_finite() || *t < 0.)
        || s.time.windows(2).any(|w| w[1] <= w[0])
        || s.channels
            .values()
            .any(|v| v.len() != s.time.len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err("incomplete or nonfinite all70 original IDEL history coverage".into());
    }
    Ok(())
}

fn reference(bytes: &[u8], expected_hash: &str, minimum_end: f64) -> Result<Series, String> {
    if format!("{:x}", Sha256::digest(bytes)) != expected_hash {
        return Err("changed admitted original-physical IDEL reference".into());
    }
    let golden: Golden =
        serde_json::from_reader(BufReader::new(flate2::read::GzDecoder::new(bytes)))
            .map_err(|e| e.to_string())?;
    let m = &golden.meta;
    if golden.case != CASE
        || golden.schema != "opencourant-golden-v1"
        || m["normal_termination"] != true
        || m["engine_commit"] != PIN
        || m["exe_sha256"]["engine"] != ENGINE
        || m["deck_sha256"]["starter"] != STARTER
        || m["engine_decks"] != serde_json::json!(["IDEL8_0001.rad"])
        || !m["decimation"].is_null()
    {
        return Err("changed original IDEL source identity, scope or termination".into());
    }
    let series = Series {
        time: golden.time,
        channels: golden
            .channels
            .into_iter()
            .filter(|(k, _)| !matches!(k.as_str(), "TIME STEP" | "TIMESTEP"))
            .map(|(k, c)| (k, c.values))
            .collect(),
    };
    // Normal termination proves END; TH records the final pre-END force epoch.
    // Hashes bind the separately admitted output-cadence and precision proofs.
    validate(&series, minimum_end)?;
    Ok(series)
}
fn references() -> Result<[Series; 2], String> {
    Ok([
        reference(REFERENCES[0], REFERENCE_HASHES[0], END - 1e-6)?,
        reference(REFERENCES[1], REFERENCE_HASHES[1], END - 1e-6)?,
    ])
}

fn value(time: &[f64], values: &[f64], lo: usize, t: f64) -> f64 {
    if lo + 1 == time.len() {
        values[lo]
    } else {
        values[lo] + (t - time[lo]) / (time[lo + 1] - time[lo]) * (values[lo + 1] - values[lo])
    }
}

// Exact squared piecewise-linear integral, merging every original knot in O(n+m).
fn budget(a: &Series, av: &[f64], b: &Series, bv: &[f64], relative: f64) -> f64 {
    let end = a.time[a.time.len() - 1].min(b.time[b.time.len() - 1]);
    let (mut i, mut j, mut t) = (0, 0, 0.);
    let (mut error, mut norm) = (0., 0.);
    while t < end {
        let next = a
            .time
            .get(i + 1)
            .copied()
            .unwrap_or(end)
            .min(b.time.get(j + 1).copied().unwrap_or(end))
            .min(end);
        let r = [value(&b.time, bv, j, t), value(&b.time, bv, j, next)];
        let d = [
            value(&a.time, av, i, t) - r[0],
            value(&a.time, av, i, next) - r[1],
        ];
        let h = (next - t) / 3.;
        error += h * (d[0] * d[0] + d[0] * d[1] + d[1] * d[1]);
        norm += h * (r[0] * r[0] + r[0] * r[1] + r[1] * r[1]);
        t = next;
        while i + 1 < a.time.len() && a.time[i + 1] <= t {
            i += 1;
        }
        while j + 1 < b.time.len() && b.time[j + 1] <= t {
            j += 1;
        }
    }
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
struct Audit {
    accounted: f64,
    raw: f64,
    local_kinetic: f64,
    cumulative_kinetic: f64,
}
fn solve(
    level: usize,
    dt: f64,
    original_controls: bool,
    directory: Option<&PathBuf>,
) -> Result<(Series, Audit), String> {
    let mut state = if original_controls {
        native::State::original()?
    } else {
        native::State::refined()?
    };
    let mut reporting = history::Ledger::new();
    let mut accounting = work::Ledger::default();
    let mut series = Series {
        time: Vec::new(),
        channels: names().into_iter().map(|k| (k, Vec::new())).collect(),
    };
    let mut audit = Audit::default();
    let mut minima = [f64::INFINITY; 3];
    let mut export = directory
        .map(|d| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(d.join(format!("native_level_{level}.jsonl")))
                .map(BufWriter::new)
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    loop {
        if state.cycle >= MAX_NATIVE_CYCLES {
            return Err("original IDEL native cycle limit".into());
        }
        let terminal = state.time >= END;
        let step = state
            .evaluate(if terminal {
                dt
            } else {
                dt.min(END - state.time)
            })
            .map_err(|e| {
                format!(
                    "IDEL level{level}, cycle{}, time{}: {e}",
                    state.cycle, state.time
                )
            })?;
        let report = history::observe(&state, &step, &reporting)?;
        if report.channels.keys().ne(series.channels.keys()) {
            return Err("missing original IDEL physical history".into());
        }
        let sample = accounting.observe(&state, &step, report.ledger.friction_work)?;
        audit.accounted = audit
            .accounted
            .max(sample.relative_fully_accounted_total_balance);
        audit.raw = audit.raw.max(sample.relative_raw_total_balance);
        audit.local_kinetic = audit
            .local_kinetic
            .max(sample.kinetic_terms.local.identity.abs());
        audit.cumulative_kinetic = audit
            .cumulative_kinetic
            .max(sample.kinetic_terms.total.identity.abs());
        for (minimum, bound) in minima.iter_mut().zip([
            step.controller.shell_dt,
            step.controller.nodal_dt,
            step.controller.contact_kinematic_dt,
        ]) {
            *minimum = minimum.min(bound);
        }
        series.time.push(state.time);
        for (k, v) in &mut series.channels {
            v.push(report.channels[k]);
        }
        if let Some(file) = export.as_mut() {
            serde_json::to_writer(
                &mut *file,
                &serde_json::json!({
                    "cycle":state.cycle,"time":state.time,"timestep":step.dt,
                    "original_histories":report.channels,"work":sample
                }),
            )
            .map_err(|e| e.to_string())?;
            file.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        if terminal {
            break;
        }
        reporting = report.ledger;
        state.commit(step);
    }
    if let Some(file) = export.as_mut() {
        file.flush().map_err(|e| e.to_string())?;
    }
    validate(&series, END - 1e-14)?;
    if let Some(d) = directory {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(d.join(format!("native_level_{level}_summary.json")))
            .map_err(|e| e.to_string())?;
        serde_json::to_writer_pretty(
            file,
            &serde_json::json!({
                "case":CASE,"time":state.time,"steps":state.cycle,"samples":series.time.len(),
                "physical_histories":70,"maximum_dt":dt,"work_audit":audit,
            "original_controls":original_controls,"cst_target":if original_controls {1e-6}else{1e-12},"contact_del_floor":1e-10,
                "controller_admitted_without_floor_activation":true,
                "minimum_shell_nodal_contact_bounds":minima
            }),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((series, audit))
}

fn compare(
    natives: &[Series; 2],
    refs: &[Series; 2],
    audits: &[Audit; 2],
) -> Result<QaResult, String> {
    for s in natives {
        validate(s, END - 1e-14)?;
    }
    for s in refs {
        validate(s, END - 1e-6)?;
    }
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .input_checksum(STARTER).reference(CASE)
        .reference_checksum(format!("{ORIGINAL_HASH}:{}:{}", REFERENCE_HASHES[0], REFERENCE_HASHES[1]))
        .dimension("450 original nodes, 358 shells, 24 rigid bricks, two TYPE7 interfaces, END0.05")
        .formulation("LAW2 NPT3, IHBE2, IDRIL0, original rigid inertia; original adaptive controls and admitted CST1e-12/DEL1e-10 refinement; independent discrete work")
        .tolerance("all70: source/parity1%, native0.1%, absolute RMS1e-8; accounted work1e-6; kinetic local1e-10/cumulative1e-9");
    for k in refs[0].channels.keys() {
        for (label, value) in [
            (
                format!("source_convergence:{k}"),
                budget(
                    &refs[0],
                    &refs[0].channels[k],
                    &refs[1],
                    &refs[1].channels[k],
                    0.01,
                ),
            ),
            (
                format!("native_convergence:{k}"),
                budget(
                    &natives[0],
                    &natives[0].channels[k],
                    &natives[1],
                    &natives[1].channels[k],
                    0.001,
                ),
            ),
        ] {
            result = result.metric(&label, value).maximum(label, 1.);
        }
        for (i, n) in natives.iter().enumerate() {
            for (j, r) in refs.iter().enumerate() {
                let label = format!("parity:{i}:{j}:{k}");
                result = result
                    .metric(&label, budget(n, &n.channels[k], r, &r.channels[k], 0.01))
                    .maximum(label, 1.);
            }
        }
    }
    for (i, a) in audits.iter().enumerate() {
        result = result.metric(format!("raw_physical_work_residual:{i}"), a.raw);
        for (name, v, limit) in [
            ("accounted_work", a.accounted, 1e-6),
            ("kinetic_local", a.local_kinetic, 1e-10),
            ("kinetic_cumulative", a.cumulative_kinetic, 1e-9),
        ] {
            let label = format!("{name}:{i}");
            result = result.metric(&label, v).maximum(label, limit);
        }
    }
    result = result.physical_residual(audits.iter().map(|a| a.raw).fold(0_f64, f64::max));
    if result.thresholds.iter().any(|(k, t)| {
        result
            .metrics
            .get(k)
            .is_none_or(|v| !v.is_finite() || *v > *t)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn original_metrics(
    mut result: QaResult,
    native: &Series,
    source: &Series,
    audit: Audit,
) -> Result<QaResult, String> {
    validate(native, END - 1e-14)?;
    validate(source, END - 1e-4)?;
    for (k, v) in &source.channels {
        let label = format!("original_controls_parity:{k}");
        result = result
            .metric(&label, budget(native, &native.channels[k], source, v, 0.01))
            .maximum(label, 1.);
    }
    for (name, v, limit) in [
        ("accounted_work", audit.accounted, 1e-6),
        ("kinetic_local", audit.local_kinetic, 1e-10),
        ("kinetic_cumulative", audit.cumulative_kinetic, 1e-9),
    ] {
        let label = format!("original_controls_{name}");
        result = result.metric(&label, v).maximum(label, limit);
    }
    let peak = result
        .metrics
        .iter()
        .filter(|(k, _)| k.starts_with("raw_physical_work_residual:"))
        .map(|(_, v)| *v)
        .fold(audit.raw, f64::max);
    result = result
        .metric("original_controls_raw_physical_work_residual", audit.raw)
        .physical_residual(peak);
    if result.thresholds.iter().any(|(k, t)| {
        result
            .metrics
            .get(k)
            .is_none_or(|v| !v.is_finite() || *v > *t)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let original_reference = reference(ORIGINAL_REFERENCE, ORIGINAL_HASH, END - 1e-4)?;
    let refs = references()?;
    let directory = std::env::var_os("MINIQA_IDEL_ARTIFACT_DIR").map(PathBuf::from);
    if let Some(d) = &directory {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    eprintln!("IDEL original controls: full adaptive END={END}");
    let (original_native, original_audit) = solve(0, 1e-4, true, directory.as_ref())?;
    let mut natives = Vec::new();
    let mut audits = Vec::new();
    for (i, dt) in STEPS.into_iter().enumerate() {
        eprintln!("IDEL fresh level {i}: maximum_dt={dt}, END={END}");
        let (series, audit) = solve(i + 1, dt, false, directory.as_ref())?;
        natives.push(series);
        audits.push(audit);
    }
    let result = compare(
        &natives
            .try_into()
            .map_err(|_| "missing native IDEL level")?,
        &refs,
        &audits.try_into().map_err(|_| "missing IDEL work audit")?,
    )?;
    original_metrics(
        result,
        &original_native,
        &original_reference,
        original_audit,
    )
}

/// Executes both live full-model solves and emits the mandatory QA result.
pub(crate) fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    println!(
        "QA_RESULT: {}",
        serde_json::to_string(&result).expect("finite QA result")
    );
    if passed {
        println!("SUCCESS: original IDEL histories, temporal parity and independent discrete work");
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matching() -> [Series; 2] {
        let s = Series {
            time: vec![0., END],
            channels: names().into_iter().map(|k| (k, vec![0., 0.])).collect(),
        };
        [s.clone(), s]
    }
    #[test]
    fn all_histories_four_cross_comparisons_and_work_are_required() {
        let refs = matching();
        let mut native = matching();
        let mut audits = [Audit::default(); 2];
        let result = compare(&native, &refs, &audits).unwrap();
        assert_eq!(result.thresholds.len(), 426);
        assert_eq!(result.status, QaStatus::Passed);
        native[0].channels.get_mut("Y-MOMENTUM").unwrap()[1] = 1.;
        let changed = compare(&native, &refs, &audits).unwrap();
        assert_eq!(changed.status, QaStatus::Failed);
        for key in [
            "native_convergence:Y-MOMENTUM",
            "parity:0:0:Y-MOMENTUM",
            "parity:0:1:Y-MOMENTUM",
        ] {
            assert!(changed.metrics[key] > 1.);
        }
        let mut changed_refs = matching();
        changed_refs[1].channels.get_mut("Y-MOMENTUM").unwrap()[1] = 1.;
        let changed = compare(&matching(), &changed_refs, &audits).unwrap();
        for key in [
            "source_convergence:Y-MOMENTUM",
            "parity:0:1:Y-MOMENTUM",
            "parity:1:1:Y-MOMENTUM",
        ] {
            assert!(changed.metrics[key] > 1.);
        }
        native = matching();
        native[0].channels.remove("Y-MOMENTUM");
        assert!(compare(&native, &refs, &audits).is_err());
        native = matching();
        native[0].time[1] = END / 2.;
        assert!(compare(&native, &refs, &audits).is_err());
        native = matching();
        audits[1].accounted = 2e-6;
        assert_eq!(
            compare(&native, &refs, &audits).unwrap().status,
            QaStatus::Failed
        );
    }
    #[test]
    fn exact_union_integral_retains_linear_cross_terms() {
        let a = Series {
            time: vec![0., 0.5, 1.],
            channels: BTreeMap::new(),
        };
        let b = Series {
            time: vec![0., 1.],
            channels: BTreeMap::new(),
        };
        let actual = budget(&a, &[1., 0., -1.], &b, &[0., 0.], 0.01);
        assert!((actual * 1e-8 - 1_f64 / 3_f64.sqrt()).abs() < 1e-15);
    }
    #[test]
    fn original_controller_trajectory_is_required_in_addition_to_refinement() {
        let refs = matching();
        let native = matching();
        let audits = [Audit::default(); 2];
        let base = compare(&native, &refs, &audits).unwrap();
        let result = original_metrics(base, &native[0], &refs[0], Audit::default()).unwrap();
        assert_eq!(result.thresholds.len(), 499);
        assert_eq!(result.status, QaStatus::Passed);
        let mut original = native[0].clone();
        original.channels.get_mut("Y-MOMENTUM").unwrap()[1] = 1.;
        let base = compare(&native, &refs, &audits).unwrap();
        let result = original_metrics(base, &original, &refs[0], Audit::default()).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.metrics["original_controls_parity:Y-MOMENTUM"] > 1.);
    }
}
