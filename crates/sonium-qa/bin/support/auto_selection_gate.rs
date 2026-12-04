//! Requires complete fresh coupled solves and all original physical histories.

// Rust guideline compliant 2026-10-09
use super::native;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Write, path::Path, process::ExitCode};

const ID: &str = "fem.opencourant.auto-selection.native-parity.v1";
const CASE: &str = "AMS/auto_element_selection";
const END: f64 = 0.015;
const HISTORIES: usize = 175;
const PIN: &str = "33e685176cccf0c539a3ce07aa2096985a284e2a";
const STARTER: &str = "f4c964496dfc979e779ef8dd82e53d41682e5b30d6e2a4639299941e17ab978c";
const ENGINE: &str = "9f56b5bec59917e6e09a4f1b9a5612385d4a91c1311745f920b5179cbec41b53";
// Original adaptive controls, then finer native caps at the same fixed18.75ns
// AMS target. Dense full-END results at1.25ns/0.625ns miss one native temporal
// budget; halve both caps again while retaining every history and work limit.
const CONTROLS: [(f64, f64, f64); 3] = [
    (1e-4, 3e-7, 1e-4),
    (6.25e-10, 1.875e-8, 1e-6),
    (3.125e-10, 1.875e-8, 1e-6),
];
// The finer solve needs48million drifts; allow rounding at its final clipped step.
const MAX_CYCLES: usize = 64_000_000;
const ORIGINAL: &[u8] = include_bytes!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/original_reference.json.gz"
);
const ORIGINAL_SHA: &str = "7c646e748a6b3a4b719091fd90c68c81f8919117374430b5dce12785e9a221d2";
const OBSERVER: &[u8] = include_bytes!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/initial_runtime_source.json.gz"
);
const OBSERVER_SHA: &str = "d94fa9620fff60fe90325fe3de69ffe4c8d70954e000d8e2b284926ceb7acdbd";
const REFINED: [(&[u8], &str); 2] = [
    (
        include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/source_dense_v2_fine_reference.json.gz"
        ),
        "4b31358090cf2e222fde66b8b698a997edb30f8e38eabce5de1f39722adfddf0",
    ),
    (
        include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/source_dense_v3_fine_reference.json.gz"
        ),
        "52c5c245b876e063ad33c2400ddac2e929b1ffea6b51333ff862830f507a74bf",
    ),
];

#[derive(Debug, Clone, PartialEq)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn decode(bytes: &[u8], expected: &str) -> Result<Value, String> {
    if format!("{:x}", Sha256::digest(bytes)) != expected {
        return Err("changed admitted original-physical auto-selection evidence".into());
    }
    serde_json::from_reader(flate2::read::GzDecoder::new(bytes)).map_err(|e| e.to_string())
}

fn canonical(doc: &Value) -> Result<Series, String> {
    let time: Vec<f64> = serde_json::from_value(doc["time"].clone()).map_err(|e| e.to_string())?;
    let channels = doc["channels"]
        .as_object()
        .ok_or("missing original histories")?;
    let mut ordinals: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let pairs = channels
        .keys()
        .map(|name| {
            let normalized = name.split_whitespace().collect::<Vec<_>>().join(" ");
            let parsed = normalized.rsplit_once(" var ").and_then(|(base, number)| {
                number.parse::<usize>().ok().map(|n| (base.to_owned(), n))
            });
            (name, normalized, parsed)
        })
        .collect::<Vec<_>>();
    for (_, _, parsed) in &pairs {
        if let Some((base, ordinal)) = parsed {
            ordinals.entry(base.clone()).or_default().push(*ordinal);
        }
    }
    for numbers in ordinals.values_mut() {
        numbers.sort_unstable();
        if numbers.windows(2).any(|w| w[0] == w[1]) {
            return Err("duplicate original legacy history index".into());
        }
    }
    let mut out = BTreeMap::new();
    for (raw, mut name, parsed) in pairs {
        if let Some((base, ordinal)) = parsed {
            let numbers = &ordinals[&base];
            name = if numbers.len() > 1 {
                format!(
                    "{base} ~{}",
                    numbers.binary_search(&ordinal).expect("collected ordinal") + 1
                )
            } else {
                base
            };
        }
        if name == "TIME STEP" {
            continue;
        }
        let data = &channels[raw];
        let values: Vec<f64> = serde_json::from_value(if data.is_array() {
            data.clone()
        } else {
            data["values"].clone()
        })
        .map_err(|e| e.to_string())?;
        if out.insert(name, values).is_some() {
            return Err("duplicate canonical physical history".into());
        }
    }
    Ok(Series {
        time,
        channels: out,
    })
}

fn validate(series: &Series, names: &Series, minimum_end: f64) -> Result<(), String> {
    if series.channels.len() != HISTORIES
        || !series.channels.keys().eq(names.channels.keys())
        || series.time.len() < 2
        || series.time.first() != Some(&0.)
        || series
            .time
            .last()
            .is_none_or(|t| *t < minimum_end || *t > END)
        || series.time.iter().any(|t| !t.is_finite())
        || series.time.windows(2).any(|w| w[1] <= w[0])
        || series
            .channels
            .values()
            .any(|v| v.len() != series.time.len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err("incomplete full-duration all175 auto-selection histories".into());
    }
    Ok(())
}

fn references() -> Result<[Series; 3], String> {
    let original_doc = decode(ORIGINAL, ORIGINAL_SHA)?;
    let original = canonical(&original_doc)?;
    let observer = decode(OBSERVER, OBSERVER_SHA)?;
    let observed = &observer["history"];
    if canonical(observed)? != original
        || observed["meta"]["normal_termination"] != true
        || observed["meta"]["deck_sha256"]
            != serde_json::json!({"starter": STARTER, "engine": ENGINE})
    {
        return Err("original complete observer no longer preserves every baseline value".into());
    }
    let docs = [
        original_doc,
        decode(REFINED[0].0, REFINED[0].1)?,
        decode(REFINED[1].0, REFINED[1].1)?,
    ];
    let mut result = Vec::new();
    for (i, doc) in docs.into_iter().enumerate() {
        let meta = &doc["meta"];
        if doc["case"] != CASE
            || meta["engine_commit"] != PIN
            || meta["deck_sha256"]["starter"] != STARTER
            || meta["np"] != 1
            || meta["threads"] != 1
            || !meta["decimation"].is_null()
            || (i > 0 && meta["normal_termination"] != true)
        {
            return Err("changed source physical scope, provenance or termination".into());
        }
        let series = canonical(&doc)?;
        validate(&series, &original, if i == 0 { 0.0149 } else { 0.01499 })?;
        result.push(series);
    }
    result
        .try_into()
        .map_err(|_| "three source histories required".into())
}

fn value(s: &Series, values: &[f64], i: usize, t: f64) -> f64 {
    if i + 1 == s.time.len() {
        values[i]
    } else {
        values[i] + (t - s.time[i]) / (s.time[i + 1] - s.time[i]) * (values[i + 1] - values[i])
    }
}

// Merge all knots and exactly integrate squared piecewise-linear differences.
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
        let r = [value(b, bv, j, t), value(b, bv, j, next)];
        let d = [value(a, av, i, t) - r[0], value(a, av, i, next) - r[1]];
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

fn solve(level: usize, directory: Option<&Path>) -> Result<(Series, native::work::Audit), String> {
    let (cap, target, interval) = CONTROLS[level];
    let state = native::State::original()?;
    state.run_trajectory(|mut state| {
    let mut ledger = native::history::Ledger::original(&state);
    let mut accounting = native::work::Ledger::default();
    let mut series = Series {
        time: Vec::new(),
        channels: BTreeMap::new(),
    };
    let mut writer = directory
        .map(|d| {
            std::fs::File::create(d.join(format!("native_level_{level}.jsonl")))
                .map(std::io::BufWriter::new)
        })
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut next = 0.;
    let mut active_caps = 0;
    loop {
        if state.cycle > MAX_CYCLES {
            return Err("native controller exceeded complete-case cycle bound".into());
        }
        let final_epoch = state.time == END;
        let step = state.evaluate(native::Controls {
            maximum_dt: if final_epoch {
                cap
            } else {
                cap.min(END - state.time)
            },
            target,
            factor: 0.7,
        })?;
        let work = accounting.observe(&state, &step)?;
        if state.time >= next || final_epoch {
            let report = native::history::observe(&state, &step, &ledger)?;
            series.time.push(state.time);
            for (name, v) in &report.channels {
                series.channels.entry(name.clone()).or_default().push(*v);
            }
            if let Some(w) = &mut writer {
                serde_json::to_writer(&mut *w, &serde_json::json!({"time":state.time,"cycle":state.cycle,
                    "dt":step.dt,"channels":report.channels,"work":work,"final_force_epoch":final_epoch,
                    "contact_pairs":step.contact_pairs,"spring_force":step.spring_force,
                    "spring_displacement":step.spring_displacement,"spring_active":step.spring_active}))
                    .map_err(|e| e.to_string())?;
                writeln!(w)
                    .and_then(|()| w.flush())
                    .map_err(|e| e.to_string())?;
            }
            next += interval;
            ledger = report.ledger;
        } else {
            ledger = native::history::advance_ledger(&state, &step, &ledger)?;
        }
        if final_epoch {
            break;
        }
        active_caps += usize::from(step.dt == cap);
        state.commit(step);
    }
    let audit = accounting.audit();
    if state.time != END
        || audit.epochs != state.cycle + 1
        || audit.peak_external <= 0.
        || (level > 0 && active_caps < state.cycle - 1)
    {
        return Err("incomplete force/work coverage or inactive refinement cap".into());
    }
    if let Some(d) = directory {
        let summary = serde_json::json!({"time":state.time,"steps":state.cycle,"force_epochs":audit.epochs,
            "maximum_dt":cap,"target":target,"active_cap_steps":active_caps,"work":audit});
        std::fs::write(
            d.join(format!("native_level_{level}_summary.json")),
            serde_json::to_vec_pretty(&summary).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((series, audit))
    })
}

fn compare(
    natives: &[Series; 3],
    refs: &[Series; 3],
    audits: &[native::work::Audit; 3],
) -> Result<QaResult, String> {
    for s in natives {
        validate(s, &refs[0], END)?;
    }
    for (i, s) in refs.iter().enumerate() {
        validate(s, &refs[0], if i == 0 { 0.0149 } else { 0.01499 })?;
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .input_checksum(format!("{STARTER}:{ENGINE}")).reference(CASE)
        .reference_checksum(format!("{ORIGINAL_SHA}:{}:{}",REFINED[0].1,REFINED[1].1))
        .dimension("786 declared nodes,322 QEPH shells,7 springs,14 TYPE2 secondaries,384 TYPE7 secondaries,2 grips,END0.015")
        .formulation("Virgin complete native dynamics;selected rotational AMS;all175 physical histories;every-force-epoch independent work including END")
        .tolerance("cross/source1%;native temporal0.1%;absolute RMS1e-8;field work1e-4;local kinetic1e-10;cumulative kinetic1e-9");
    for name in refs[0].channels.keys() {
        let mut comparisons = vec![
            ("original_controls".to_owned(), &natives[0], &refs[0], 0.01),
            ("source_convergence".to_owned(), &refs[1], &refs[2], 0.01),
            (
                "native_convergence".to_owned(),
                &natives[1],
                &natives[2],
                0.001,
            ),
        ];
        for i in 0..2 {
            for j in 0..2 {
                comparisons.push((
                    format!("parity:{i}:{j}"),
                    &natives[i + 1],
                    &refs[j + 1],
                    0.01,
                ));
            }
        }
        for (prefix, a, b, tolerance) in comparisons {
            let label = format!("{prefix}:{name}");
            result = result
                .metric(
                    &label,
                    budget(a, &a.channels[name], b, &b.channels[name], tolerance),
                )
                .maximum(label, 1.);
        }
    }
    for (i, audit) in audits.iter().enumerate() {
        if !audit.peak_external.is_finite() || audit.peak_external <= 0. || audit.epochs < 2 {
            return Err("missing independent physical work".into());
        }
        for (name, v, limit) in [
            ("field_work", audit.field_work, 1e-4),
            ("local_kinetic", audit.local_kinetic, 1e-10),
            ("cumulative_kinetic", audit.cumulative_kinetic, 1e-9),
        ] {
            if !v.is_finite() || v < 0. {
                return Err("invalid independent physical work".into());
            }
            let label = format!("{name}:{i}");
            result = result.metric(&label, v).maximum(label, limit);
        }
    }
    result = result.physical_residual(audits.iter().map(|a| a.field_work).fold(0., f64::max));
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
    let refs = references()?;
    let directory =
        std::env::var_os("MINIQA_AUTO_SELECTION_ARTIFACT_DIR").map(std::path::PathBuf::from);
    if let Some(d) = &directory {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    // Each level starts from its own original model. Run independent complete
    // trajectories concurrently, retaining their order for every cross check.
    let solved = std::thread::scope(|scope| {
        let handles = (0..3)
            .map(|level| {
                let directory = directory.as_deref();
                scope.spawn(move || {
                    eprintln!("auto-selection fresh complete native level{level},END={END}");
                    solve(level, directory)
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| "auto-selection trajectory panicked; stopping gate".to_owned())?
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    let (natives, audits): (Vec<_>, Vec<_>) = solved.into_iter().unzip();
    compare(
        &natives
            .try_into()
            .map_err(|_| "three native trajectories required")?,
        &refs,
        &audits
            .try_into()
            .map_err(|_| "three work audits required")?,
    )
}

/// Runs fresh complete trajectories and emits the QA result.
pub(crate) fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    println!(
        "QA_RESULT: {}",
        serde_json::to_string(&result).expect("finite QA result")
    );
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matching() -> ([Series; 3], [native::work::Audit; 3]) {
        let refs = references().unwrap();
        let zero = Series {
            time: vec![0., END],
            channels: refs[0]
                .channels
                .keys()
                .map(|k| (k.clone(), vec![0., 0.]))
                .collect(),
        };
        (
            [zero.clone(), zero.clone(), zero],
            [native::work::Audit {
                epochs: 2,
                peak_external: 1.,
                field_work: 0.,
                local_kinetic: 0.,
                cumulative_kinetic: 0.,
            }; 3],
        )
    }
    #[test]
    fn admitted_source_convergence_retains_every_original_history() {
        let refs = references().unwrap();
        for name in refs[0].channels.keys() {
            assert!(
                budget(
                    &refs[1],
                    &refs[1].channels[name],
                    &refs[2],
                    &refs[2].channels[name],
                    0.01
                ) <= 1.,
                "{name}"
            );
        }
    }
    #[test]
    fn every_history_cross_and_independent_work_budget_is_required() {
        let (series, audits) = matching();
        let baseline = compare(&series, &series, &audits).unwrap();
        assert_eq!(baseline.status, QaStatus::Passed);
        assert_eq!(baseline.thresholds.len(), 1234);
        for level in 0..3 {
            let mut changed = series.clone();
            changed[level].channels.get_mut("Y-MOMENTUM").unwrap()[1] = 1.;
            assert_eq!(
                compare(&changed, &series, &audits).unwrap().status,
                QaStatus::Failed
            );
        }
        let mut changed = audits;
        changed[2].field_work = 2e-4;
        assert_eq!(
            compare(&series, &series, &changed).unwrap().status,
            QaStatus::Failed
        );
        changed = audits;
        changed[1].local_kinetic = 2e-10;
        assert_eq!(
            compare(&series, &series, &changed).unwrap().status,
            QaStatus::Failed
        );
        changed = audits;
        changed[0].cumulative_kinetic = 2e-9;
        assert_eq!(
            compare(&series, &series, &changed).unwrap().status,
            QaStatus::Failed
        );
    }
    #[test]
    fn missing_histories_truncated_end_and_invalid_work_cannot_pass() {
        let (series, audits) = matching();
        let mut changed = series.clone();
        changed[1].channels.remove("Y-MOMENTUM");
        assert!(compare(&changed, &series, &audits).is_err());
        changed = series.clone();
        changed[2].time[1] = END / 2.;
        assert!(compare(&changed, &series, &audits).is_err());
        let mut work = audits;
        work[0].field_work = f64::NAN;
        assert!(compare(&series, &series, &work).is_err());
    }

    #[test]
    fn native_temporal_tolerance_stays_ten_times_tighter_than_source_and_cross() {
        let (mut series, audits) = matching();
        for s in &mut series {
            s.channels.get_mut("Y-MOMENTUM").unwrap().fill(1.);
        }
        let mut changed = series.clone();
        changed[1].channels.get_mut("Y-MOMENTUM").unwrap()[1] += 0.005;
        let result = compare(&changed, &series, &audits).unwrap();
        assert!(result.metrics["native_convergence:Y-MOMENTUM"] > 1.);
        assert!(result.metrics["parity:0:0:Y-MOMENTUM"] < 1.);
        assert_eq!(result.status, QaStatus::Failed);
        let source = compare(&series, &changed, &audits).unwrap();
        assert!(source.metrics["source_convergence:Y-MOMENTUM"] < 1.);
        assert_eq!(source.status, QaStatus::Passed);
    }
}
