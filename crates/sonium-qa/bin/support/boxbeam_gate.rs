//! Fresh complete BOXBEAM histories, temporal refinement, and independent work.

// Rust guideline compliant 2026-10-09
use super::{trajectory, work_audit};
use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Write, path::Path, process::ExitCode};

const ID: &str = "fem.opencourant.boxbeam.native-parity.v1";
const CASE: &str = "AMS/boxbeam";
const END: f64 = 8.01;
const STARTER: &str = "57d9e040f0175d81fac6d80493ac8f2d53c09fd71854af3acae6654ef98e5d41";
const ENGINE: &str = "4f0ef423a35af5e020069dda9ce379347806906488c97f25d510dba916c0b06f";
const PIN: &str = "33e685176cccf0c539a3ce07aa2096985a284e2a";
const SOURCE_ENGINE: &str = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df";
// Keep the admitted source pair and its coarse AMS target. The previous native
// pair exceeds the strict reported-energy-balance budget in its live prefix;
// refine its drift caps eightfold, still halving only the cap between levels.
const SOURCE_CAPS: [f64; 2] = [1.46484375e-6, 7.32421875e-7];
const NATIVE_CAPS: [f64; 2] = [1.8310546875e-7, 9.1552734375e-8];
const SOURCE_DECKS: [&str; 2] = [
    "a982d7eab30bfcc0a07649eadf09e714695e603bab49a21f3ba72a1a83fca1cd",
    "cb3a5ca1ac2f6199d63b12814e562e502e182808f7ee986fea6f5fb55ba4957b",
];
const SOURCE: [(&[u8], &str); 2] = [
    (
        include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/scale_0p00000146484375_reference.json.gz"
        ),
        "24493588f5576f3067ce79d1e273ee4f070324fe131568399653e9c03ae9afc1",
    ),
    (
        include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/scale_0p000000732421875_reference.json.gz"
        ),
        "f157493a5ff0341bb868ef996c03091197a3a3a9828c4e56f8774f83e4ae31b6",
    ),
];

#[derive(Debug, Clone)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn validate(series: &Series, names: &Series) -> Result<(), String> {
    if series.channels.len() != 37
        || !series.channels.keys().eq(names.channels.keys())
        || series.time.len() != 801
        || series.time.first() != Some(&0.)
        || series.time.last().is_none_or(|v| *v < 8. || *v > END)
        || series.time.iter().any(|v| !v.is_finite())
        || series.time.windows(2).any(|w| w[1] <= w[0])
        || series
            .channels
            .values()
            .any(|v| v.len() != 801 || v.iter().any(|x| !x.is_finite()))
    {
        return Err(
            "all37 original BOXBEAM histories and801 distinct actual epochs required".into(),
        );
    }
    Ok(())
}

fn references() -> Result<[Series; 2], String> {
    let mut references = Vec::new();
    for (i, (bytes, digest)) in SOURCE.iter().enumerate() {
        if format!("{:x}", Sha256::digest(bytes)) != *digest {
            return Err("changed admitted original BOXBEAM source history".into());
        }
        let doc: Value = serde_json::from_reader(flate2::read::GzDecoder::new(*bytes))
            .map_err(|e| e.to_string())?;
        let meta = &doc["meta"];
        if doc["case"] != CASE
            || meta["engine_commit"] != PIN
            || meta["normal_termination"] != true
            || meta["np"] != 1
            || meta["threads"] != 1
            || !meta["decimation"].is_null()
            || meta["exe_sha256"]["engine"] != SOURCE_ENGINE
            || meta["deck_sha256"]
                != serde_json::json!({"starter":STARTER,"engine":SOURCE_DECKS[i]})
        {
            return Err(
                "original source physical inputs,executable and full completion required".into(),
            );
        }
        let mut channels = BTreeMap::new();
        for (name, channel) in doc["channels"]
            .as_object()
            .ok_or("missing source channels")?
        {
            if name == "TIME STEP" {
                continue;
            }
            let values: Vec<f64> =
                serde_json::from_value(channel["values"].clone()).map_err(|e| e.to_string())?;
            channels.insert(name.clone(), values);
        }
        let series = Series {
            time: serde_json::from_value(doc["time"].clone()).map_err(|e| e.to_string())?,
            channels,
        };
        validate(&series, references.first().unwrap_or(&series))?;
        references.push(series);
    }
    references
        .try_into()
        .map_err(|_| "both original source refinements required".into())
}

struct HistoryWriter {
    bytes: Vec<u8>,
    file: Option<std::io::BufWriter<std::fs::File>>,
}

impl Write for HistoryWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if let Some(file) = &mut self.file {
            file.write_all(bytes)?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        Ok(())
    }
}

fn checked_trajectory(
    controls: &trajectory::Controls,
    writer: &mut (dyn Write + Send),
) -> Result<(Value, work_audit::Audit), String> {
    // Keep the small mass solves on one worker for the whole trajectory,
    // avoiding a dispatch from the caller at every parallel solver operation.
    // Separate trajectories own separate pools and retain one-worker reductions.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| trajectory::run_checked(controls, writer))
}

fn solve(level: usize, directory: Option<&Path>) -> Result<(Series, work_audit::Audit), String> {
    let file = directory
        .map(|d| {
            std::fs::File::create_new(d.join(format!("native_{level}.jsonl")))
                .map(std::io::BufWriter::new)
        })
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut writer = HistoryWriter {
        bytes: Vec::new(),
        file,
    };
    let (summary, audit) = checked_trajectory(
        &trajectory::Controls {
            end: END,
            dt: NATIVE_CAPS[level],
            target: SOURCE_CAPS[0],
            work: true,
        },
        &mut writer,
    )?;
    let mut series = Series {
        time: Vec::new(),
        channels: BTreeMap::new(),
    };
    for line in writer
        .bytes
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
    {
        let row: Value = serde_json::from_slice(line).map_err(|e| e.to_string())?;
        series.time.push(
            row["time"]
                .as_f64()
                .ok_or("missing native observation epoch")?,
        );
        let channels = row["original_histories"]
            .as_object()
            .ok_or("missing original native histories")?;
        if channels.len() != 37 {
            return Err("every original native physical history required".into());
        }
        for (name, value) in channels {
            series
                .channels
                .entry(name.clone())
                .or_default()
                .push(value.as_f64().ok_or("nonnumeric native history")?);
        }
    }
    if let Some(d) = directory {
        std::fs::write(
            d.join(format!("native_{level}_summary.json")),
            serde_json::to_vec_pretty(&summary).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((series, audit))
}

fn history_checks(natives: &[Series; 2], refs: &[Series; 2]) -> Result<QaResult, String> {
    for series in natives.iter().chain(refs) {
        validate(series, &refs[0])?;
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference(CASE).input_checksum(format!("{STARTER}:{ENGINE}"))
        .reference_checksum(format!("{}:{}",SOURCE[0].1,SOURCE[1].1))
        .dimension("979 nodes,897 original LAW2 shells,both TYPE7 groups,END8.01")
        .formulation("Fresh original-input dynamics,selected AMS,all37 histories,every-drift independent accounted work")
        .tolerance("source/cross1%;native temporal0.1%;absolute RMS1e-8;accounted work1e-6 with explicit signed operator defects");
    for name in refs[0].channels.keys() {
        let mut checks = vec![
            ("source_convergence".to_owned(), &refs[0], &refs[1], 0.01),
            (
                "native_convergence".to_owned(),
                &natives[0],
                &natives[1],
                0.001,
            ),
        ];
        for i in 0..2 {
            for j in 0..2 {
                checks.push((format!("parity:{i}:{j}"), &natives[i], &refs[j], 0.01));
            }
        }
        for (label, a, b, tolerance) in checks {
            let label = format!("{label}:{name}");
            result = result
                .metric(
                    &label,
                    budget(a, &a.channels[name], b, &b.channels[name], tolerance),
                )
                .maximum(label, 1.);
        }
    }
    if result.thresholds.iter().any(|(name, limit)| {
        result
            .metrics
            .get(name)
            .is_none_or(|v| !v.is_finite() || v > limit)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn compare(
    natives: &[Series; 2],
    refs: &[Series; 2],
    audits: &[work_audit::Audit; 2],
) -> Result<QaResult, String> {
    let mut result = history_checks(natives, refs)?;
    for (i, audit) in audits.iter().enumerate() {
        audit.finish(audit.last_cycle, END)?;
        if audit.maximum_executed_dt != NATIVE_CAPS[i]
            || audit.active_cap_steps + 1 < audit.last_cycle
        {
            return Err(
                "native BOXBEAM cap must actively control both independent temporal levels".into(),
            );
        }
        let label = format!("independent_accounted_work:{i}");
        result = result
            .metric(&label, audit.worst_relative_accounted)
            .maximum(label, 1e-6)
            .metric(format!("work_observations:{i}"), audit.observations as f64)
            .metric(format!("native_cap:{i}"), NATIVE_CAPS[i])
            .metric(format!("source_cap:{i}"), SOURCE_CAPS[i])
            .metric("fixed_ams_target", SOURCE_CAPS[0])
            .metric(format!("raw_cross_balance_peak:{i}"), audit.raw_cross_peak)
            .metric(
                format!("raw_centered_balance_peak:{i}"),
                audit.raw_centered_peak,
            );
    }
    result = result.physical_residual(
        audits
            .iter()
            .map(|a| a.worst_relative_accounted)
            .fold(0., f64::max),
    );
    if result.thresholds.iter().any(|(name, limit)| {
        result
            .metrics
            .get(name)
            .is_none_or(|v| !v.is_finite() || v > limit)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let refs = references()?;
    let directory = std::env::var_os("MINIQA_BOXBEAM_ARTIFACT_DIR").map(std::path::PathBuf::from);
    if let Some(d) = &directory {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let solved = std::thread::scope(|scope| {
        let handles = (0..2)
            .map(|level| {
                let directory = directory.as_deref();
                scope.spawn(move || {
                    eprintln!("BOXBEAM fresh native level{level},END={END}");
                    solve(level, directory)
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "BOXBEAM trajectory panicked; stopping gate".to_owned())?
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    let (natives, audits): (Vec<_>, Vec<_>) = solved.into_iter().unzip();
    compare(
        &natives
            .try_into()
            .map_err(|_| "both complete native levels required")?,
        &refs,
        &audits
            .try_into()
            .map_err(|_| "both complete work audits required")?,
    )
}

/// Runs complete original-input trajectories and emits the permanent QA result.
pub(crate) fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    println!(
        "QA_RESULT: {}",
        serde_json::to_string(&result).expect("finite BOXBEAM QA result")
    );
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_worker_contexts_preserve_frozen_checked_history_and_work() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../decks/ams_original/worker_context_startup_reference.json"
        ))
        .unwrap();
        let controls = trajectory::Controls {
            end: fixture["end"].as_f64().unwrap(),
            dt: fixture["dt"].as_f64().unwrap(),
            target: fixture["target"].as_f64().unwrap(),
            work: true,
        };
        let outputs = std::thread::scope(|scope| {
            let handles = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let mut history = Vec::new();
                        let (summary, audit) = checked_trajectory(&controls, &mut history).unwrap();
                        (history, summary, audit)
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (history, summary, audit) in outputs {
            assert_eq!(
                history,
                fixture["history_jsonl"].as_str().unwrap().as_bytes()
            );
            assert_eq!(
                serde_json::to_string_pretty(&summary).unwrap(),
                fixture["summary_json"].as_str().unwrap()
            );
            audit
                .finish(
                    usize::try_from(summary["steps"].as_u64().unwrap()).unwrap(),
                    controls.end,
                )
                .unwrap();
        }
    }

    fn matching() -> [Series; 2] {
        let refs = references().unwrap();
        let zero = Series {
            time: (0..801).map(|i| i as f64 * 0.01).collect(),
            channels: refs[0]
                .channels
                .keys()
                .map(|name| (name.clone(), vec![0.; 801]))
                .collect(),
        };
        [zero.clone(), zero]
    }

    #[test]
    fn admitted_source_pair_retains_all37_original_histories() {
        let refs = references().unwrap();
        for name in refs[0].channels.keys() {
            assert!(
                budget(
                    &refs[0],
                    &refs[0].channels[name],
                    &refs[1],
                    &refs[1].channels[name],
                    0.01
                ) <= 1.,
                "{name}"
            );
        }
    }

    #[test]
    fn all222_history_budgets_remain_strict_and_native_refinement_is_tighter() {
        let mut refs = matching();
        for s in &mut refs {
            s.channels.get_mut("Y-MOMENTUM").unwrap().fill(1.);
        }
        let pass = history_checks(&refs, &refs).unwrap();
        assert_eq!(pass.status, QaStatus::Passed);
        assert_eq!(pass.thresholds.len(), 222);
        let mut native = refs.clone();
        native[0]
            .channels
            .get_mut("Y-MOMENTUM")
            .unwrap()
            .fill(1.004);
        let failed = history_checks(&native, &refs).unwrap();
        assert_eq!(failed.status, QaStatus::Failed);
        assert!(failed.metrics["native_convergence:Y-MOMENTUM"] > 1.);
        assert!(failed.metrics["parity:0:0:Y-MOMENTUM"] < 1.);
        native = refs.clone();
        native[1].channels.get_mut("Y-MOMENTUM").unwrap()[400] = 10.;
        assert_eq!(
            history_checks(&native, &refs).unwrap().status,
            QaStatus::Failed
        );
    }

    #[test]
    fn reported_energy_balance_requires_the_same_strict_native_refinement() {
        let mut refs = matching();
        for series in &mut refs {
            series.channels.get_mut("NO NAME").unwrap().fill(1.);
        }
        let mut native = refs.clone();
        native[0].channels.get_mut("NO NAME").unwrap().fill(1.004);
        let result = history_checks(&native, &refs).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert_eq!(result.thresholds.len(), 222);
        assert!(result.metrics["native_convergence:NO NAME"] > 1.);
        assert!(result.metrics["parity:0:0:NO NAME"] < 1.);
    }

    #[test]
    fn missing_histories_or_work_cannot_be_hidden_by_matching_other_channels() {
        let refs = matching();
        let mut native = refs.clone();
        native[0].channels.remove("Y-MOMENTUM");
        assert!(history_checks(&native, &refs).is_err());
        let mut incomplete = refs.clone();
        incomplete[1].time.pop();
        for values in incomplete[1].channels.values_mut() {
            values.pop();
        }
        assert!(history_checks(&incomplete, &refs).is_err());
        let empty_work = std::array::from_fn(|_| work_audit::Audit::default());
        assert!(compare(&refs, &refs, &empty_work).is_err());
    }
}
