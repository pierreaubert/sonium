//! Full-model gates for the two original ball-impact fixtures.

// Rust guideline compliant 2026-02-21
use super::native::{self, Case, Model, Sample};
use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    process::ExitCode,
};

// Refinements preserve all physical controls and the original END=0.13.
const NATIVE_DT: [f64; 2] = [9.765625e-9, 4.8828125e-9];
const OUTPUT_INTERVAL: f64 = 1e-4;
// Accounted discrete work, not a claim that the source force is conservative.
const ACCOUNTED_WORK_LIMIT: f64 = 1e-6;
const KINETIC_IDENTITY_LIMIT: f64 = 1e-10;
const ENGINE_SHA: &str = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df";

fn identity(case: Case) -> &'static str {
    match case {
        Case::Original => "fem.opencourant.small-boule.native-parity.v1",
        Case::Igsti => "fem.opencourant.small-boule-igsti.native-parity.v1",
        Case::Dtmin => "fem.opencourant.small-boule-dtmin.unqualified",
    }
}

fn count(case: Case) -> usize {
    match case {
        Case::Original => 64,
        Case::Igsti => 76,
        Case::Dtmin => 70,
    }
}

fn starter_checksum(case: Case) -> &'static str {
    match case {
        Case::Original => "f80552da087d5e20c266a0f7b621cb9c81a4be58b58531947ab0d4fc3aada6ee",
        Case::Igsti => "61ede4f4de8896d75dbfba2314c250ca2bf7aaa3846519812032067a314e66e6",
        Case::Dtmin => "fc0c7bfcaa911c523e5d50f6c4f60e9afb9575cc6fc8b01eb74cc2de7ee927a4",
    }
}

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn artifacts(case: Case) -> ([&'static [u8]; 2], &'static str) {
    match case {
        Case::Dtmin => unreachable!("unqualified fixture rejected before reference loading"),
        Case::Original => (
            [
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/small_boule/deep_fine_reference.json.gz"
                ),
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/small_boule/next_fine_reference.json.gz"
                ),
            ],
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/small_boule/gate_reference_pair.json"
            ),
        ),
        Case::Igsti => (
            [
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/further_coarse_reference.json.gz"
                ),
                include_bytes!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/further_fine_source.json.gz"
                ),
            ],
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/gate_reference_pair.json"
            ),
        ),
    }
}

#[derive(Clone, Debug)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn values(value: &Value) -> Result<Vec<f64>, String> {
    value
        .as_array()
        .ok_or("missing numeric array")?
        .iter()
        .map(|x| {
            x.as_f64()
                .filter(|x| x.is_finite())
                .ok_or("nonfinite history value".into())
        })
        .collect()
}

fn validate(series: &Series, case: Case, end: f64) -> Result<(), String> {
    if series.channels.len() != count(case)
        || series.time.len() < 2
        || series.time.first() != Some(&0.)
        || series.time.last().is_none_or(|t| *t < end)
        || !series
            .time
            .iter()
            .all(|t| t.is_finite() && (0. ..=native::END + 1e-14).contains(t))
        || !series.time.windows(2).all(|w| w[1] > w[0])
        || series
            .channels
            .values()
            .any(|v| v.len() != series.time.len() || !v.iter().all(|x| x.is_finite()))
    {
        return Err("incomplete original history coverage or invalid time grid".into());
    }
    Ok(())
}

fn references(case: Case) -> Result<[Series; 2], String> {
    let (bytes, manifest) = artifacts(case);
    let manifest: Value = serde_json::from_str(manifest).map_err(|e| e.to_string())?;
    let expected_starter = starter_checksum(case);
    if manifest["case"] != case.key() {
        return Err("reference manifest case mismatch".into());
    }
    let mut result = Vec::new();
    for (i, bytes) in bytes.into_iter().enumerate() {
        if manifest["references"][i]["sha256"] != checksum(bytes) {
            return Err("reference checksum mismatch".into());
        }
        let mut text = String::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if doc["case"] != case.key()
            || doc["schema"] != "opencourant-golden-v1"
            || doc["meta"]["normal_termination"] != true
            || doc["meta"]["deck_sha256"]["starter"] != expected_starter
            || doc["meta"]["deck_sha256"]["engine"]
                != manifest["references"][i]["engine_deck_sha256"]
            || doc["meta"]["exe_sha256"]["engine"] != ENGINE_SHA
        {
            return Err("reference identity, original deck, engine or termination mismatch".into());
        }
        let mut channels = BTreeMap::new();
        for (name, c) in doc["channels"]
            .as_object()
            .ok_or("missing reference channels")?
        {
            if name != "TIME STEP" {
                channels.insert(name.clone(), values(&c["values"])?);
            }
        }
        let series = Series {
            time: values(&doc["time"])?,
            channels,
        };
        // Engine termination proves END; TH stores the last pre-END sample.
        validate(&series, case, native::END - 1.1 * OUTPUT_INTERVAL)?;
        result.push(series);
    }
    result
        .try_into()
        .map_err(|_| "missing reference level".into())
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> f64 {
    let hi = time.partition_point(|x| *x < t).min(time.len() - 1);
    let lo = hi.saturating_sub(1);
    if lo == hi {
        values[hi]
    } else {
        values[lo] + (t - time[lo]) / (time[hi] - time[lo]) * (values[hi] - values[lo])
    }
}

// Exact integral of squared piecewise-linear histories over all union knots.
fn budget(a: &Series, av: &[f64], b: &Series, bv: &[f64], relative: f64) -> f64 {
    let end = a.time[a.time.len() - 1].min(b.time[b.time.len() - 1]);
    let mut grid: Vec<_> = a
        .time
        .iter()
        .chain(&b.time)
        .copied()
        .filter(|t| *t <= end)
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let (mut error, mut norm) = (0., 0.);
    for w in grid.windows(2) {
        let r = [w[0], w[1]].map(|t| interpolate(&b.time, bv, t));
        let d = [
            interpolate(&a.time, av, w[0]) - r[0],
            interpolate(&a.time, av, w[1]) - r[1],
        ];
        let h = (w[1] - w[0]) / 3.;
        error += h * (d[0] * d[0] + d[0] * d[1] + d[1] * d[1]);
        norm += h * (r[0] * r[0] + r[0] * r[1] + r[1] * r[1]);
    }
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

fn mapped(samples: &[Sample], model: &Model, reference: &Series) -> Result<Series, String> {
    let mut channels = BTreeMap::new();
    for name in reference.channels.keys() {
        channels.insert(
            name.clone(),
            samples
                .iter()
                .map(|s| {
                    s.channel(name, model)
                        .ok_or_else(|| format!("unmapped original history {name}"))
                })
                .collect::<Result<_, _>>()?,
        );
    }
    let result = Series {
        time: samples.iter().map(|s| s.time).collect(),
        channels,
    };
    validate(&result, model.case, native::END - 1e-14)?;
    Ok(result)
}

#[derive(Clone, Copy, Debug)]
struct WorkAudit {
    raw_centered_residual: f64,
    signed_source_defect_peak: f64,
    accounted_residual: f64,
    kinetic_identity: f64,
}

fn work_audit(samples: &[Sample]) -> Result<WorkAudit, String> {
    if samples.len() < 2 {
        return Err("missing native work history".into());
    }
    let scale = samples
        .iter()
        .map(|s| s.wall_loss.abs())
        .fold(0_f64, f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err("missing physical wall transfer scale".into());
    }
    let sum = |a: [f64; 2]| a.iter().sum::<f64>();
    let mut audit = WorkAudit {
        raw_centered_residual: 0.,
        signed_source_defect_peak: 0.,
        accounted_residual: 0.,
        kinetic_identity: 0.,
    };
    for s in samples {
        if s.displacement.len() != 149
            || s.velocity.len() != 149
            || !s
                .displacement
                .iter()
                .flatten()
                .chain(s.velocity.iter().flatten())
                .all(|v| v.is_finite())
        {
            return Err("incomplete or nonfinite original nodal state".into());
        }
        let base = sum(s.internal)
            + sum(s.hourglass_physical_work)
            + s.contact_elastic
            + s.contact_damping
            - s.constraint_reaction_work
            - s.imposed_work;
        // All defects are measured by local force/velocity and constitutive
        // identities, independently of kinetic energy or a global residual.
        let source = s.contact_geometric_work + s.contact_interpolation_work;
        let operators = s.material_frame_work_defect
            + s.material_increment_work_defect
            + s.hourglass_work_defect
            + s.contact_potential_quadrature_work_defect
            + s.contact_force_time_work_defect;
        let raw = base + sum(s.centered_kinetic);
        let accounted = base + sum(s.cross_kinetic) - source - operators;
        let kinetic =
            sum(s.centered_kinetic) - sum(s.cross_kinetic) - sum(s.kinetic_staggering_energy);
        if ![raw, accounted, kinetic, source, operators]
            .iter()
            .all(|x| x.is_finite())
            || s.kinetic_staggering_energy
                .iter()
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("nonfinite work ledger or negative kinetic staggering energy".into());
        }
        audit.raw_centered_residual = audit.raw_centered_residual.max(raw.abs() / scale);
        audit.signed_source_defect_peak = audit.signed_source_defect_peak.max(source.abs() / scale);
        audit.accounted_residual = audit.accounted_residual.max(accounted.abs() / scale);
        audit.kinetic_identity = audit.kinetic_identity.max(kinetic.abs() / scale);
    }
    Ok(audit)
}

fn compare(
    case: Case,
    natives: &[Series; 2],
    refs: &[Series; 2],
    audits: &[WorkAudit; 2],
) -> Result<QaResult, String> {
    for (s, end) in natives.iter().map(|s| (s, native::END - 1e-14)).chain(
        refs.iter()
            .map(|s| (s, native::END - 1.1 * OUTPUT_INTERVAL)),
    ) {
        validate(s, case, end)?;
        if s.channels.keys().ne(refs[0].channels.keys()) {
            return Err("history names mismatch".into());
        }
    }
    let (raw, manifest) = artifacts(case);
    let mut result = QaResult::passed(identity(case)).requested_backend("cpu").actual_backend("cpu")
        .input_checksum(starter_checksum(case))
        .reference(case.key()).reference_checksum(format!("{}:{}:{}",checksum(raw[0]),checksum(raw[1]),checksum(manifest.as_bytes())))
        .dimension("149 original nodes, 113 shells, two TYPE7 interfaces, END=0.13")
        .formulation("BT NPT3 LAW2, original controls; signed source contact defects and numerical work defects reported separately")
        .tolerance("all histories: parity/source convergence 1%; native convergence 0.1%; absolute RMS1e-8; accounted work1e-6; kinetic identity1e-10");
    for (name, rv) in &refs[0].channels {
        for (kind, value) in [
            (
                "source_convergence",
                budget(&refs[0], rv, &refs[1], &refs[1].channels[name], 0.01),
            ),
            (
                "native_convergence",
                budget(
                    &natives[0],
                    &natives[0].channels[name],
                    &natives[1],
                    &natives[1].channels[name],
                    0.001,
                ),
            ),
        ] {
            result = result
                .metric(format!("{kind}:{name}"), value)
                .maximum(format!("{kind}:{name}"), 1.);
        }
        for i in 0..2 {
            for j in 0..2 {
                let key = format!("parity:{i}:{j}:{name}");
                result = result
                    .metric(
                        &key,
                        budget(
                            &natives[i],
                            &natives[i].channels[name],
                            &refs[j],
                            &refs[j].channels[name],
                            0.01,
                        ),
                    )
                    .maximum(key, 1.);
            }
        }
    }
    for (i, a) in audits.iter().enumerate() {
        result = result
            .metric(
                format!("raw_physical_work_residual:{i}"),
                a.raw_centered_residual,
            )
            .metric(
                format!("signed_source_contact_defect_peak:{i}"),
                a.signed_source_defect_peak,
            )
            .metric(format!("accounted_work_residual:{i}"), a.accounted_residual)
            .maximum(format!("accounted_work_residual:{i}"), ACCOUNTED_WORK_LIMIT)
            .metric(format!("kinetic_identity:{i}"), a.kinetic_identity)
            .maximum(format!("kinetic_identity:{i}"), KINETIC_IDENTITY_LIMIT);
    }
    result = result.physical_residual(
        audits
            .iter()
            .map(|a| a.raw_centered_residual)
            .fold(0_f64, f64::max),
    );
    if result.thresholds.iter().any(|(k, t)| {
        result
            .metrics
            .get(k)
            .is_none_or(|v| !v.is_finite() || v > t)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn run(case: Case) -> Result<QaResult, String> {
    if case == Case::Dtmin {
        return Err(
            "nested dtmin_02 has independent diagnostics and is not qualified by this gate".into(),
        );
    }
    let refs = references(case)?;
    let model = Model::for_case(case)?;
    if model.node_ids.len() != 149 || model.shells.len() != 113 {
        return Err("original spatial scope changed".into());
    }
    let mut natives = Vec::new();
    let mut audits = Vec::new();
    for (level, dt) in NATIVE_DT.into_iter().enumerate() {
        let samples = native::solve_case(case, dt, OUTPUT_INTERVAL)?;
        // Preserve complete native evidence even if a subsequent gate fails.
        // Optional exports never replace either live native solve.
        if let Some(directory) = std::env::var_os("MINIQA_BALL_ARTIFACT_DIR") {
            let directory = std::path::PathBuf::from(directory);
            std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
            let path = directory.join(format!("native_level_{level}.jsonl"));
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map_err(|e| e.to_string())?;
            let mut file = std::io::BufWriter::new(file);
            for sample in &samples {
                serde_json::to_writer(&mut file, sample).map_err(|e| e.to_string())?;
                file.write_all(b"\n").map_err(|e| e.to_string())?;
            }
            file.flush().map_err(|e| e.to_string())?;
        }
        natives.push(mapped(&samples, &model, &refs[0])?);
        audits.push(work_audit(&samples)?);
    }
    compare(
        case,
        &natives.try_into().map_err(|_| "missing native level")?,
        &refs,
        &audits.try_into().map_err(|_| "missing work level")?,
    )
}

/// Runs both full native refinement levels and prints the mandatory case result.
pub fn main(case: Case) -> ExitCode {
    let result = run(case).unwrap_or_else(|e| QaResult::failed(identity(case), e));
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

    #[test]
    fn nested_timestep_fixture_cannot_enter_the_qualified_ball_gate() {
        assert!(run(Case::Dtmin).unwrap_err().contains("not qualified"));
    }

    fn matching(case: Case) -> ([Series; 2], [Series; 2], [WorkAudit; 2]) {
        let refs = references(case).unwrap();
        // An exact synthetic match isolates comparator rejection controls.
        // It is never supplied to the executable's native integrator.
        let mut native = refs[1].clone();
        if native.time[native.time.len() - 1] < native::END {
            native.time.push(native::END);
            for v in native.channels.values_mut() {
                v.push(*v.last().unwrap());
            }
        }
        let audits = [WorkAudit {
            raw_centered_residual: 0.003,
            signed_source_defect_peak: 0.003,
            accounted_residual: 1e-14,
            kinetic_identity: 1e-17,
        }; 2];
        ([native.clone(), native], refs, audits)
    }

    #[test]
    fn every_original_history_and_all_four_comparisons_are_mandatory() {
        for case in [Case::Original, Case::Igsti] {
            let (mut native, refs, audits) = matching(case);
            let result = compare(case, &native, &refs, &audits).unwrap();
            assert_eq!(result.thresholds.len(), 6 * count(case) + 4);
            assert_eq!(result.status, QaStatus::Passed);
            native[0]
                .channels
                .get_mut("Z-MOMENTUM")
                .unwrap()
                .iter_mut()
                .for_each(|v| *v += 1.);
            let result = compare(case, &native, &refs, &audits).unwrap();
            assert_eq!(result.status, QaStatus::Failed);
            assert!(result.metrics["native_convergence:Z-MOMENTUM"] > 1.);
            assert!(result.metrics["parity:0:0:Z-MOMENTUM"] > 1.);
            assert!(result.metrics["parity:0:1:Z-MOMENTUM"] > 1.);
        }
    }

    #[test]
    fn external_health_cannot_replace_native_duration_coverage_or_work() {
        let case = Case::Original;
        let (mut native, refs, mut audits) = matching(case);
        native[0].channels.remove("Z-MOMENTUM");
        assert!(compare(case, &native, &refs, &audits).is_err());
        let (mut native, _, _) = matching(case);
        native[0].time.pop();
        for c in native[0].channels.values_mut() {
            c.pop();
        }
        assert!(compare(case, &native, &refs, &audits).is_err());
        let (native, _, _) = matching(case);
        audits[1].accounted_residual = 2. * ACCOUNTED_WORK_LIMIT;
        assert_eq!(
            compare(case, &native, &refs, &audits).unwrap().status,
            QaStatus::Failed
        );
    }

    #[test]
    fn source_checked_discrete_work_detects_corrupted_internal_energy() {
        let bytes = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/small_boule/native_search_bounds_regression.jsonl.gz"
        );
        let mut text = String::new();
        flate2::read::GzDecoder::new(bytes.as_slice())
            .read_to_string(&mut text)
            .unwrap();
        let mut samples: Vec<Sample> = text
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let audit = work_audit(&samples).unwrap();
        assert!(audit.accounted_residual < 1e-10);
        assert!(audit.kinetic_identity < 1e-12);
        assert!(audit.raw_centered_residual > 1e-4);
        samples.last_mut().unwrap().internal[0] += 1.;
        assert!(work_audit(&samples).unwrap().accounted_residual > ACCOUNTED_WORK_LIMIT);
        samples.last_mut().unwrap().material_frame_work_defect = f64::NAN;
        assert!(work_audit(&samples).is_err());
    }

    #[test]
    fn exact_linear_history_integral_retains_cross_term() {
        let a = Series {
            time: vec![0., 1.],
            channels: BTreeMap::new(),
        };
        let b = a.clone();
        let actual = budget(&a, &[1., -1.], &b, &[0., 0.], 0.01);
        assert!((actual * 1e-8 - 1_f64 / 3_f64.sqrt()).abs() < 1e-15);
    }
}
