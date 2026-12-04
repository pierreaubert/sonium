//! Fresh full-model DTMIN refinement, parity, and independent discrete-work gate.

// Rust guideline compliant 2026-10-09
use super::native::{self, Case, Model, Sample};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.small-boule-dtmin.native-parity.v1";
const STARTER: &str = "fc0c7bfcaa911c523e5d50f6c4f60e9afb9575cc6fc8b01eb74cc2de7ee927a4";
const ENGINE: &str = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df";
const END: f64 = 0.0025;
const ABS: f64 = 1e-8;
const REFERENCES: [&[u8]; 2] = [
    include_bytes!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/event_source_coarse.json.gz"
    ),
    include_bytes!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/event_source_fine.json.gz"
    ),
];
const MANIFEST: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/event_gate_references.json"
);
const PROOF: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/event_source_refinement_validation.json"
);

#[derive(Deserialize, Serialize)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn validate(s: &Series) -> Result<(), String> {
    if s.time.len() < 2
        || s.time[0] != 0.
        || s.time.last().is_none_or(|t| *t < END)
        || s.time.iter().any(|t| !t.is_finite())
        || s.time.windows(2).any(|t| t[1] <= t[0])
        || s.channels.len() != 70
        || s.channels.contains_key("TIME STEP")
        || s.channels
            .values()
            .any(|v| v.len() != s.time.len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err("all70 finite original histories on distinct complete epochs required".into());
    }
    Ok(())
}

fn references() -> Result<[Series; 2], String> {
    let manifest: serde_json::Value = serde_json::from_str(MANIFEST).map_err(|e| e.to_string())?;
    let proof: serde_json::Value = serde_json::from_str(PROOF).map_err(|e| e.to_string())?;
    if manifest["case"] != Case::Dtmin.key()
        || manifest["end"] != END
        || manifest["source_proof_sha256"] != checksum(PROOF.as_bytes())
        || proof["passed_histories"] != 70
        || proof["physical_histories"] != 70
        || proof["compared_end"] != END
        || proof["observer_format"]["original_engine_sha256"] != ENGINE
    {
        return Err("audited original source event refinements required".into());
    }
    let mut refs = Vec::new();
    for (level, bytes) in REFERENCES.into_iter().enumerate() {
        if manifest["references"][level]["sha256"] != checksum(bytes) {
            return Err("retained source history changed".into());
        }
        let mut text = String::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if value["case"] != Case::Dtmin.key()
            || value["meta"]["original_starter_sha256"] != STARTER
            || value["meta"]["original_engine_sha256"] != ENGINE
            || value["meta"]["normal_termination"] != true
            || value["meta"]["source_proof_sha256"] != checksum(PROOF.as_bytes())
        {
            return Err("original physical reference identity or completion changed".into());
        }
        let s: Series = serde_json::from_value(value).map_err(|e| e.to_string())?;
        validate(&s)?;
        if s.time.len() as u64
            != manifest["references"][level]["epochs"]
                .as_u64()
                .ok_or("missing source epochs")?
        {
            return Err("source integration epochs omitted".into());
        }
        refs.push(s);
    }
    refs.try_into().map_err(|_| "missing source level".into())
}

fn interpolate(t: &[f64], y: &[f64], upper: usize, time: f64) -> f64 {
    let lower = upper.saturating_sub(1);
    if lower == upper {
        y[upper]
    } else {
        y[lower] + (time - t[lower]) / (t[upper] - t[lower]) * (y[upper] - y[lower])
    }
}

// Integrate the exact quadratic error of piecewise-linear histories over all
// union knots. The comparison stops at original END, without interior thinning.
fn budget(a: &Series, av: &[f64], b: &Series, bv: &[f64], relative: f64) -> f64 {
    let (mut ia, mut ib) = (1, 1);
    let (mut time, mut old_ref, mut old_diff) = (0., bv[0], av[0] - bv[0]);
    let (mut error, mut norm) = (0., 0.);
    while time < END {
        let next = a.time[ia].min(b.time[ib]).min(END);
        let reference = interpolate(&b.time, bv, ib, next);
        let difference = interpolate(&a.time, av, ia, next) - reference;
        let h = (next - time) / 3.;
        error += h * (old_diff * old_diff + old_diff * difference + difference * difference);
        norm += h * (old_ref * old_ref + old_ref * reference + reference * reference);
        time = next;
        old_ref = reference;
        old_diff = difference;
        if ia + 1 < a.time.len() && a.time[ia] <= next {
            ia += 1;
        }
        if ib + 1 < b.time.len() && b.time[ib] <= next {
            ib += 1;
        }
    }
    error.sqrt() / (relative * norm.sqrt() + ABS * END.sqrt())
}

#[derive(Default, Serialize)]
struct Work {
    epochs: usize,
    raw: f64,
    accounted: f64,
    kinetic: f64,
    momentum: f64,
}

fn sum(a: impl IntoIterator<Item = f64>) -> f64 {
    a.into_iter().sum()
}

fn work(samples: &[Sample]) -> Result<Work, String> {
    let first = samples.first().ok_or("missing initial physical state")?;
    let energy = sum(first.kinetic) + sum(first.rotation);
    let initial: [f64; 3] = std::array::from_fn(|d| sum(first.momentum.map(|v| v[d])));
    let mut audit = Work::default();
    for s in samples {
        let source = s.contact_geometric_work + s.contact_interpolation_work;
        let operators = s.material_frame_work_defect
            + s.material_increment_work_defect
            + s.hourglass_work_defect
            + s.contact_potential_quadrature_work_defect
            + s.contact_force_time_work_defect;
        let base = sum(s.internal)
            + sum(s.hourglass_physical_work)
            + s.contact_elastic
            + s.contact_damping
            - s.constraint_reaction_work
            - s.imposed_work;
        let raw = base + sum(s.centered_kinetic) - energy;
        let accounted = base + sum(s.cross_kinetic) - energy - source - operators;
        let kinetic =
            sum(s.centered_kinetic) - sum(s.cross_kinetic) - sum(s.kinetic_staggering_energy);
        if ![raw, accounted, kinetic].iter().all(|v| v.is_finite()) {
            return Err("nonfinite independent operator work".into());
        }
        audit.epochs += 1;
        audit.raw = audit.raw.max(raw.abs());
        audit.accounted = audit.accounted.max(accounted.abs());
        audit.kinetic = audit.kinetic.max(kinetic.abs());
        for (d, initial) in initial.iter().enumerate() {
            let error = sum(s.momentum.map(|v| v[d]))
                - initial
                - sum(s.interface_normal_impulse.map(|v| v[d]))
                - s.wall_impulse[d];
            if !error.is_finite() {
                return Err("nonfinite independent impulse identity".into());
            }
            audit.momentum = audit.momentum.max(error.abs());
        }
    }
    Ok(audit)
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
                        .ok_or_else(|| format!("unmapped original channel {name}"))
                })
                .collect::<Result<_, _>>()?,
        );
    }
    let s = Series {
        time: samples.iter().map(|s| s.time).collect(),
        channels,
    };
    validate(&s)?;
    Ok(s)
}

fn run() -> Result<QaResult, String> {
    let refs = references()?;
    let model = Model::for_case(Case::Dtmin)?;
    if model.node_ids.len() != 109 || model.shells.len() != 72 {
        return Err("original DTMIN spatial scope changed".into());
    }
    let events = native::events::ballistic(&model)?;
    let mut observations = Vec::new();
    let mut audits = Vec::new();
    for level in [0, 1] {
        let epochs = native::events::graded_epochs(&events, level)?;
        let samples = native::solve_dtmin_epochs(&epochs)?;
        audits.push(work(&samples)?);
        observations.push(mapped(&samples, &model, &refs[0])?);
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .input_checksum(STARTER).reference(Case::Dtmin.key())
        .reference_checksum(format!("{}:{}:{}", checksum(REFERENCES[0]), checksum(REFERENCES[1]), checksum(MANIFEST.as_bytes())))
        .dimension("109 original nodes,72 shells,70 histories,END0.0025")
        .formulation("Original LAW2/TYPE7 deletion controls; geometry-only variable-step leapfrog; independent accounted work")
        .tolerance("all histories:source/parity1%,native0.1%,absolute RMS1e-8;independent work/kinetic/impulse absolute1e-8");
    for name in refs[0].channels.keys() {
        if observations.iter().any(|s| !s.channels.contains_key(name))
            || !refs[1].channels.contains_key(name)
        {
            return Err("all70 physical channels required at every level".into());
        }
        for (key, a, b, relative) in [
            ("source_convergence", &refs[0], &refs[1], 0.01),
            (
                "native_convergence",
                &observations[0],
                &observations[1],
                0.001,
            ),
        ] {
            let metric = format!("{key}:{name}");
            result = result
                .metric(
                    &metric,
                    budget(a, &a.channels[name], b, &b.channels[name], relative),
                )
                .maximum(metric, 1.);
        }
        for i in 0..2 {
            for j in 0..2 {
                let metric = format!("parity:{i}:{j}:{name}");
                result = result
                    .metric(
                        &metric,
                        budget(
                            &observations[i],
                            &observations[i].channels[name],
                            &refs[j],
                            &refs[j].channels[name],
                            0.01,
                        ),
                    )
                    .maximum(metric, 1.);
            }
        }
    }
    for (level, audit) in audits.iter().enumerate() {
        for (name, value) in [
            ("accounted_work", audit.accounted),
            ("kinetic_identity", audit.kinetic),
            ("momentum_identity", audit.momentum),
        ] {
            let metric = format!("{name}:{level}");
            result = result.metric(&metric, value).maximum(metric, ABS);
        }
        result = result
            .metric(format!("raw_work:{level}"), audit.raw)
            .metric(format!("force_epochs:{level}"), audit.epochs as f64);
    }
    result = result.physical_residual(audits.iter().map(|a| a.raw).fold(0., f64::max));
    if result.thresholds.iter().any(|(key, limit)| {
        result
            .metrics
            .get(key)
            .is_none_or(|v| !v.is_finite() || v > limit)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

/// Execute both fresh full native refinements and emit the mandatory QA result.
pub fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match serde_json::to_string(&result) {
        Ok(text) => println!("QA_RESULT: {text}"),
        Err(error) => {
            eprintln!("DTMIN result serialization failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(time: Vec<f64>) -> Series {
        Series {
            time,
            channels: BTreeMap::new(),
        }
    }

    #[test]
    fn full_union_knots_detect_an_interior_peak() {
        let a = series(vec![0., END]);
        let b = series(vec![0., END / 2., END]);
        assert!(budget(&a, &[0., 0.], &b, &[0., 1., 0.], 0.01) > 1.);
    }

    #[test]
    fn original_end_excludes_only_post_end_coverage() {
        let s = series(vec![0., END, 2. * END]);
        assert_eq!(budget(&s, &[0., 0., 1e9], &s, &[0., 0., -1e9], 0.01), 0.);
        let constant = series(vec![0., END]);
        assert!((budget(&constant, &[1., 1.], &constant, &[0., 0.], 0.01) - 1. / ABS).abs() < 1e-6);
    }

    #[test]
    fn independent_work_rejects_corrupted_reported_energy() {
        let mut samples = native::solve_case(Case::Dtmin, 1e-5, END).unwrap();
        samples.truncate(1);
        assert!(work(&samples).unwrap().accounted <= ABS);
        samples[0].internal[0] += 1e-4;
        assert!(work(&samples).unwrap().accounted > ABS);
    }
}
