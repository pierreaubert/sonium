//! Validate the complete original SMOKE_TEST QBAT transient and work ledgers.
//!
//! Default references include the audited numerical-moment memory correction.
//! Numerical damping still contributes to force and instantaneous dissipation;
//! physical material history excludes it. Original engine references remain
//! available with --original-reference as a failing regression control.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Shared driver retains the MITC4 negative control example."
)]
#[path = "support/twisted_beams.rs"]
mod native;

use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, path::PathBuf, process::ExitCode};

const ID: &str = "fem.opencourant.twisted-beams.full-history.v2";
const ORIGINAL_ID: &str = "fem.opencourant.twisted-beams.full-history.v1";
const DIAGNOSTIC_ID: &str = "fem.opencourant.twisted-beams.reference-diagnostic.v1";
const STARTER_SHA: &str = "744aedcce64eb815a24b104640911c551cd61d95effc718c37b4736ac95e1c2a";
const ORIGINAL_SHA: [&str; 2] = [
    "ae9997095c2228eda5397ccbdcce5cd16cf99a056c8a826e2dcd3082746abc83",
    "297e0638ef6f67ea17897864e63a4ffe1a540c3dc8f52002350946894236643c",
];
const FIXED_SHA: [&str; 2] = [
    "33647968efba5aa4b4d24206ca10a5b1ec62d78a63d6e1606161d08908916ac6",
    "43f71f600c9b71f4735b900a4d49082b4624247d99f0f63c55cc3dbf12cb11e3",
];
const STEPS: [f64; 2] = [1e-7, 5e-8];
const HISTORIES: usize = 46;

fn load(path: &PathBuf, checksum: &str) -> Result<Golden, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if format!("{:x}", Sha256::digest(&bytes)) != checksum {
        return Err("SMOKE_TEST reference checksum changed".into());
    }
    let mut text = String::new();
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if value["meta"]["normal_termination"] != true
        || value["meta"]["deck_sha256"]["starter"] != STARTER_SHA
    {
        return Err(
            "Reference does not certify the original physical starter and normal termination"
                .into(),
        );
    }
    let golden: Golden = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if golden.case != "SMOKE_TEST"
        || golden.channels.len() != HISTORIES + 1
        || !golden.channels.contains_key("TIME STEP")
        || !valid_time(&golden.time)
        || *golden.time.last().unwrap() < 0.02
        || *golden.time.last().unwrap() > native::END
        || golden
            .channels
            .values()
            .any(|c| c.values.len() != golden.time.len() || c.values.iter().any(|v| !v.is_finite()))
    {
        return Err("Reference changed the full case channel/time coverage".into());
    }
    Ok(golden)
}

fn valid_time(time: &[f64]) -> bool {
    time.len() >= 2
        && time[0] == 0.
        && time.iter().all(|t| t.is_finite())
        && time.windows(2).all(|s| s[1] > s[0])
}

fn budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], relative: f64) -> f64 {
    let end = ta[ta.len() - 1].min(tb[tb.len() - 1]);
    let (mut i, mut j, mut t) = (0, 0, 0.);
    let (mut error, mut reference) = (0., 0.);
    let interpolate = |time: &[f64], values: &[f64], index: usize, t: f64| {
        values[index]
            + (t - time[index]) / (time[index + 1] - time[index])
                * (values[index + 1] - values[index])
    };
    while t < end {
        while i + 1 < ta.len() - 1 && ta[i + 1] <= t {
            i += 1;
        }
        while j + 1 < tb.len() - 1 && tb[j + 1] <= t {
            j += 1;
        }
        let next = ta[i + 1].min(tb[j + 1]).min(end);
        let r0 = interpolate(tb, b, j, t);
        let r1 = interpolate(tb, b, j, next);
        let e0 = interpolate(ta, a, i, t) - r0;
        let e1 = interpolate(ta, a, i, next) - r1;
        let h = next - t;
        error += h * (e0 * e0 + e0 * e1 + e1 * e1) / 3.;
        reference += h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.;
        t = next;
    }
    (error / end).sqrt() / (relative * (reference / end).sqrt() + 1e-8)
}

fn assess(mut result: QaResult, name: String, value: f64, threshold: f64) -> QaResult {
    if !value.is_finite() || value > threshold {
        result.status = QaStatus::Failed;
        result
            .message
            .get_or_insert_with(|| format!("{name}: {value} > {threshold}"));
    }
    result.metric(name.clone(), value).maximum(name, threshold)
}

fn validate(
    references: &[Golden; 2],
    histories: &[Vec<native::Sample>; 2],
    diagnostic: bool,
    corrected: bool,
) -> Result<QaResult, String> {
    if !references[0]
        .channels
        .keys()
        .eq(references[1].channels.keys())
    {
        return Err("Reference history sets differ".into());
    }
    let mut result = QaResult::passed(if diagnostic {DIAGNOSTIC_ID} else if corrected {ID} else {ORIGINAL_ID})
        .requested_backend("cpu").actual_backend("cpu")
        .dimension("172 original nodes, 1032 DOFs (972 free), 3/24/96 quads, full END=0.02001; all 46 physical and reported histories")
        .formulation("QBAT geometry, projected assumed strain and force operators, independent elastic Gauss states, instantaneous numerical damping with separate physical and reporting work ledgers")
        .reference(if corrected {"Corrected OpenCourant reference pair; viscosity_state_memory.patch excludes numerical damping from persistent bending material memory; original physical cards unchanged"} else {"Unmodified frozen OpenCourant reference pair; negative regression control"})
        .reference_checksum(if corrected {FIXED_SHA.join(";")} else {ORIGINAL_SHA.join(";")})
        .tolerance("All 46 histories: exact union-knot piecewise-linear L2; parity/source convergence 1%, native convergence 0.1%, absolute RMS floor 1e-8. Native physical work closure 1e-8; reporting identity 1e-12. NO NAME is the arithmetic defect of reported energy, not the physical closure ledger.");
    let times: [Vec<_>; 2] = std::array::from_fn(|i| histories[i].iter().map(|s| s.time).collect());
    for i in 0..2 {
        if !valid_time(&times[i]) || (times[i].last().unwrap() - native::END).abs() > 1e-13 {
            return Err("Native transient does not cover the original duration".into());
        }
        let scale = histories[i]
            .iter()
            .map(|s| s.external_work.abs())
            .fold(0., f64::max);
        if !scale.is_finite() || scale <= 0. {
            return Err("Invalid physical work scale".into());
        }
        let (mut closure, mut identity) = (0_f64, 0_f64);
        for s in &histories[i] {
            let physical = s.material_work + s.numerical_dissipation + s.kinetic + s.rotation
                - s.external_work;
            closure = closure.max(physical.abs() / scale);
            identity = identity
                .max((physical - s.work_residual).abs() / scale)
                .max((s.internal - s.material_work - s.reported_numerical_work).abs() / scale);
            if !physical.is_finite()
                || !s.reported_numerical_work.is_finite()
                || s.numerical_dissipation < -1e-14 * scale
            {
                return Err("Invalid material/dissipation/reporting work ledger".into());
            }
        }
        result = assess(result, format!("native_{i}.physical_work"), closure, 1e-8);
        result = assess(
            result,
            format!("native_{i}.ledger_identity"),
            identity,
            1e-12,
        );
    }
    for name in references[0]
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let mut values: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for i in 0..2 {
            for sample in &histories[i] {
                values[i].push(
                    sample
                        .channel(name)
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| format!("Unmapped/nonfinite physical history {name}"))?,
                );
            }
        }
        let source = [
            &references[0].channels[name].values,
            &references[1].channels[name].values,
        ];
        result = assess(
            result,
            format!("{name}.source_convergence"),
            budget(
                &references[0].time,
                source[0],
                &references[1].time,
                source[1],
                0.01,
            ),
            1.,
        );
        result = assess(
            result,
            format!("{name}.native_convergence"),
            budget(&times[0], &values[0], &times[1], &values[1], 0.001),
            1.,
        );
        for i in 0..2 {
            for j in 0..2 {
                result = assess(
                    result,
                    format!("{name}.native_{i}_source_{j}"),
                    budget(&times[i], &values[i], &references[j].time, source[j], 0.01),
                    1.,
                );
            }
        }
    }
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message.get_or_insert(e);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let diagnostic = args == ["--diagnostic-reference-fix"];
    let original = args == ["--original-reference"];
    if !args.is_empty() && !diagnostic && !original {
        return Err("Expected optional --diagnostic-reference-fix or --original-reference".into());
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("goldens/miniqa-refined/SMOKE_TEST");
    let names = if !original {
        [
            "viscosity_fixed_coarse_reference.json.gz",
            "viscosity_fixed_fine_reference.json.gz",
        ]
    } else {
        ["coarse_reference.json.gz", "fine_reference.json.gz"]
    };
    let checksums = if !original { FIXED_SHA } else { ORIGINAL_SHA };
    let references = [
        load(&root.join(names[0]), checksums[0])?,
        load(&root.join(names[1]), checksums[1])?,
    ];
    // Physics receives no reference response data. Each level owns all of its
    // mechanical and material state; only the completed samples are compared.
    let (coarse, fine) = rayon::join(
        || native::Model::original()?.solve(STEPS[0], 1e-5),
        || native::Model::original()?.solve(STEPS[1], 1e-5),
    );
    validate(&references, &[coarse?, fine?], diagnostic, !original)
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
    fn exact_norm_detects_between_reference_sample_excursions() {
        let measured = budget(&[0., 1., 2.], &[0., 1., 0.], &[0., 2.], &[0., 0.], 0.01);
        assert!((measured - (1_f64 / 3.).sqrt() / 1e-8).abs() < 1e-7);
    }

    #[test]
    fn redundant_history_knots_preserve_integral() {
        assert!(
            budget(
                &[0., 1., 2.],
                &[0., 1., 0.],
                &[0., 0.25, 1., 1.75, 2.],
                &[0., 0.25, 1., 0.25, 0.],
                0.01
            ) < 1e-12
        );
    }

    #[test]
    fn frozen_and_diagnostic_inputs_keep_the_original_physical_scope() {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("goldens/miniqa-refined/SMOKE_TEST");
        for (names, checksums) in [
            (
                ["coarse_reference.json.gz", "fine_reference.json.gz"],
                ORIGINAL_SHA,
            ),
            (
                [
                    "viscosity_fixed_coarse_reference.json.gz",
                    "viscosity_fixed_fine_reference.json.gz",
                ],
                FIXED_SHA,
            ),
        ] {
            for i in 0..2 {
                load(&root.join(names[i]), checksums[i]).unwrap();
            }
        }
    }
}
