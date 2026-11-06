//! Full original DMAFNLIN history and work validation.
//!
//! Default references include the audited inactive-cap identity correction in
//! SIGEPS33. Physical cards and active yielding are unchanged; the original
//! engine harvests remain available as negative controls. Optional reference
//! paths select a distinct diagnostic. Every physical history uses 1% parity and source
//! convergence, and 0.1% native convergence, on exact union-knot L2 integrals.
//! `NO NAME` is a numerical energy residual, certified by its energy identity
//! and physical work scale rather than relative error against numerical noise.
//! Native work closure uses 1e-8. Reference residuals use 1e-6 of physical work,
//! and their CSV identity uses 2e-6 to accommodate seven-digit printed energies.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The shared driver also supports sparse diagnostic output"
)]
#[path = "support/dmafnlin.rs"]
mod native;

use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, path::PathBuf, process::ExitCode};

const ID: &str = "fem.opencourant.dmafnlin.full-history.v2";
const DIAGNOSTIC_ID: &str = "fem.opencourant.dmafnlin.reference-diagnostic.v1";
const CASE: &str = "LOIS/LOI38/DMAFNLIN/input_44/isolid_1";
const STARTER_SHA: &str = "52e55d772ed545213bbb32da4bbfe48f78682f4555a99c187577ce3337fec833";
const REFERENCE_SHA: [&str; 2] = [
    "32509d90e7e648474db2692515f02e599d34916d9cb9e479d101b1b048d7f25a",
    "4e1f73d8a9ced6a82c7b6d6b89033daf3dc0ab2f0beabf67aac134b9b3126f74",
];
const STEPS: [f64; 2] = [5e-8, 2.5e-8];
const OBSERVATION_PERIOD: f64 = 1e-7;
const HISTORIES: usize = 1042;

struct Reference {
    golden: Golden,
    checksum: String,
    source: String,
}

fn load(path: &PathBuf, expected_sha: Option<&str>) -> Result<Reference, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let checksum = format!("{:x}", Sha256::digest(&bytes));
    if expected_sha.is_some_and(|expected| checksum != expected) {
        return Err("frozen DMAFNLIN reference checksum changed".into());
    }
    let text = if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut text = String::new();
        flate2::read::GzDecoder::new(bytes.as_slice())
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        text
    } else {
        String::from_utf8(bytes).map_err(|e| e.to_string())?
    };
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if doc["meta"]["normal_termination"] != true
        || doc["meta"]["deck_sha256"]["starter"] != STARTER_SHA
    {
        return Err("reference lacks normal termination or the original physical input".into());
    }
    let source = format!(
        "{}; engine {}; diagnostic {}",
        path.display(),
        doc["meta"]["exe_sha256"]["engine"],
        doc["meta"]["reference_diagnostic"]
    );
    let golden: Golden = serde_json::from_value(doc).map_err(|e| e.to_string())?;
    if golden.case != CASE
        || golden.channels.len() != HISTORIES + 1
        || !golden.channels.contains_key("TIME STEP")
        || golden.time.len() < 2
        || golden.time[0] != 0.
        || golden.time.iter().any(|t| !t.is_finite())
        || golden.time.windows(2).any(|t| t[0] >= t[1])
        || golden.time[golden.time.len() - 1] < native::END - 2e-6
        || golden.time[golden.time.len() - 1] > native::END
        || golden
            .channels
            .values()
            .any(|c| c.values.len() != golden.time.len() || c.values.iter().any(|v| !v.is_finite()))
    {
        return Err("reference changed the full DMAFNLIN channel or time scope".into());
    }
    Ok(Reference {
        golden,
        checksum,
        source,
    })
}

#[derive(Clone, Copy)]
struct Interpolation {
    left: usize,
    right: usize,
    weight: f64,
}

impl Interpolation {
    fn value(self, values: &[f64]) -> f64 {
        values[self.left] + self.weight * (values[self.right] - values[self.left])
    }
}

fn plan(time: &[f64], grid: &[f64]) -> Vec<Interpolation> {
    let mut right = 0;
    grid.iter()
        .map(|&t| {
            while right + 1 < time.len() && time[right] < t {
                right += 1;
            }
            let left = right.saturating_sub(1);
            Interpolation {
                left,
                right,
                weight: if left == right {
                    0.
                } else {
                    (t - time[left]) / (time[right] - time[left])
                },
            }
        })
        .collect()
}

fn square_integral(left: f64, right: f64, width: f64) -> f64 {
    width / 6. * ((left + right).powi(2) + left * left + right * right)
}

// Series order: native coarse/fine, reference coarse/fine. Each comparison
// retains its own second-series norm and the established absolute RMS floor.
fn budgets(grid: &[f64], plans: [&[Interpolation]; 4], values: [&[f64]; 4]) -> [f64; 6] {
    const PAIRS: [(usize, usize, f64); 6] = [
        (0, 1, 0.001),
        (2, 3, 0.01),
        (0, 2, 0.01),
        (0, 3, 0.01),
        (1, 2, 0.01),
        (1, 3, 0.01),
    ];
    let mut error = [0.; 6];
    let mut norm = [0.; 4];
    let mut previous: [f64; 4] = std::array::from_fn(|j| plans[j][0].value(values[j]));
    for i in 1..grid.len() {
        let current: [f64; 4] = std::array::from_fn(|j| plans[j][i].value(values[j]));
        let width = grid[i] - grid[i - 1];
        for j in 0..4 {
            norm[j] += square_integral(previous[j], current[j], width);
        }
        for (j, &(a, b, _)) in PAIRS.iter().enumerate() {
            error[j] += square_integral(previous[a] - previous[b], current[a] - current[b], width);
        }
        previous = current;
    }
    let floor = 1e-8 * (grid[grid.len() - 1] - grid[0]).sqrt();
    std::array::from_fn(|j| error[j].sqrt() / (PAIRS[j].2 * norm[PAIRS[j].1].sqrt() + floor))
}

fn reference_energy(g: &Golden) -> [f64; 2] {
    let channel = |name: &str| &g.channels[name].values;
    let scale = channel("EXTERNAL WORK")
        .iter()
        .map(|v| v.abs())
        .fold(0., f64::max);
    let (mut residual, mut identity) = (0_f64, 0_f64);
    for i in 0..g.time.len() {
        let reported = channel("NO NAME")[i];
        residual = residual.max(reported.abs());
        identity = identity.max(
            (channel("INTERNAL ENERGY")[i] + channel("KINETIC ENERGY")[i]
                - channel("EXTERNAL WORK")[i]
                - reported)
                .abs(),
        );
    }
    [residual / scale, identity / scale]
}

fn run() -> Result<QaResult, String> {
    let args: Vec<_> = std::env::args().skip(1).map(PathBuf::from).collect();
    let defaults = args.is_empty();
    let paths: [PathBuf; 2] = if defaults {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined")
            .join(CASE);
        [
            root.join("identity_fixed_coarse_reference.json.gz"),
            root.join("identity_fixed_fine_reference.json.gz"),
        ]
    } else {
        args.try_into()
            .map_err(|_| "expected optional coarse_reference fine_reference".to_string())?
    };
    let references = [
        load(&paths[0], defaults.then_some(REFERENCE_SHA[0]))?,
        load(&paths[1], defaults.then_some(REFERENCE_SHA[1]))?,
    ];
    if !references[0]
        .golden
        .channels
        .keys()
        .eq(references[1].golden.channels.keys())
    {
        return Err("reference physical channel sets differ".into());
    }
    let (a, b) = rayon::join(
        || native::solve_observed(STEPS[0], OBSERVATION_PERIOD),
        || native::solve_observed(STEPS[1], OBSERVATION_PERIOD),
    );
    let native = [a?, b?];
    let native_time: Vec<_> = native[0].iter().map(|s| s.time).collect();
    if native[0].len() != native[1].len()
        || native[0]
            .iter()
            .zip(&native[1])
            .any(|(a, b)| a.time != b.time)
    {
        return Err("native refinement observation times differ".into());
    }
    let end = references
        .iter()
        .map(|r| *r.golden.time.last().unwrap())
        .fold(native::END, f64::min);
    let mut grid: Vec<_> = native_time
        .iter()
        .chain(&references[0].golden.time)
        .chain(&references[1].golden.time)
        .copied()
        .filter(|t| *t <= end)
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let native_plan = plan(&native_time, &grid);
    let reference_plans = [
        plan(&references[0].golden.time, &grid),
        plan(&references[1].golden.time, &grid),
    ];
    let mut result = QaResult::passed(if defaults { ID } else { DIAGNOSTIC_ID }).requested_backend("cpu").actual_backend("cpu")
        .reference(format!("{}; {}", references[0].source, references[1].source))
        .reference_checksum(format!("{};{}", references[0].checksum, references[1].checksum))
        .dimension("15 original HEX8 bricks, 120 nodes, all 360 translations; full END=0.0201; 1042 histories")
        .formulation("independent spatial nodal evolution, objective LAW28/33/34/35/38 constitutive histories, bulk viscosity, prescribed reactions and work; RK4 timestep pair")
        .tolerance("1041 strict physical histories: exact common-domain union-knot L2 parity/source convergence <=1%, native convergence <=0.1%, absolute RMS floor 1e-8; one numerical NO NAME history certified by native work <=1e-8, source residual <=1e-6 and seven-digit CSV energy identity <=2e-6 of peak physical work");
    let mut energy_ok = true;
    for i in 0..2 {
        let scale = native[i]
            .iter()
            .map(|s| s.external.abs())
            .fold(0., f64::max);
        let work = native[i]
            .iter()
            .map(|s| s.balance().abs() / scale)
            .fold(0., f64::max);
        let end_error = (native[i].last().unwrap().time - native::END).abs();
        let reference_audit = reference_energy(&references[i].golden);
        energy_ok &= work <= 1e-8 && reference_audit[0] <= 1e-6 && reference_audit[1] <= 2e-6;
        result = result
            .metric(format!("native_{i}.work_residual"), work)
            .maximum(format!("native_{i}.work_residual"), 1e-8)
            .metric(format!("native_{i}.end_error"), end_error)
            .maximum(format!("native_{i}.end_error"), 1e-12)
            .metric(format!("reference_{i}.work_residual"), reference_audit[0])
            .maximum(format!("reference_{i}.work_residual"), 1e-6)
            .metric(
                format!("reference_{i}.csv_energy_identity"),
                reference_audit[1],
            )
            .maximum(format!("reference_{i}.csv_energy_identity"), 2e-6);
    }
    let mut failing = usize::from(!energy_ok);
    let mut first_failure = (!energy_ok).then(|| "physical energy audit failed".to_string());
    let mut worst = 0_f64;
    for (name, coarse) in &references[0].golden.channels {
        if name == "TIME STEP" {
            continue;
        }
        let observations = |run: &[native::Sample]| {
            run.iter()
                .map(|s| {
                    s.channel(name)
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| format!("unmapped/nonfinite history {name}"))
                })
                .collect::<Result<Vec<f64>, String>>()
        };
        let values = [observations(&native[0])?, observations(&native[1])?];
        let comparison = budgets(
            &grid,
            [
                &native_plan,
                &native_plan,
                &reference_plans[0],
                &reference_plans[1],
            ],
            [
                &values[0],
                &values[1],
                &coarse.values,
                &references[1].golden.channels[name].values,
            ],
        );
        let maximum = comparison.into_iter().fold(0_f64, f64::max);
        for (label, value) in [
            "native_temporal",
            "source_temporal",
            "parity_00",
            "parity_01",
            "parity_10",
            "parity_11",
        ]
        .into_iter()
        .zip(comparison)
        {
            result = result.metric(format!("{name}.{label}"), value);
        }
        if name != "NO NAME" {
            worst = worst.max(maximum);
            if maximum > 1. {
                failing += 1;
                first_failure.get_or_insert_with(|| format!("{name}: history budget {maximum}"));
            }
        }
    }
    result = result
        .metric("histories", HISTORIES as f64)
        .metric("strict_histories", (HISTORIES - 1) as f64)
        .metric("certified_numerical_residuals", 1.)
        .metric("worst_history_budget", worst)
        .maximum("worst_history_budget", 1.)
        .metric("failing_histories", failing as f64)
        .maximum("failing_histories", 0.);
    if failing > 0 {
        result.status = QaStatus::Failed;
        result.message = first_failure;
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message.get_or_insert(error);
    }
    Ok(result)
}

fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(json) => println!("QA_RESULT: {json}"),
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
    fn exact_integral_preserves_redundant_knots() {
        for grid in [vec![0., 1.], vec![0., 0.3, 1.]] {
            let p = plan(&[0., 1.], &grid);
            let b = budgets(
                &grid,
                [&p, &p, &p, &p],
                [&[0., 2.], &[1., 1.], &[1., 1.], &[1., 1.]],
            );
            assert!((b[0] - (1_f64 / 3.).sqrt() / (0.001 + 1e-8)).abs() < 1e-10);
            assert_eq!(b[1], 0.);
            assert_eq!(b[4], 0.);
        }
    }

    #[test]
    fn default_references_preserve_original_input_and_all_histories() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined")
            .join(CASE);
        for (level, sha) in ["coarse", "fine"].into_iter().zip(REFERENCE_SHA) {
            let mut r = load(
                &root.join(format!("identity_fixed_{level}_reference.json.gz")),
                Some(sha),
            )
            .unwrap();
            let audit = reference_energy(&r.golden);
            assert!(audit[0] < 1e-6 && audit[1] < 2e-6);
            let scale = r.golden.channels["EXTERNAL WORK"].max;
            r.golden.channels.get_mut("NO NAME").unwrap().values[1] += 0.01 * scale;
            let bad = reference_energy(&r.golden);
            assert!(bad[0] > 1e-6 && bad[1] > 2e-6);
        }
    }
}
