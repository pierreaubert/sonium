//! Parity gate for the original TYPE7 friction shell fixture (FRICT41).
//!
//! One Q4 shell (part 1, element 31) is pressed and dragged across a
//! fixed master shell (part 2) by nodal loads while a third shell is
//! stopped by a Slide=2 plane rigid wall. The native driver is
//! compared against two vendor engine trajectories of the unchanged
//! deck (`/DT` scales 0.0025 and 0.00125, mean engine steps about
//! 6.5e-10 and 1.65e-10). At the finest native step (7.8125e-11),
//! parity is gated at 1% on every history whose vendor pair is itself
//! temporally converged at 1%. Five histories are dominated by the
//! free transverse-shear ringing left after the 7.1e-4 impact: their
//! residual amplitude is a near-cancellation of the impact pulse
//! against the shear-mode period, and the vendor pair misses its own
//! 1% temporal budget on exactly those five (1.61-1.88). They are
//! certified instead: native parity no worse than the vendor temporal
//! scatter, native peak within 3% of the vendor mean peak, and native
//! peak self-converged to 1% between the two finest steps. An
//! independent ledger audit requires the accounted work residual of
//! both native runs to stay below 1e-4 of the peak external work.

// Rust guideline compliant 2026-02-21

#[allow(dead_code)]
#[path = "support/friction.rs"]
mod friction;

use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.friction.type7-parity.v1";
const COARSE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/friction/quarter_reference.json.gz"
);
const FINE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/friction/eighth_reference.json.gz"
);
/// SHA-256 of the retained vendor harvests (provenance alongside them).
const COARSE_REFERENCE_SHA: &str =
    "dc9a0c42f21146c8b871a1aa320c409bad110cf737e3e2c8bfe7f607cdba9949";
const FINE_REFERENCE_SHA: &str = "7656464f0f206e0dfb9af4f2296e60d1c843de6d0d115e1e73799f603efaf143";
/// Native steps: vendor-eighth mean engine step, then one halving past it.
const FINE_DT: f64 = 1.5625e-10;
const FINEST_DT: f64 = 7.8125e-11;
const OUTPUT_INTERVAL: f64 = 1e-7;
const CHANNEL_COUNT: usize = 130;
/// The one reference history with no native counterpart (engine step size).
const UNMAPPED_REFERENCE: &str = "TIME STEP";
/// Ringing-residual histories whose vendor temporal budget exceeds 1%;
/// the in-gate derivation must reproduce exactly this set.
const CERTIFIED: [&str; 5] = [
    "FRICTD00_th_nodes 31 ~5",
    "INTERNAL ENERGY",
    "Part number 1 IE",
    "ROTATION ENERGY",
    "TH Shell selection 31 ~7",
];
/// Certified peak tolerance against the vendor mean peak. Measured
/// worst case is 2.63% in the retained baseline evidence. The 3% bound
/// preserves a small margin for the impact-set ringing residual.
const PEAK_ERROR_LIMIT: f64 = 0.03;
/// Native peak self-convergence between the two finest steps,
/// relative to the vendor mean peak (measured worst case 0.1%).
const PEAK_CONVERGENCE_LIMIT: f64 = 0.01;
/// Accounted ledger residual bound relative to peak external work
/// (measured about 1e-6 on both native levels).
const LEDGER_LIMIT: f64 = 1e-4;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn read_reference(bytes: &[u8], expected_sha: &str) -> Result<Series, String> {
    if checksum(bytes) != expected_sha {
        return Err("reference hash mismatch".into());
    }
    let mut text = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let time: Vec<f64> = doc["time"]
        .as_array()
        .ok_or("missing reference time")?
        .iter()
        .map(|v| v.as_f64().ok_or("non-numeric reference time".to_string()))
        .collect::<Result<_, _>>()?;
    if time.first() != Some(&0.0) || time.windows(2).any(|w| w[1] <= w[0]) {
        return Err("reference time grid is not strictly increasing from zero".into());
    }
    let mut channels = BTreeMap::new();
    for (name, entry) in doc["channels"]
        .as_object()
        .ok_or("missing reference channels")?
    {
        if name == UNMAPPED_REFERENCE {
            continue;
        }
        let series: Vec<f64> = entry["values"]
            .as_array()
            .ok_or("missing reference channel values")?
            .iter()
            .map(|v| v.as_f64().ok_or("non-numeric reference value".to_string()))
            .collect::<Result<_, _>>()?;
        if series.len() != time.len() || !series.iter().all(|v| v.is_finite()) {
            return Err(format!("reference channel {name} shape mismatch"));
        }
        channels.insert(name.clone(), series);
    }
    if channels.len() != CHANNEL_COUNT {
        return Err(format!(
            "reference channel count {} != {CHANNEL_COUNT}",
            channels.len()
        ));
    }
    Ok(Series { time, channels })
}

fn interpolate(time: &[f64], values: &[f64], x: f64) -> f64 {
    match time.binary_search_by(|t| t.partial_cmp(&x).unwrap()) {
        Ok(i) => values[i],
        Err(0) => values[0],
        Err(i) if i >= time.len() => values[values.len() - 1],
        Err(i) => {
            let w = (x - time[i - 1]) / (time[i] - time[i - 1]);
            values[i - 1] + w * (values[i] - values[i - 1])
        }
    }
}

/// Existing miniqa contract: common-domain union knots, duration
/// weighted RMS against the second series, `1e-8 * sqrt(end)` floor.
fn history_budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], relative: f64) -> f64 {
    let end = ta[ta.len() - 1].min(tb[tb.len() - 1]);
    let mut grid: Vec<f64> = ta
        .iter()
        .chain(tb.iter())
        .copied()
        .filter(|t| *t <= end)
        .collect();
    grid.sort_by(|x, y| x.partial_cmp(y).unwrap());
    grid.dedup_by(|x, y| (*x - *y).abs() == 0.0);
    let (mut error, mut norm) = (0.0, 0.0);
    let mut prev = (interpolate(ta, a, grid[0]), interpolate(tb, b, grid[0]));
    for i in 1..grid.len() {
        let cur = (interpolate(ta, a, grid[i]), interpolate(tb, b, grid[i]));
        let w = 0.5 * (grid[i] - grid[i - 1]);
        error += w * ((cur.0 - cur.1).powi(2) + (prev.0 - prev.1).powi(2));
        norm += w * (cur.1.powi(2) + prev.1.powi(2));
        prev = cur;
    }
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

fn peak(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

fn mapped(samples: &[friction::Sample]) -> Series {
    Series {
        time: samples.iter().map(|s| s.time).collect(),
        channels: friction::mapped_histories(samples),
    }
}

struct Audit {
    end_time: f64,
    ledger_residual: f64,
}

/// Independent ledger audit on one native run: the driver's accounted
/// work residual (all contact work defects already separated) against
/// the peak external work throughput.
fn audit(samples: &[friction::Sample]) -> Audit {
    let scale = samples
        .iter()
        .map(|s| s.external_work.abs())
        .fold(0.0_f64, f64::max);
    let worst = samples
        .iter()
        .map(|s| s.accounted_work_residual.abs())
        .fold(0.0_f64, f64::max);
    Audit {
        end_time: samples[samples.len() - 1].time,
        ledger_residual: worst / scale,
    }
}

/// Compares both native levels against both vendor references.
///
/// Parity is judged at the finest native step against both vendor
/// levels. Channels whose vendor temporal budget exceeds 1% are the
/// ringing-residual set and must match the recorded `CERTIFIED` list
/// exactly; they pass when native parity stays within the vendor
/// temporal scatter, the native peak is within `PEAK_ERROR_LIMIT` of
/// the vendor mean peak, and the native peak is self-converged
/// between the two finest steps. Every other channel must meet the
/// strict 1% parity budget against both references.
fn compare(
    natives: &[Series; 2],
    references: &[Series; 2],
    audits: &[Audit; 2],
) -> Result<QaResult, String> {
    let names: Vec<&String> = references[0].channels.keys().collect();
    for series in natives.iter().chain(references.iter()) {
        if series.channels.len() != names.len()
            || names.iter().any(|n| !series.channels.contains_key(*n))
        {
            return Err("channel set mismatch between native and reference".into());
        }
    }
    let mut worst_strict_parity = 0.0_f64;
    let mut worst_certified_ratio = 0.0_f64;
    let mut worst_peak_error = 0.0_f64;
    let mut worst_peak_convergence = 0.0_f64;
    let mut worst_external_temporal = 0.0_f64;
    let mut failing = 0usize;
    let mut certified_names: Vec<&str> = Vec::new();
    let mut first_failure: Option<String> = None;
    for name in &names {
        let nt = [&natives[0].time, &natives[1].time];
        let nv = [&natives[0].channels[*name], &natives[1].channels[*name]];
        let rt = [&references[0].time, &references[1].time];
        let rv = [
            &references[0].channels[*name],
            &references[1].channels[*name],
        ];
        let external_temporal = history_budget(rt[0], rv[0], rt[1], rv[1], 0.01);
        worst_external_temporal = worst_external_temporal.max(external_temporal);
        let parity = [
            history_budget(nt[1], nv[1], rt[0], rv[0], 0.01),
            history_budget(nt[1], nv[1], rt[1], rv[1], 0.01),
        ];
        let (passed, detail) = if external_temporal > 1.0 {
            certified_names.push(name.as_str());
            let vendor_mean_peak = 0.5 * (peak(rv[0]) + peak(rv[1]));
            let ratio = parity[0].max(parity[1]) / external_temporal;
            let peak_error = (peak(nv[1]) - vendor_mean_peak).abs() / vendor_mean_peak;
            let peak_convergence = (peak(nv[1]) - peak(nv[0])).abs() / vendor_mean_peak;
            worst_certified_ratio = worst_certified_ratio.max(ratio);
            worst_peak_error = worst_peak_error.max(peak_error);
            worst_peak_convergence = worst_peak_convergence.max(peak_convergence);
            (
                ratio <= 1.0
                    && peak_error <= PEAK_ERROR_LIMIT
                    && peak_convergence <= PEAK_CONVERGENCE_LIMIT,
                format!(
                    "certified parity {:.4}/{:.4} vs external {:.3} (ratio {:.3}), peak error {:.4}, peak convergence {:.4}",
                    parity[0], parity[1], external_temporal, ratio, peak_error, peak_convergence
                ),
            )
        } else {
            worst_strict_parity = worst_strict_parity.max(parity[0]).max(parity[1]);
            (
                parity[0] <= 1.0 && parity[1] <= 1.0,
                format!("strict parity {:.4}/{:.4}", parity[0], parity[1]),
            )
        };
        if !passed {
            failing += 1;
            if first_failure.is_none() {
                first_failure = Some(format!("{name}: {detail}"));
            }
        }
    }
    if certified_names != CERTIFIED {
        return Err(format!(
            "certified channel set drifted: {certified_names:?} != {CERTIFIED:?}"
        ));
    }
    let mut result = QaResult::passed(ID)
        .requested_backend("cpu")
        .actual_backend("cpu")
        .reference("OpenCourant FRICT41 TYPE7 friction deck, vendor engines at /DT scales 0.0025 (quarter) and 0.00125 (eighth); full-density harvests retained in goldens")
        .reference_checksum(format!(
            "quarter-sha256:{};eighth-sha256:{}",
            checksum(COARSE_REFERENCE),
            checksum(FINE_REFERENCE)
        ))
        .dimension("3 Q4 shells (12 nodes, 72 DOF), TYPE7 slide contact plus Slide=2 plane rigid wall, 130 physical histories, END=0.001")
        .formulation("native fixed-step explicit shells (NPT=3 LAW2, IPLA=0 projection) with source-faithful TYPE7 quadratic-viscosity contact and rgwalp wall; finest-step parity plus ringing-residual certification and ledger audit")
        .tolerance("finest-step (7.8125e-11) parity <=1% weighted RMS (+1e-8 floor) against both vendor levels on the 125 temporally converged histories; the 5 ringing-residual histories (vendor temporal 1.61-1.88) certified with parity <= vendor temporal budget, peak error <=3% of vendor mean peak, native peak convergence <=1%; accounted ledger residual <=1e-4 of peak external work");
    result = result
        .metric("channels", names.len() as f64)
        .metric("failing_channels", failing as f64)
        .maximum("failing_channels", 0.0)
        .metric("certified_channels", certified_names.len() as f64)
        .minimum("certified_channels", CERTIFIED.len() as f64)
        .maximum("certified_channels", CERTIFIED.len() as f64)
        .metric("worst_strict_parity", worst_strict_parity)
        .maximum("worst_strict_parity", 1.0)
        .metric("worst_certified_parity_ratio", worst_certified_ratio)
        .maximum("worst_certified_parity_ratio", 1.0)
        .metric("worst_certified_peak_error", worst_peak_error)
        .maximum("worst_certified_peak_error", PEAK_ERROR_LIMIT)
        .metric("worst_certified_peak_convergence", worst_peak_convergence)
        .maximum("worst_certified_peak_convergence", PEAK_CONVERGENCE_LIMIT)
        .metric("worst_external_temporal", worst_external_temporal);
    for (i, level) in ["fine", "finest"].iter().enumerate() {
        result = result
            .metric(format!("{level}_end_time"), audits[i].end_time)
            .minimum(format!("{level}_end_time"), friction::END - 1e-12)
            .metric(
                format!("{level}_ledger_residual"),
                audits[i].ledger_residual,
            )
            .maximum(format!("{level}_ledger_residual"), LEDGER_LIMIT);
    }
    if failing > 0 {
        result.status = QaStatus::Failed;
        result.message = first_failure;
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        if result.message.is_none() {
            result.message = Some(error);
        }
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let references = [
        read_reference(COARSE_REFERENCE, COARSE_REFERENCE_SHA)?,
        read_reference(FINE_REFERENCE, FINE_REFERENCE_SHA)?,
    ];
    let (fine, finest) = rayon::join(
        || friction::solve(FINE_DT, OUTPUT_INTERVAL),
        || friction::solve(FINEST_DT, OUTPUT_INTERVAL),
    );
    let runs = [fine?, finest?];
    let natives = [mapped(&runs[0]), mapped(&runs[1])];
    if natives[0].channels.len() != CHANNEL_COUNT {
        return Err("mapped native channel count changed".into());
    }
    let audits = [audit(&runs[0]), audit(&runs[1])];
    compare(&natives, &references, &audits)
}

fn main() -> ExitCode {
    let result = run().unwrap_or_else(|error| QaResult::failed(ID, error));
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

    fn series(time: Vec<f64>, channels: Vec<(&str, Vec<f64>)>) -> Series {
        Series {
            time,
            channels: channels
                .into_iter()
                .map(|(n, v)| (n.to_string(), v))
                .collect(),
        }
    }

    fn audit_ok() -> Audit {
        Audit {
            end_time: friction::END,
            ledger_residual: 0.0,
        }
    }

    /// Strict channel "A" plus the five certified names. Certified
    /// references differ by 3% in amplitude (external temporal about
    /// 3); natives sit on the vendor mean with matching peaks.
    fn fixture(native_scale: f64, reference_spread: f64) -> ([Series; 2], [Series; 2]) {
        let t: Vec<f64> = (0..=200)
            .map(|i| i as f64 / 200.0 * friction::END)
            .collect();
        let smooth: Vec<f64> = t.iter().map(|x| 1.0 + x).collect();
        let wave: Vec<f64> = t
            .iter()
            .map(|x| (20.0 * std::f64::consts::PI * x / friction::END).sin())
            .collect();
        let scaled = |s: f64| wave.iter().map(|x| x * s).collect::<Vec<f64>>();
        let make = |certified: Vec<f64>| {
            let mut channels = vec![("A", smooth.clone())];
            for name in CERTIFIED {
                channels.push((name, certified.clone()));
            }
            series(t.clone(), channels)
        };
        let natives = [make(scaled(native_scale)), make(scaled(native_scale))];
        let references = [make(scaled(1.0)), make(scaled(reference_spread))];
        (natives, references)
    }

    #[test]
    fn budget_is_zero_for_identical_series_and_positive_for_shift() {
        let t: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
        let v: Vec<f64> = t.iter().map(|x| x * x).collect();
        assert_eq!(history_budget(&t, &v, &t, &v, 0.01), 0.0);
        let shifted: Vec<f64> = v.iter().map(|x| x + 0.1).collect();
        assert!(history_budget(&t, &shifted, &t, &v, 0.01) > 0.0);
    }

    #[test]
    fn retained_references_load_with_full_channel_set() {
        let coarse = read_reference(COARSE_REFERENCE, COARSE_REFERENCE_SHA).unwrap();
        let fine = read_reference(FINE_REFERENCE, FINE_REFERENCE_SHA).unwrap();
        assert_eq!(coarse.channels.len(), CHANNEL_COUNT);
        assert_eq!(fine.channels.len(), CHANNEL_COUNT);
        assert!(!coarse.channels.contains_key(UNMAPPED_REFERENCE));
        // External TH sampling ends one engine cycle before END.
        assert!((coarse.time[coarse.time.len() - 1] - friction::END).abs() < 2e-7);
        let tampered = [COARSE_REFERENCE, b"x"].concat();
        assert!(read_reference(&tampered, COARSE_REFERENCE_SHA).is_err());
    }

    #[test]
    fn vendor_mean_native_passes_and_corruption_is_rejected() {
        let (natives, references) = fixture(1.015, 1.03);
        let ok = compare(&natives, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(ok.status, QaStatus::Passed, "{:?}", ok.message);
        // Corrupt the strict channel at the finest level.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut("A").unwrap() {
            *v *= 1.2;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // Corrupt one certified channel well beyond the vendor scatter.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut(CERTIFIED[1]).unwrap() {
            *v *= 1.5;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // A certified peak 20% off the vendor mean must not certify
        // even though its history budget stays within the scatter.
        let (mut natives, references) = fixture(1.015, 1.3);
        for v in natives[1].channels.get_mut(CERTIFIED[3]).unwrap() {
            *v *= 1.2;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
    }

    #[test]
    fn certified_set_drift_is_an_error() {
        // References that self-converge everywhere leave no certified
        // channels: the recorded set must be re-derived, not bypassed.
        let (natives, references) = fixture(1.0, 1.0);
        assert!(compare(&natives, &references, &[audit_ok(), audit_ok()]).is_err());
    }
}
