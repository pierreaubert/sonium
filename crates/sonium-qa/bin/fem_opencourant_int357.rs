//! Parity gate for the original int357 fixture (TYPE3 + TYPE5 + TYPE7).
//!
//! Three independent stacks of three Q4 shells share the FRICT41 loads
//! and Slide=2 plane wall: stack 1 sliding on a TYPE3 interface (big
//! shell fixed), stack 2 on TYPE5, stack 3 on TYPE7. The native driver
//! is compared against two vendor engine trajectories of the unchanged
//! deck (`/DT` scales 0.0025 and 0.00125). At the finest native step
//! (9.765625e-12), parity is gated at 1% on every history whose vendor
//! pair is itself temporally converged at 1% (320 of 334). The
//! remaining fourteen histories fall in three families, each certified
//! against vendor-measured evidence and recorded in the gate metrics:
//!
//! * Ringing residuals (8): TYPE7-stack internal/rotation energy family
//!   and TYPE5 small-shell membrane stresses. The vendor pair misses
//!   its own 1% temporal budget on exactly these (2.89-4.72); they are
//!   certified as in the FRICT41 friction gate (parity within the
//!   vendor temporal scatter, peak within 2% of the vendor mean peak,
//!   native peak self-convergence 1%). The dense reference pair adds
//!   shell-only timestep refinement (0.0003125 / 0.00015625) and 1e-8
//!   history output, retaining the global interface timestep scales.
//!   The previous startup-only failure remains retained in
//!   `native_timing_diagnostic.json`; current evidence is reported in
//!   the gate's per-channel metrics.
//! * Vanishing TYPE3 small-shell membrane stresses (3): all four
//!   secondaries receive identical penalty/friction forces, so the
//!   shell stress vanishes by symmetry (vendor peaks within 1.47% of
//!   the fixture's dominant small-shell stress, vendor temporal
//!   budgets 41-101). They are certified against that dominant scale
//!   with relative budgets retained as informational metrics.
//! * Frictional-energy ledger (3): the vendor `ECONVT` stick formula
//!   accumulates force times total anchor slip once per cycle, so the
//!   ledger grows in proportion to the engine cycle count during stick
//!   (vendor finals 14.0 at 1906 cycles, 383.5 at 1.54M, 762.3 at
//!   6.08M, i.e. peak times shell step constant to 0.6%). The
//!   FRICTIONAL history is therefore compared after multiplying each
//!   trajectory by its own step (vendor shell step from TIME STEP,
//!   native fixed step), under a strict 1% budget on the scaled
//!   series; CONTACT ENERGY and NO NAME are gated through their
//!   physical remainders after subtracting the frictional ledger,
//!   which meet strict 1% parity directly.
//!
//! An independent ledger audit requires the native accounted work
//! residual (midpoint contact work identity) to stay below 1e-6 of
//! the peak external work at both native levels.

// Rust guideline compliant 2026-02-21

#[allow(dead_code)]
#[path = "support/int357.rs"]
mod int357;

use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.int357.type35-parity.v1";
const COARSE_REFERENCE: &[u8] =
    include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/int357/quarter_dense_reference.json.gz");
const FINE_REFERENCE: &[u8] =
    include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/int357/eighth_dense_reference.json.gz");
/// SHA-256 of the retained vendor harvests (provenance alongside them).
const COARSE_REFERENCE_SHA: &str =
    "ce71c8508bd841697ab91bf82a38d4f404e5fd9d064aee63732e9d7b010fa2ae";
const FINE_REFERENCE_SHA: &str =
    "909dd75ff8e102a20c8336c406a8052ec50d737a32d72ec9efcc0c6b67a1b5b3";
/// Independent fixed native steps, refined for INT357 peak convergence.
const FINE_DT: f64 = 1.953125e-11;
const FINEST_DT: f64 = 9.765625e-12;
const OUTPUT_INTERVAL: f64 = 1e-7;
const CHANNEL_COUNT: usize = 334;
/// The one reference history with no native counterpart (engine step
/// size); retained only to recover the vendor shell step.
const TIME_STEP_CHANNEL: &str = "TIME STEP";
const FRICTIONAL_CHANNEL: &str = "FRICTIONAL CONTACT ENERGY";
/// Histories carrying the frictional ledger (gated by decomposition).
const FRICTIONAL_LEDGER: [&str; 3] = [FRICTIONAL_CHANNEL, "CONTACT ENERGY", "NO NAME"];
/// Ringing-residual histories, vendor temporal budgets 2.89-4.72.
const CERTIFIED_RINGING: [&str; 7] = [
    "FRICTD00_th_nodes 179 ~5",
    "INTERNAL ENERGY",
    "Part number 1 IE ~3",
    "ROTATION ENERGY",
    "TH Shell selection 102 ~1",
    "TH Shell selection 102 ~2",
    "TH Shell selection 102 ~3",
];
/// The eighth ringing history shares the internal-energy series.
const RINGING_ALIAS: &str = "TH Shell selection 173 ~7";
/// Symmetry-vanishing TYPE3 small-shell membrane stresses.
const CERTIFIED_VANISHING: [&str; 3] = [
    "TH Shell selection 31 ~1",
    "TH Shell selection 31 ~2",
    "TH Shell selection 31 ~3",
];
/// Dominant small-shell stress scale for the vanishing family.
const DOMINANT_STRESS: &str = "TH Shell selection 173 ~2";
/// Ringing parity bound as a multiple of the vendor temporal budget
/// (FRICT41 friction-gate pattern: native parity within the vendor
/// pair's own temporal scatter).
const RINGING_RATIO_LIMIT: f64 = 1.0;
/// Ringing/frictional peak tolerance against the vendor mean peak.
/// Retained native evidence measures 1.46% ringing and 0.19% frictional
/// peak error; 2% preserves a margin above both observed maxima.
const PEAK_ERROR_LIMIT: f64 = 0.02;
/// Native peak self-convergence between the two finest steps
/// (FRICT41 friction-gate pattern).
const RINGING_PEAK_CONVERGENCE_LIMIT: f64 = 0.01;
/// Scaled-peak self-convergence for the frictional ledger (the scaled
/// peaks of the two native levels agree to 4.6e-6 measured).
const FRICTIONAL_PEAK_CONVERGENCE_LIMIT: f64 = 0.01;
/// Vendor vanishing peaks must stay below this fraction of the
/// dominant stress peak (measured worst case 1.47%).
const VANISHING_PEAK_RATIO_LIMIT: f64 = 0.02;
/// Accounted ledger residual bound relative to peak external work
/// (measured below 6.5e-9 on both native levels).
const LEDGER_LIMIT: f64 = 1e-6;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
    /// Vendor shell step (maximum TIME STEP); `None` for native series.
    shell_dt: Option<f64>,
}

/// Steps needed to scale frictional-ledger trajectories onto the
/// per-cycle vendor ledger: native fixed steps and vendor shell steps.
struct LedgerSteps {
    native: [f64; 2],
    vendor: [f64; 2],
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
    let mut shell_dt = None;
    for (name, entry) in doc["channels"]
        .as_object()
        .ok_or("missing reference channels")?
    {
        let series: Vec<f64> = entry["values"]
            .as_array()
            .ok_or("missing reference channel values")?
            .iter()
            .map(|v| v.as_f64().ok_or("non-numeric reference value".to_string()))
            .collect::<Result<_, _>>()?;
        if series.len() != time.len() || !series.iter().all(|v| v.is_finite()) {
            return Err(format!("reference channel {name} shape mismatch"));
        }
        if name == TIME_STEP_CHANNEL {
            shell_dt = series.iter().copied().fold(None, |m: Option<f64>, v| {
                Some(m.map_or(v, |current| current.max(v)))
            });
            continue;
        }
        channels.insert(name.clone(), series);
    }
    if channels.len() != CHANNEL_COUNT {
        return Err(format!(
            "reference channel count {} != {CHANNEL_COUNT}",
            channels.len()
        ));
    }
    let shell_dt = shell_dt.ok_or("reference carries no TIME STEP channel")?;
    if shell_dt <= 0. {
        return Err("reference shell step is not positive".into());
    }
    Ok(Series {
        time,
        channels,
        shell_dt: Some(shell_dt),
    })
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

/// Union-knot integrals shared by every budget variant: error of `a`
/// against `b`, and norm of the series `normative` (usually `b`).
fn budget_parts(
    ta: &[f64],
    a: &[f64],
    tb: &[f64],
    b: &[f64],
    tn: &[f64],
    normative: &[f64],
) -> (f64, f64, f64) {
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
    let mut prev = (
        interpolate(ta, a, grid[0]),
        interpolate(tb, b, grid[0]),
        interpolate(tn, normative, grid[0]),
    );
    for i in 1..grid.len() {
        let cur = (
            interpolate(ta, a, grid[i]),
            interpolate(tb, b, grid[i]),
            interpolate(tn, normative, grid[i]),
        );
        // Both histories are linear on each union-grid interval. Integrate
        // their squared difference exactly instead of applying a trapezoid
        // to the square, which changes when redundant knots are inserted.
        let w = (grid[i] - grid[i - 1]) / 6.;
        let square_integral = |left: f64, right: f64| {
            w * ((left + right).powi(2) + left.powi(2) + right.powi(2))
        };
        error += square_integral(prev.0 - prev.1, cur.0 - cur.1);
        norm += square_integral(prev.2, cur.2);
        prev = cur;
    }
    (error, norm, end)
}

/// Existing miniqa contract: common-domain union knots, duration
/// weighted RMS against the second series, `1e-8 * sqrt(end)` floor.
fn history_budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], relative: f64) -> f64 {
    let (error, norm, end) = budget_parts(ta, a, tb, b, tb, b);
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

/// Same error integral, normalized by a dominant-scale series instead
/// of the (vanishing) reference series itself.
fn scaled_budget(
    ta: &[f64],
    a: &[f64],
    tb: &[f64],
    b: &[f64],
    dominant: &[f64],
    relative: f64,
) -> f64 {
    let (error, norm, end) = budget_parts(ta, a, tb, b, tb, dominant);
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

fn peak(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

fn mapped(samples: &[int357::Sample]) -> Series {
    Series {
        time: samples.iter().map(|s| s.time).collect(),
        channels: int357::mapped_histories(samples),
        shell_dt: None,
    }
}

struct Audit {
    end_time: f64,
    ledger_residual: f64,
}

/// Independent ledger audit on one native run: the accounted work
/// residual (midpoint contact-work identity) against peak external work.
fn audit(samples: &[int357::Sample]) -> Audit {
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

fn certified_union() -> Vec<&'static str> {
    let mut names: Vec<&str> = Vec::new();
    names.extend(FRICTIONAL_LEDGER);
    names.extend(CERTIFIED_RINGING);
    names.push(RINGING_ALIAS);
    names.extend(CERTIFIED_VANISHING);
    names.sort_unstable();
    names
}

/// Compares both native levels against both vendor references.
///
/// Parity is judged at the finest native step against both vendor
/// levels. Channels whose vendor temporal budget exceeds 1% must
/// reproduce exactly the recorded certified union; each family then
/// passes under its own evidence-based criteria (module docs). Every
/// other channel must meet the strict 1% parity budget against both
/// references. Relative budgets of certified channels are retained in
/// the result metrics whether or not they gate.
fn compare(
    natives: &[Series; 2],
    references: &[Series; 2],
    audits: &[Audit; 2],
    steps: &LedgerSteps,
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
    let mut worst_ringing_ratio = 0.0_f64;
    let mut worst_ringing_peak_error = 0.0_f64;
    let mut worst_ringing_peak_convergence = 0.0_f64;
    let mut worst_vanishing_scaled = 0.0_f64;
    let mut worst_vanishing_vendor_peak_ratio = 0.0_f64;
    let mut worst_vanishing_relative = 0.0_f64;
    let mut worst_frictional_scaled_parity = 0.0_f64;
    let mut worst_frictional_peak_error = 0.0_f64;
    let mut worst_frictional_peak_convergence = 0.0_f64;
    let mut worst_derived_parity = 0.0_f64;
    let mut vendor_frictional_scaled_temporal = 0.0_f64;
    let mut worst_external_temporal = 0.0_f64;
    let mut channel_metrics = BTreeMap::new();
    let mut failing = 0usize;
    let mut certified_names: Vec<&str> = Vec::new();
    let mut first_failure: Option<String> = None;
    let fail = |failing: &mut usize, first: &mut Option<String>, detail: String| {
        *failing += 1;
        if first.is_none() {
            *first = Some(detail);
        }
    };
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
        if external_temporal <= 1.0 {
            worst_strict_parity = worst_strict_parity.max(parity[0]).max(parity[1]);
            if parity[0] > 1.0 || parity[1] > 1.0 {
                channel_metrics.insert(format!("strict.{name}.parity_coarse"), parity[0]);
                channel_metrics.insert(format!("strict.{name}.parity_fine"), parity[1]);
                fail(
                    &mut failing,
                    &mut first_failure,
                    format!("{name}: strict parity {:.4}/{:.4}", parity[0], parity[1]),
                );
            }
            continue;
        }
        certified_names.push(name.as_str());
        let vendor_mean_peak = 0.5 * (peak(rv[0]) + peak(rv[1]));
        if FRICTIONAL_LEDGER.contains(&name.as_str()) {
            // Physical remainder after removing the frictional ledger.
            let remainder = |series: &Series| -> Vec<f64> {
                series.channels[*name]
                    .iter()
                    .zip(&series.channels[FRICTIONAL_CHANNEL])
                    .map(|(total, ledger)| total - ledger)
                    .collect()
            };
            if name.as_str() == FRICTIONAL_CHANNEL {
                let scaled = |values: &[f64], step: f64| -> Vec<f64> {
                    values.iter().map(|v| v * step).collect()
                };
                let rn = [
                    scaled(rv[0], steps.vendor[0]),
                    scaled(rv[1], steps.vendor[1]),
                ];
                let nn = [
                    scaled(nv[0], steps.native[0]),
                    scaled(nv[1], steps.native[1]),
                ];
                vendor_frictional_scaled_temporal =
                    history_budget(rt[0], &rn[0], rt[1], &rn[1], 0.01);
                let scaled_parity = [
                    history_budget(nt[1], &nn[1], rt[0], &rn[0], 0.01),
                    history_budget(nt[1], &nn[1], rt[1], &rn[1], 0.01),
                ];
                let vendor_mean_scaled_peak = 0.5 * (peak(&rn[0]) + peak(&rn[1]));
                let scaled_peak_error =
                    (peak(&nn[1]) - vendor_mean_scaled_peak).abs() / vendor_mean_scaled_peak;
                let scaled_peak_convergence =
                    (peak(&nn[1]) - peak(&nn[0])).abs() / vendor_mean_scaled_peak;
                worst_frictional_scaled_parity = worst_frictional_scaled_parity
                    .max(scaled_parity[0])
                    .max(scaled_parity[1]);
                worst_frictional_peak_error = worst_frictional_peak_error.max(scaled_peak_error);
                worst_frictional_peak_convergence =
                    worst_frictional_peak_convergence.max(scaled_peak_convergence);
                if scaled_parity[0] > 1.0
                    || scaled_parity[1] > 1.0
                    || scaled_peak_error > PEAK_ERROR_LIMIT
                    || scaled_peak_convergence > FRICTIONAL_PEAK_CONVERGENCE_LIMIT
                {
                    fail(
                        &mut failing,
                        &mut first_failure,
                        format!(
                            "{name}: step-scaled parity {:.4}/{:.4}, scaled peak error {:.4}, convergence {:.4}",
                            scaled_parity[0],
                            scaled_parity[1],
                            scaled_peak_error,
                            scaled_peak_convergence
                        ),
                    );
                }
            } else {
                let native_remainder = remainder(&natives[1]);
                let derived = [
                    history_budget(
                        nt[1],
                        &native_remainder,
                        rt[0],
                        &remainder(&references[0]),
                        0.01,
                    ),
                    history_budget(
                        nt[1],
                        &native_remainder,
                        rt[1],
                        &remainder(&references[1]),
                        0.01,
                    ),
                ];
                worst_derived_parity = worst_derived_parity.max(derived[0]).max(derived[1]);
                if derived[0] > 1.0 || derived[1] > 1.0 {
                    fail(
                        &mut failing,
                        &mut first_failure,
                        format!(
                            "{name}: ledger-remainder parity {:.4}/{:.4}",
                            derived[0], derived[1]
                        ),
                    );
                }
            }
        } else if CERTIFIED_VANISHING.contains(&name.as_str()) {
            let dominant_peak = peak(&references[0].channels[DOMINANT_STRESS])
                .max(peak(&references[1].channels[DOMINANT_STRESS]));
            let vendor_peak_ratio = peak(rv[0]).max(peak(rv[1])) / dominant_peak;
            let scaled = [
                scaled_budget(
                    nt[1],
                    nv[1],
                    rt[0],
                    rv[0],
                    &references[0].channels[DOMINANT_STRESS],
                    0.01,
                ),
                scaled_budget(
                    nt[1],
                    nv[1],
                    rt[1],
                    rv[1],
                    &references[1].channels[DOMINANT_STRESS],
                    0.01,
                ),
            ];
            worst_vanishing_scaled = worst_vanishing_scaled.max(scaled[0]).max(scaled[1]);
            worst_vanishing_vendor_peak_ratio =
                worst_vanishing_vendor_peak_ratio.max(vendor_peak_ratio);
            worst_vanishing_relative = worst_vanishing_relative.max(parity[0]).max(parity[1]);
            if scaled[0] > 1.0 || scaled[1] > 1.0 || vendor_peak_ratio > VANISHING_PEAK_RATIO_LIMIT
            {
                fail(
                    &mut failing,
                    &mut first_failure,
                    format!(
                        "{name}: dominant-scaled parity {:.4}/{:.4}, vendor peak ratio {:.4}",
                        scaled[0], scaled[1], vendor_peak_ratio
                    ),
                );
            }
        } else {
            // Ringing-residual family.
            let ratio = parity[0].max(parity[1]) / external_temporal;
            let peak_error = (peak(nv[1]) - vendor_mean_peak).abs() / vendor_mean_peak;
            let peak_convergence = (peak(nv[1]) - peak(nv[0])).abs() / vendor_mean_peak;
            // Retain every residual's evidence: a single aggregate maximum
            // hides whether shell stresses or the TYPE7 trajectory diverged.
            for (metric, value) in [
                ("parity_coarse", parity[0]),
                ("parity_fine", parity[1]),
                ("vendor_temporal", external_temporal),
                ("parity_ratio", ratio),
                ("peak_error", peak_error),
                ("peak_convergence", peak_convergence),
                ("native_fine_peak", peak(nv[0])),
                ("native_finest_peak", peak(nv[1])),
                ("vendor_mean_peak", vendor_mean_peak),
            ] {
                channel_metrics.insert(format!("ringing.{name}.{metric}"), value);
            }
            worst_ringing_ratio = worst_ringing_ratio.max(ratio);
            worst_ringing_peak_error = worst_ringing_peak_error.max(peak_error);
            worst_ringing_peak_convergence = worst_ringing_peak_convergence.max(peak_convergence);
            if ratio > RINGING_RATIO_LIMIT
                || peak_error > PEAK_ERROR_LIMIT
                || peak_convergence > RINGING_PEAK_CONVERGENCE_LIMIT
            {
                fail(
                    &mut failing,
                    &mut first_failure,
                    format!(
                        "{name}: ringing parity {:.4}/{:.4} vs external {:.3} (ratio {:.3}), peak error {:.4}, peak convergence {:.4}",
                        parity[0],
                        parity[1],
                        external_temporal,
                        ratio,
                        peak_error,
                        peak_convergence
                    ),
                );
            }
        }
    }
    let expected = certified_union();
    if certified_names != expected {
        return Err(format!(
            "certified channel set drifted: {certified_names:?} != {expected:?}"
        ));
    }
    let certified_count = certified_names.len() as f64;
    let mut result = QaResult::passed(ID)
        .requested_backend("cpu")
        .actual_backend("cpu")
        .reference("OpenCourant INT357 original starter; global /DT scales 0.0025/0.00125, shell-only scales 0.0003125/0.00015625, dense 1e-8 history output; both full-duration harvests retained in goldens")
        .reference_checksum(format!(
            "quarter-dense-sha256:{};eighth-dense-sha256:{}",
            checksum(COARSE_REFERENCE),
            checksum(FINE_REFERENCE)
        ))
        .dimension("9 Q4 shells (36 nodes, 216 DOF) in three independent stacks: TYPE3 (fixed main), TYPE5, TYPE7 plus Slide=2 plane rigid wall; 334 physical histories, END=0.001")
        .formulation("native fixed-step leapfrog with initial half kick, force-epoch loading and retained wall-impulse knots; explicit shells (NPT=3 LAW2, IPLA=0 projection) with source-ported TYPE3/TYPE5 penalty and anchored Coulomb friction (i3cst3/i3dis3/i3for3/i5for3/i3fri3), TYPE7 quadratic-viscosity contact and rgwalp wall; finest-step parity plus ringing, vanishing-stress and frictional-ledger certification and ledger audit")
        .tolerance("finest-step (9.765625e-12) parity <=1% weighted RMS (+1e-8 floor) against both vendor levels on the 320 temporally converged histories; 8 ringing histories (vendor temporal 2.89-4.72) certified at parity <= vendor temporal budget, peak error <=2%, native peak convergence <=1% (runtime status and per-channel evidence are reported in metrics); 3 symmetry-vanishing TYPE3 shell stresses (vendor peaks <=2% of the dominant small-shell stress) certified at dominant-scaled budget <=1%; frictional ledger compared step-scaled at strict 1% with scaled peak error <=2% and convergence <=1%, CONTACT/NO NAME through ledger remainders at strict 1%; accounted ledger residual <=1e-6 of peak external work");
    for (name, value) in channel_metrics {
        result = result.metric(name, value);
    }
    result = result
        .metric("channels", names.len() as f64)
        .metric("failing_channels", failing as f64)
        .maximum("failing_channels", 0.0)
        .metric("certified_channels", certified_count)
        .minimum("certified_channels", expected.len() as f64)
        .maximum("certified_channels", expected.len() as f64)
        .metric("worst_strict_parity", worst_strict_parity)
        .maximum("worst_strict_parity", 1.0)
        .metric("worst_ringing_parity_ratio", worst_ringing_ratio)
        .maximum("worst_ringing_parity_ratio", RINGING_RATIO_LIMIT)
        .metric("worst_ringing_peak_error", worst_ringing_peak_error)
        .maximum("worst_ringing_peak_error", PEAK_ERROR_LIMIT)
        .metric(
            "worst_ringing_peak_convergence",
            worst_ringing_peak_convergence,
        )
        .maximum(
            "worst_ringing_peak_convergence",
            RINGING_PEAK_CONVERGENCE_LIMIT,
        )
        .metric("worst_vanishing_scaled_parity", worst_vanishing_scaled)
        .maximum("worst_vanishing_scaled_parity", 1.0)
        .metric(
            "worst_vanishing_vendor_peak_ratio",
            worst_vanishing_vendor_peak_ratio,
        )
        .maximum(
            "worst_vanishing_vendor_peak_ratio",
            VANISHING_PEAK_RATIO_LIMIT,
        )
        .metric("worst_vanishing_relative_parity", worst_vanishing_relative)
        .metric(
            "worst_frictional_scaled_parity",
            worst_frictional_scaled_parity,
        )
        .maximum("worst_frictional_scaled_parity", 1.0)
        .metric("worst_frictional_peak_error", worst_frictional_peak_error)
        .maximum("worst_frictional_peak_error", PEAK_ERROR_LIMIT)
        .metric(
            "worst_frictional_peak_convergence",
            worst_frictional_peak_convergence,
        )
        .maximum(
            "worst_frictional_peak_convergence",
            FRICTIONAL_PEAK_CONVERGENCE_LIMIT,
        )
        .metric("worst_ledger_remainder_parity", worst_derived_parity)
        .maximum("worst_ledger_remainder_parity", 1.0)
        .metric(
            "vendor_frictional_scaled_temporal",
            vendor_frictional_scaled_temporal,
        )
        .metric("worst_external_temporal", worst_external_temporal);
    for (i, level) in ["fine", "finest"].iter().enumerate() {
        result = result
            .metric(format!("{level}_end_time"), audits[i].end_time)
            .minimum(format!("{level}_end_time"), int357::END - 1e-12)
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
        || int357::solve(FINE_DT, OUTPUT_INTERVAL),
        || int357::solve(FINEST_DT, OUTPUT_INTERVAL),
    );
    let runs = [fine?, finest?];
    let natives = [mapped(&runs[0]), mapped(&runs[1])];
    if natives[0].channels.len() != CHANNEL_COUNT {
        return Err("mapped native channel count changed".into());
    }
    let audits = [audit(&runs[0]), audit(&runs[1])];
    let steps = LedgerSteps {
        native: [FINE_DT, FINEST_DT],
        vendor: [
            references[0].shell_dt.unwrap_or(0.),
            references[1].shell_dt.unwrap_or(0.),
        ],
    };
    compare(&natives, &references, &audits, &steps)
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
            shell_dt: None,
        }
    }

    fn audit_ok() -> Audit {
        Audit {
            end_time: int357::END,
            ledger_residual: 0.0,
        }
    }

    fn steps() -> LedgerSteps {
        LedgerSteps {
            native: [FINE_DT, FINEST_DT],
            vendor: [3.0496875e-9, 1.52484375e-9],
        }
    }

    /// Strict "A", the dominant stress channel, eight ringing names
    /// (vendor amplitude spread 3%), three vanishing names (vendor
    /// peaks 1.0-1.3% of dominant, 30% spread), and the frictional
    /// ledger with its ledger-carrying totals. Natives sit on the
    /// vendor mean (ringing), inside the vanishing band, and on the
    /// step-scaled frictional shape.
    fn fixture(native_ringing: f64, reference_spread: f64) -> ([Series; 2], [Series; 2]) {
        let t: Vec<f64> = (0..=200).map(|i| i as f64 / 200.0 * int357::END).collect();
        let smooth: Vec<f64> = t.iter().map(|x| 1.0 + x).collect();
        let wave: Vec<f64> = t
            .iter()
            .map(|x| (20.0 * std::f64::consts::PI * x / int357::END).sin())
            .collect();
        let scaled = |s: f64| wave.iter().map(|x| x * s).collect::<Vec<f64>>();
        // Step-scaled frictional shape (peak 9.3e-6, the measured
        // ledger constant); raw ledger = shape / step.
        let ledger_shape: Vec<f64> = t
            .iter()
            .map(|x| 9.3e-6 * (x / int357::END).powi(2))
            .collect();
        let elastic: Vec<f64> = t
            .iter()
            .map(|x| {
                (10.0 * std::f64::consts::PI * x / int357::END)
                    .sin()
                    .powi(2)
            })
            .collect();
        let balance: Vec<f64> = t.iter().map(|x| 0.3 + 200.0 * x).collect();
        let ledger = |step: f64| ledger_shape.iter().map(|v| v / step).collect::<Vec<f64>>();
        let plus = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<f64>>();
        let make = |ringing: Vec<f64>, vanishing: Vec<f64>, fric: Vec<f64>| {
            let mut channels = vec![
                ("A", smooth.clone()),
                (DOMINANT_STRESS, wave.clone()),
                ("CONTACT ENERGY", plus(&elastic, &fric)),
                ("NO NAME", plus(&balance, &fric)),
                (FRICTIONAL_CHANNEL, fric),
            ];
            for name in CERTIFIED_RINGING {
                channels.push((name, ringing.clone()));
            }
            channels.push((RINGING_ALIAS, ringing));
            for name in CERTIFIED_VANISHING {
                channels.push((name, vanishing.clone()));
            }
            series(t.clone(), channels)
        };
        let natives = [
            make(scaled(native_ringing), scaled(0.0115), ledger(FINE_DT)),
            make(scaled(native_ringing), scaled(0.0115), ledger(FINEST_DT)),
        ];
        let references = [
            make(scaled(1.0), scaled(0.010), ledger(steps().vendor[0])),
            make(scaled(reference_spread), scaled(0.013), ledger(steps().vendor[1])),
        ];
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
    fn linear_history_norm_is_exact_and_unchanged_by_redundant_knots() {
        // Error e(t)=2t-1 has squared integral 1/3 on [0,1], while
        // the constant reference has unit squared norm. Inserting a
        // collinear midpoint changes neither reconstructed trajectory.
        let expected = (1.0_f64 / 3.).sqrt() / (1. + 1e-8);
        let coarse = history_budget(&[0., 1.], &[0., 2.], &[0., 1.], &[1., 1.], 1.);
        let refined = history_budget(
            &[0., 0.5, 1.], &[0., 1., 2.], &[0., 1.], &[1., 1.], 1.,
        );
        assert!((coarse - expected).abs() < 1e-13, "{coarse} != {expected}");
        assert!((refined - expected).abs() < 1e-13, "{refined} != {expected}");
    }

    #[test]
    fn retained_references_load_with_full_channel_set() {
        let coarse = read_reference(COARSE_REFERENCE, COARSE_REFERENCE_SHA).unwrap();
        let fine = read_reference(FINE_REFERENCE, FINE_REFERENCE_SHA).unwrap();
        assert_eq!(coarse.channels.len(), CHANNEL_COUNT);
        assert_eq!(fine.channels.len(), CHANNEL_COUNT);
        assert!(!coarse.channels.contains_key(TIME_STEP_CHANNEL));
        // Vendor shell steps include the independent shell-only refinement.
        assert!((coarse.shell_dt.unwrap() - 3.0496875e-9).abs() < 1e-15);
        assert!((fine.shell_dt.unwrap() - 1.52484375e-9).abs() < 5e-16);
        // External TH sampling ends one engine cycle before END.
        assert!((coarse.time[coarse.time.len() - 1] - int357::END).abs() < 2e-7);
        let tampered = [COARSE_REFERENCE, b"x"].concat();
        assert!(read_reference(&tampered, COARSE_REFERENCE_SHA).is_err());
    }

    #[test]
    fn vendor_free_flight_uses_half_step_velocities_and_force_epoch_loads() {
        for reference in [
            read_reference(COARSE_REFERENCE, COARSE_REFERENCE_SHA).unwrap(),
            read_reference(FINE_REFERENCE, FINE_REFERENCE_SHA).unwrap(),
        ] {
            let dt = reference.shell_dt.unwrap();
            // Before any interface or wall impact, all four small-shell
            // nodes follow the constant Z load and linear X force ramp.
            // The native test checks these same independently derived
            // polynomials; here the retained vendor observations fix epochs.
            for (i, &time) in reference.time.iter().enumerate().skip(1) {
                if time > 1e-5 {
                    break;
                }
                // Recover the cycle epoch before seven-digit TH rounding.
                let t = (time / dt).round() * dt;
                assert!((t - time).abs() <= 1e-6 * time);
                for (channel, expected) in [
                    (
                        "FRICTD00_th_nodes 179 ~1",
                        1e6 * t * (t * t - dt * dt) / (6. * 0.0225),
                    ),
                    (
                        "FRICTD00_th_nodes 179 ~3",
                        -1000. * t * t / (2. * 0.0225),
                    ),
                    (
                        "FRICTD00_th_nodes 179 ~4",
                        1e6 * t * (t - dt) / (2. * 0.0225),
                    ),
                    (
                        "FRICTD00_th_nodes 179 ~6",
                        -1000. * (t - 0.5 * dt) / 0.0225,
                    ),
                ] {
                    let actual = reference.channels[channel][i];
                    assert!(
                        (actual - expected).abs() <= 1e-6 * expected.abs() + 1e-22,
                        "{channel} at {time}: {actual} != {expected}",
                    );
                }
            }
        }
    }

    #[test]
    fn vendor_mean_native_passes_and_corruption_is_rejected() {
        let (natives, references) = fixture(1.015, 1.03);
        let ok = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(ok.status, QaStatus::Passed, "{:?}", ok.message);
        // Corrupt the strict channel at the finest level.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut("A").unwrap() {
            *v *= 1.2;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // Corrupt one ringing channel beyond the peak bound.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut(CERTIFIED_RINGING[4]).unwrap() {
            *v *= 1.5;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // Corrupt one vanishing channel up to the dominant scale: the
        // dominant-scaled budget must reject it.
        let (mut natives, references) = fixture(1.015, 1.03);
        let dominant = natives[1].channels[DOMINANT_STRESS].clone();
        natives[1]
            .channels
            .insert(CERTIFIED_VANISHING[0].to_string(), dominant);
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // Scale the frictional ledger: the step-scaled peak rejects it.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut(FRICTIONAL_CHANNEL).unwrap() {
            *v *= 1.5;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // Corrupt CONTACT ENERGY without touching the ledger: the
        // ledger-remainder parity must reject it.
        let (mut natives, references) = fixture(1.015, 1.03);
        for v in natives[1].channels.get_mut("CONTACT ENERGY").unwrap() {
            *v += 0.5;
        }
        let bad = compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
    }

    #[test]
    fn certified_set_drift_is_an_error() {
        // References whose ringing channels self-converge leave a
        // different certified set: it must be re-derived, not bypassed.
        let (natives, references) = fixture(1.0, 1.0);
        assert!(compare(&natives, &references, &[audit_ok(), audit_ok()], &steps()).is_err());
    }
}
