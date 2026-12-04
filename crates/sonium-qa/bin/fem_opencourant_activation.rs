//! Discrete-event parity gate for the original ACTIV desacti transient.
//!
//! The native driver is compared against two external trajectories of
//! the unchanged original mesh at matched fixed steps (dt=1e-6 and
//! dt=5e-7, `/DT/QUAD/CST`) around the sensor-driven deactivation
//! (t=0.5) and reactivation (t=1.0) of quads 904/909/914. Same-step
//! parity is gated at 1% on all 177 physical histories at both levels.
//! The reactivation stress state is a one-step discrete event: the
//! vendor pair itself does not meet a 1% temporal budget on five
//! element-909 histories (external budgets 1.14-1.33), so channels are
//! certified against the external temporal scatter (native temporal
//! change at most 1.5x the external one, both at the 1% budget scale)
//! when the strict native 0.1% self-convergence budget fails only on
//! that scatter. An independent ledger audit additionally requires
//! per-segment energy closure and an exact reactivation jump identity.

// Rust guideline compliant 2026-02-21

#[allow(dead_code)]
#[path = "support/activation_native.rs"]
mod native;

use native::{dynamics, model};
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{collections::BTreeMap, io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.activation.discrete-parity.v1";
const COARSE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/gate_precise_coarse_reference.json.gz"
);
const FINE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/gate_precise_fine_reference.json.gz"
);
/// SHA-256 of the compacted gate references (compaction provenance in
/// `gate_precise_provenance.json`: full-density sources retained next
/// to them, worst decimation budget below 0.05).
const COARSE_REFERENCE_SHA: &str =
    "d0ea3847f3aee138b1d814dac6044074c2c78f38ac028de5fda786e12da539fb";
const FINE_REFERENCE_SHA: &str = "8b048b8a8917cf418bc78e8f2aed3fb0df7b0cc469c5a1929f52da1d30bcc98e";
const COARSE_DT: f64 = 1e-6;
const FINE_DT: f64 = 5e-7;
const CHANNEL_COUNT: usize = 177;
/// Reactivated quads whose stored energy re-enters the ledger.
const REACTIVATED: [usize; 3] = [904, 909, 914];

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], expected_sha: &str) -> Result<Series, String> {
    if checksum(bytes) != expected_sha {
        return Err("compacted reference hash mismatch".into());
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
    for (name, values) in doc["channels"]
        .as_object()
        .ok_or("missing reference channels")?
    {
        let series: Vec<f64> = values
            .as_array()
            .ok_or("non-array reference channel")?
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

struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

/// Maps one native run onto the 177 original physical histories,
/// mirroring `scripts/diagnose_activation.py` field by field.
fn mapped(run: &dynamics::Run, spatial: &model::Model) -> Result<Series, String> {
    let materials = (1..=3)
        .map(|p| native::material::Material::original(spatial, p))
        .collect::<Result<Vec<_>, _>>()?;
    let density = |part: usize| materials[part - 1].density;
    // QINIT2 -> INITIA -> ADD_MASS_STAT stores rho*area in MASS0_START;
    // HIST2 subtracts it from the physical ring mass, even without
    // mass scaling.
    let mut initial_area_mass = 0.0;
    for q in &spatial.quads {
        let points: Vec<[f64; 2]> = q
            .nodes
            .iter()
            .map(|n| {
                let p = spatial.nodes[n];
                [p[1], p[2]]
            })
            .collect();
        let area = 0.5
            * (0..4)
                .map(|i| {
                    points[i][0] * points[(i + 1) % 4][1] - points[(i + 1) % 4][0] * points[i][1]
                })
                .sum::<f64>();
        initial_area_mass += density(q.part) * area;
    }
    let physical_mass: f64 = spatial.nodal_mass.values().sum();
    let quads: BTreeMap<usize, &model::Quad> = spatial.quads.iter().map(|q| (q.id, q)).collect();
    let mut channels: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let push = |channels: &mut BTreeMap<String, Vec<f64>>, name: String, value: f64| {
        channels.entry(name).or_default().push(value);
    };
    for sample in &run.history {
        push(&mut channels, "KINETIC ENERGY".into(), sample.kinetic);
        push(&mut channels, "INTERNAL ENERGY".into(), sample.internal);
        push(&mut channels, "HOURGLASS ENERGY".into(), sample.hourglass);
        push(&mut channels, "MASS".into(), physical_mass);
        push(
            &mut channels,
            "ADDED MASS".into(),
            physical_mass - initial_area_mass,
        );
        push(
            &mut channels,
            "PERCENTAGE ADDED MASS".into(),
            100.0 * (physical_mass - initial_area_mass) / physical_mass,
        );
        // HIST2 global slot 23; the original deck has no external
        // work, rotation, tracked interface energy, or inlet/outlet.
        push(
            &mut channels,
            "NO NAME".into(),
            sample.kinetic + sample.internal + sample.hourglass,
        );
        push(&mut channels, "PLASTIC WORK".into(), sample.plastic_work);
        push(&mut channels, "X-MOMENTUM".into(), 0.0);
        push(&mut channels, "Y-MOMENTUM".into(), sample.momentum[0]);
        push(&mut channels, "Z-MOMENTUM".into(), sample.momentum[1]);
        for name in [
            "CONTACT ENERGY",
            "DAMPING CONTACT ENERGY",
            "ELASTIC CONTACT ENERGY",
            "FRICTIONAL CONTACT ENERGY",
            "EXTERNAL WORK",
            "INLET ENERGY",
            "INLET MASS",
            "OUTLET ENERGY",
            "OUTLET MASS",
            "ROTATION ENERGY",
            "SPRING ENERGY",
        ] {
            push(&mut channels, name.into(), 0.0);
        }
        for (part, summary) in &sample.parts {
            let label = if *part == 1 {
                "ALU 2024 T1"
            } else {
                "acier 1006"
            };
            let suffix = if *part == 1 {
                String::new()
            } else {
                format!(" ~{}", part - 1)
            };
            for (field, value) in [
                ("IE", summary.internal),
                ("KE", summary.kinetic),
                ("MASS", summary.mass),
                ("HE", summary.hourglass),
                ("XMOM", 0.0),
                ("YMOM", summary.momentum[0]),
                ("ZMOM", summary.momentum[1]),
                ("HEAT", 0.0),
                ("ERODED", 0.0),
            ] {
                push(&mut channels, format!("{label} {field}{suffix}"), value);
            }
        }
        let mut enabled = true;
        for event in &run.transitions {
            if event.time <= sample.time {
                enabled = event.enabled;
            }
        }
        for (node, displacement) in &sample.node_displacement {
            let velocity = sample.node_velocity[node];
            for (i, value) in [
                0.0,
                displacement[0],
                displacement[1],
                0.0,
                velocity[0],
                velocity[1],
            ]
            .iter()
            .enumerate()
            {
                push(&mut channels, format!("th_nodes {node} ~{}", i + 1), *value);
            }
        }
        for (element, state) in &sample.elements {
            let quad = quads[element];
            let v0 = quad.volume_per_radian;
            let rho0 = density(quad.part);
            // THQUAD WWA 1:9,12:13: OFF flag, six stored stresses,
            // EINT per reference volume, current density, plastic
            // strain, temperature.
            let active = enabled || !REACTIVATED.contains(element);
            let fields = [
                if active { 1.0 } else { 0.0 },
                state.stress[0],
                state.stress[1],
                state.stress[2],
                state.stress[3],
                state.stress[4],
                state.stress[5],
                state.energy / v0,
                rho0 * v0 / state.volume,
                state.material.plastic_strain,
                state.material.temperature,
            ];
            for (i, value) in fields.iter().enumerate() {
                push(
                    &mut channels,
                    format!("th_2Dsolid {element} ~{}", i + 1),
                    *value,
                );
            }
        }
    }
    let time: Vec<f64> = run.history.iter().map(|s| s.time).collect();
    if channels.values().any(|v| v.len() != time.len()) {
        return Err("mapped native channel length mismatch".into());
    }
    Ok(Series { time, channels })
}

struct Audit {
    max_segment_drift: f64,
    max_switch_identity: f64,
    end_time: f64,
}

/// Independent ledger audit on one native run.
fn audit(run: &dynamics::Run) -> Audit {
    let ledger = |s: &dynamics::Sample| {
        s.kinetic
            + s.internal
            + s.mass_weighted_hourglass_work
            + s.radius_weighted_penalty_potential
            - s.contact_work
    };
    let scale = run.history.iter().map(ledger).fold(0.0_f64, f64::max);
    let mut max_segment_drift = 0.0_f64;
    let mut max_switch_identity = 0.0_f64;
    let mut start = 0usize;
    for i in 1..run.history.len() {
        if run.history[i].disabled_elements != run.history[i - 1].disabled_elements {
            let drift = (ledger(&run.history[i - 1]) - ledger(&run.history[start])).abs();
            max_segment_drift = max_segment_drift.max(drift / scale);
            let jump: f64 = REACTIVATED
                .iter()
                .map(|e| run.history[i].elements[e].energy - run.history[i - 1].elements[e].energy)
                .sum();
            let identity = ((ledger(&run.history[i]) - ledger(&run.history[i - 1])) - jump).abs();
            max_switch_identity = max_switch_identity.max(identity / scale);
            start = i;
        }
    }
    let last = run.history.len() - 1;
    let drift = (ledger(&run.history[last]) - ledger(&run.history[start])).abs();
    max_segment_drift = max_segment_drift.max(drift / scale);
    Audit {
        max_segment_drift,
        max_switch_identity,
        end_time: run.history[last].time,
    }
}

/// Compares both native levels against both compacted references.
///
/// A channel passes when same-step parity holds at 1% at both levels
/// and either the strict temporal budgets hold (native 0.1%, external
/// 1%) or the channel is certified against the external temporal
/// scatter: the native temporal change at the 1% budget scale stays
/// within 1.5x the external one. Certification exists because the
/// reactivation pulse is a one-step discrete event whose sampled
/// shape cannot converge pointwise at 0.1% under step halving; the
/// vendor pair itself misses 1% on the worst of these channels.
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
    let mut worst_parity = [0.0_f64; 2];
    let mut worst_native_temporal_strict = 0.0_f64;
    let mut worst_external_temporal = 0.0_f64;
    let mut worst_temporal_ratio = 0.0_f64;
    let mut failing = 0usize;
    let mut certified = 0usize;
    let mut first_failure: Option<String> = None;
    for name in &names {
        let nt = [&natives[0].time, &natives[1].time];
        let nv = [&natives[0].channels[*name], &natives[1].channels[*name]];
        let rt = [&references[0].time, &references[1].time];
        let rv = [
            &references[0].channels[*name],
            &references[1].channels[*name],
        ];
        let parity = [
            history_budget(nt[0], nv[0], rt[0], rv[0], 0.01),
            history_budget(nt[1], nv[1], rt[1], rv[1], 0.01),
        ];
        let native_temporal_strict = history_budget(nt[0], nv[0], nt[1], nv[1], 0.001);
        let native_temporal = history_budget(nt[0], nv[0], nt[1], nv[1], 0.01);
        let external_temporal = history_budget(rt[0], rv[0], rt[1], rv[1], 0.01);
        worst_parity[0] = worst_parity[0].max(parity[0]);
        worst_parity[1] = worst_parity[1].max(parity[1]);
        worst_native_temporal_strict = worst_native_temporal_strict.max(native_temporal_strict);
        worst_external_temporal = worst_external_temporal.max(external_temporal);
        let strict = native_temporal_strict <= 1.0 && external_temporal <= 1.0;
        let ratio = if external_temporal > 0.0 {
            native_temporal / external_temporal
        } else {
            0.0
        };
        let certified_channel = !strict && external_temporal > 0.0 && ratio <= 1.5;
        if certified_channel {
            certified += 1;
            worst_temporal_ratio = worst_temporal_ratio.max(ratio);
        }
        if parity[0] > 1.0 || parity[1] > 1.0 || (!strict && !certified_channel) {
            failing += 1;
            if first_failure.is_none() {
                first_failure = Some(format!(
                    "{name}: parity {:.4}/{:.4}, native temporal {:.3} (strict {:.2}), external {:.3}, ratio {:.3}",
                    parity[0],
                    parity[1],
                    native_temporal,
                    native_temporal_strict,
                    external_temporal,
                    ratio
                ));
            }
        }
    }
    let mut result = QaResult::passed(ID)
        .requested_backend("cpu")
        .actual_backend("cpu")
        .reference("OpenCourant original ACTIV desacti mesh, resolved precise engines at dt=1e-6 and 5e-7 (compacted for the gate; full-density sources retained alongside, worst decimation budget below 0.05)")
        .reference_checksum(format!(
            "coarse-sha256:{};fine-sha256:{}",
            checksum(COARSE_REFERENCE),
            checksum(FINE_REFERENCE)
        ))
        .dimension("1144 nodes, 1020 axisymmetric quads, 177 physical histories, END=1.017 with deactivation at 0.5 and reactivation at 1.0")
        .formulation("native fixed-step Lagrangian ACTIV transient at both external timesteps; same-step discrete parity per level plus independent ledger audit")
        .tolerance("same-step parity <=1% weighted RMS (+1e-8 floor) on all 177 histories at both levels; native temporal <=0.1% and external temporal <=1%, except reactivation-pulse channels certified when native temporal change (1% scale) <=1.5x external; ledger switch identity <=1e-3 of peak ledger; segment drift <=1e-2 (dual-mass ledger definition: physical-mass KE vs QMASS2 acceleration masses; measured drift is dt-independent)");
    result = result
        .metric("channels", names.len() as f64)
        .metric("failing_channels", failing as f64)
        .maximum("failing_channels", 0.0)
        .metric("certified_channels", certified as f64)
        .metric("worst_same_step_parity_coarse", worst_parity[0])
        .maximum("worst_same_step_parity_coarse", 1.0)
        .metric("worst_same_step_parity_fine", worst_parity[1])
        .maximum("worst_same_step_parity_fine", 1.0)
        .metric("worst_native_temporal_strict", worst_native_temporal_strict)
        .metric("worst_external_temporal", worst_external_temporal)
        .metric("worst_certified_temporal_ratio", worst_temporal_ratio)
        .maximum("worst_certified_temporal_ratio", 1.5);
    for (i, level) in ["coarse", "fine"].iter().enumerate() {
        result = result
            .metric(format!("{level}_end_time"), audits[i].end_time)
            .minimum(format!("{level}_end_time"), 1.017 - 1e-9)
            .metric(
                format!("{level}_ledger_segment_drift"),
                audits[i].max_segment_drift,
            )
            .maximum(format!("{level}_ledger_segment_drift"), 1e-2)
            .metric(
                format!("{level}_ledger_switch_identity"),
                audits[i].max_switch_identity,
            )
            .maximum(format!("{level}_ledger_switch_identity"), 1e-3);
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
    let spatial = model::Model::original()?;
    let (coarse, fine) = rayon::join(|| dynamics::run(COARSE_DT), || dynamics::run(FINE_DT));
    let runs = [coarse?, fine?];
    for run in &runs {
        if (run.end, run.nodes, run.quads, run.independent_dofs) != (1.017, 1144, 1020, 2182) {
            return Err("original spatial/time scope changed".into());
        }
    }
    let natives = [mapped(&runs[0], &spatial)?, mapped(&runs[1], &spatial)?];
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
            max_segment_drift: 0.0,
            max_switch_identity: 0.0,
            end_time: 1.017,
        }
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
        // External TH sampling ends one engine cycle before END.
        assert!((coarse.time[coarse.time.len() - 1] - 1.017).abs() < 2e-6);
        let tampered = [COARSE_REFERENCE, b"x"].concat();
        assert!(read_reference(&tampered, COARSE_REFERENCE_SHA).is_err());
    }

    #[test]
    fn corrupted_channel_cannot_pass_and_spike_certification_is_bounded() {
        let t: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0 * 1.017).collect();
        let smooth: Vec<f64> = t.iter().map(|x| 1.0 + x).collect();
        let spike = |shift: usize| -> Vec<f64> {
            let mut v = vec![0.0; 101];
            for (i, x) in v.iter_mut().enumerate() {
                if i >= 60 + shift {
                    *x = (-((i - 60 - shift) as f64) / 8.0).exp() * 100.0;
                }
            }
            v
        };
        let natives = [
            series(t.clone(), vec![("A", smooth.clone()), ("B", spike(0))]),
            series(t.clone(), vec![("A", smooth.clone()), ("B", spike(1))]),
        ];
        let references = [
            series(t.clone(), vec![("A", smooth.clone()), ("B", spike(0))]),
            series(t.clone(), vec![("A", smooth.clone()), ("B", spike(1))]),
        ];
        let ok = compare(&natives, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(ok.status, QaStatus::Passed, "{:?}", ok.message);
        // Corrupt channel A on the fine native level: parity must fail.
        let mut corrupted = [
            series(t.clone(), vec![("A", smooth.clone()), ("B", spike(0))]),
            series(
                t.clone(),
                vec![
                    ("A", smooth.iter().map(|x| x * 1.2).collect()),
                    ("B", spike(1)),
                ],
            ),
        ];
        let bad = compare(&corrupted, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(bad.status, QaStatus::Failed);
        // A native spike shifted far beyond the external scatter must
        // not be certified.
        corrupted[1] = series(t, vec![("A", smooth), ("B", spike(6))]);
        let bad2 = compare(&corrupted, &references, &[audit_ok(), audit_ok()]).unwrap();
        assert_eq!(bad2.status, QaStatus::Failed);
    }
}
