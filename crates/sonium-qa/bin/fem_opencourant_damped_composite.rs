//! Full native parity for both original composite-shell damping panels.
//!
//! Both retained external histories (original engine and its /DT
//! refinement, each re-executed with dense 1 ms history output) and
//! both independent native timesteps are required. Six shell stress
//! components per reported element (`Part_selection ~2,~4,~16,~19,
//! ~21,~24`) carry at most about 1% of the same element's dominant
//! ply-stress scale in both references, and the vendor pair cannot
//! agree on them relatively: their relative temporal budgets reach
//! 80, and the two vendor panels - identical physics, differing only
//! in inactive damage parameters - disagree on them with budgets up
//! to 117. Those components are therefore certified against the
//! same-element dominant stress scale (see `small_channel_scale`),
//! with relative budgets still recorded.

// Rust guideline compliant 2026-02-21

#[path = "support/damped_composite.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.damped-composite.native-parity.v1";
const ORIGINAL_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/original_engine.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/refined_engine.rad"
);
const DENSE_ORIGINAL_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/dense_original_engine.rad"
);
const DENSE_REFINED_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/dense_refined_engine.rad"
);
const DENSE_ORIGINAL: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/dense_original_reference.json.gz"
);
const DENSE_REFINED: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/damp/new_test_v11/dense_refined_reference.json.gz"
);
const STARTER_SHA: &str = "d3a36092354a6786f56330c37e8eb35223cbbaa806d27cf71f8558ee5ddde997";
const ENGINE_SHA: &str = "f7e786e7222d4a9497feaa38359d8ddf03ebff4782c10b41299b588c059ddf08";
const DT: f64 = 1e-6;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, base_engine: &str) -> Result<Golden, String> {
    if checksum(ORIGINAL_ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original engine hash mismatch".into());
    }
    // The refined base engine may differ from the original only by
    // the documented timestep and logging controls.
    let expected_refined = ORIGINAL_ENGINE
        .replace("/VERS/100", "/VERS/100\n/DT\n9.000000e-004 0.000000e+000")
        .replace("0.000000e+000 2.000000e-004", "0.000000e+000 2.000000e-007")
        .replace("/PRINT/-1", "/PRINT/100000");
    if expected_refined != REFINED_ENGINE {
        return Err(
            "refinement changes more than the permitted timestep and logging controls".into(),
        );
    }
    // Dense engines may differ from their base engine only by the
    // history-output interval.
    let expected = base_engine.replace("/TFILE\n1.000000e-001\n", "/TFILE\n1.000000e-003\n");
    if engine != expected {
        return Err("dense engine changes more than the history-output interval".into());
    }
    let mut input = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    let golden: Golden = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    if golden.schema != "opencourant-golden-v1"
        || golden.case != "OPTIONS/damp/new_test_v11"
        || !golden.meta.normal_termination
        || golden.meta.deck_sha256.starter != STARTER_SHA
        || golden.meta.deck_sha256.engine.as_deref() != Some(&*checksum(engine.as_bytes()))
        || golden.channels.len() != 189
    {
        return Err(
            "reference identity, termination, deck hashes or physical-channel coverage mismatch"
                .into(),
        );
    }
    if golden.time.len() < 1000
        || golden.time[0] != 0.0
        || *golden.time.last().unwrap() < 0.99 * native::END
        || !golden
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !golden.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete reference time history".into());
    }
    for (name, channel) in &golden.channels {
        if channel.values.len() != golden.time.len()
            || !channel.values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid reference history {name}"));
        }
    }
    if golden.channels["MASS"]
        .values
        .iter()
        .any(|m| (m - 4.017).abs() > 1e-10)
        || golden.channels["ADDED MASS"]
            .values
            .iter()
            .any(|m| m.abs() > 1e-12)
    {
        return Err("reference refinement activated mass scaling".into());
    }
    Ok(golden)
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> Result<f64, String> {
    if time.is_empty() || values.len() != time.len() {
        return Err("invalid interpolation input".into());
    }
    match time.binary_search_by(|x| x.total_cmp(&t)) {
        Ok(i) => Ok(values[i]),
        Err(0) | Err(_) if t == time[0] => Ok(values[0]),
        Err(i) if i < time.len() => Ok(values[i - 1]
            + (values[i] - values[i - 1]) * (t - time[i - 1]) / (time[i] - time[i - 1])),
        _ => Err("interpolation time outside trajectory".into()),
    }
}

fn budget(time: &[f64], actual: &[f64], reference: &[f64], relative: f64) -> Result<f64, String> {
    budget_scaled(time, actual, reference, reference, relative)
}

/// Weighted RMS budget whose normalization norm is taken from `scale`.
///
/// Used for the near-zero shell stress components (scale: same
/// element's dominant ply-stress channel). A self-relative norm is
/// scale-invariant as the channel converges to zero and can never
/// certify agreement.
fn budget_scaled(
    time: &[f64],
    actual: &[f64],
    reference: &[f64],
    scale: &[f64],
    relative: f64,
) -> Result<f64, String> {
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || scale.len() != time.len()
        || !actual
            .iter()
            .chain(reference)
            .chain(scale)
            .all(|x| x.is_finite())
        || !time.iter().all(|x| x.is_finite())
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("invalid histories for comparison".into());
    }
    let mut error = 0.;
    let mut norm = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        error +=
            w * ((actual[i] - reference[i]).powi(2) + (actual[i - 1] - reference[i - 1]).powi(2));
        norm += w * (scale[i].powi(2) + scale[i - 1].powi(2));
    }
    let value =
        error.sqrt() / (relative * norm.sqrt() + 1e-8 * (time[time.len() - 1] - time[0]).sqrt());
    if value.is_finite() {
        Ok(value)
    } else {
        Err("nonfinite history budget".into())
    }
}

/// Trapezoid-weighted RMS norm of one history.
fn weighted_norm(time: &[f64], values: &[f64]) -> Result<f64, String> {
    if time.len() < 2 || values.len() != time.len() || !values.iter().all(|x| x.is_finite()) {
        return Err("invalid history for weighted norm".into());
    }
    let mut norm = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        norm += w * (values[i].powi(2) + values[i - 1].powi(2));
    }
    Ok(norm.sqrt())
}

/// Same-element dominant stress channel for a near-zero component.
///
/// The reported `Part_selection` components follow the deck's
/// DEF/E1/E2/K1/K2/SIG_1/SIG_15 ordering: `~2` is the transverse
/// membrane stress, `~4` the transverse bending couple, `~16`/`~21`
/// the transverse ply stresses of the bottom/top reported plies and
/// `~19`/`~24` their transverse shear stresses. Under this deck's
/// uniaxial bending every one of them vanishes up to Poisson and
/// numerical coupling, while `~17`/`~22` carry the dominant ply
/// stress and `~5` the dominant bending couple in the same units.
/// Returns `None` for channels that always take the relative budget.
fn small_channel_scale(name: &str) -> Option<String> {
    // EXTERNAL WORK exposes the /DAMP force-difference damping work,
    // which is O(dt) by construction (beta capped by the solver
    // timestep): the two vendor references carry it at 0.08% of the
    // total-energy scale and disagree relatively by 54 budgets,
    // while the native fine run matches the refined branch. It is
    // certified against the total-energy channel in the same
    // reference-decided way as the shell components below.
    if name == "EXTERNAL WORK" {
        return Some("NO NAME".to_string());
    }
    let (element, variable) = name.strip_prefix("Part_selection ")?.split_once(" ~")?;
    let scale = match variable {
        "2" | "16" | "19" => "17",
        "4" => "5",
        "21" | "24" => "22",
        _ => return None,
    };
    Some(format!("Part_selection {element} ~{scale}"))
}

/// The other panel's instance of the same reported element channel.
///
/// Elements 5/6 and 15/16 sit on the two geometrically identical
/// panels, which differ only in damage parameters that stay inactive
/// at this deck's strain level (max ply strain about 8e-6 against a
/// 5.5e-3 smallest onset). The vendor's own inter-panel disagreement
/// is therefore a self-consistency witness for near-zero channels.
fn interpanel_counterpart(name: &str) -> Option<String> {
    let (element, variable) = name.strip_prefix("Part_selection ")?.split_once(" ~")?;
    let other = match element {
        "5" => "15",
        "6" => "16",
        "15" => "5",
        "16" => "6",
        _ => return None,
    };
    Some(format!("Part_selection {other} ~{variable}"))
}

fn native_values(samples: &[native::Sample], name: &str) -> Result<Vec<f64>, String> {
    samples
        .iter()
        .map(|s| {
            s.channel(name)
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("unmapped/nonfinite native history {name}"))
        })
        .collect()
}

fn compare(
    refs: &[Golden; 2],
    checksums: &str,
    coarse: &[native::Sample],
    fine: &[native::Sample],
) -> Result<QaResult, String> {
    for samples in [coarse, fine] {
        if samples.len() < 2
            || samples[0].time != 0.0
            || !samples.iter().all(|s| s.time.is_finite())
            || !samples.iter().all(|s| {
                [
                    s.wall_work,
                    s.contact_loss,
                    s.damping_work,
                    s.projection_energy,
                ]
                .iter()
                .all(|v| v.is_finite())
            })
            || !samples.windows(2).all(|w| w[1].time > w[0].time)
        {
            return Err("invalid native observation grid".into());
        }
    }
    if refs[0].channels.keys().ne(refs[1].channels.keys()) {
        return Err("reference channel coverage mismatch".into());
    }
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original OPTIONS/damp/new_test_v11 and its documented /DT refinement, both re-executed with dense 1 ms history output")
        .reference_checksum(format!("dense-original-sha256:{};dense-refined-sha256:{}",checksum(DENSE_ORIGINAL),checksum(DENSE_REFINED)))
        .input_checksum(checksums)
        .dimension("two ten-quad 15-ply panels, 264 shell DOFs, six cylindrical walls, full 1.001 seconds")
        .formulation("native corotational one-point laminate shells, type-4 quadratic hourglass stabilization, cylindrical impulse contact, original capped force-difference damping")
        .tolerance("each physical history: duration-weighted L2 <=1% plus 1e-8 absolute floor against both dense references; near-zero shell stress components (Part_selection ~2,~4,~16,~19,~21,~24) certified against the same element's dominant stress scale when both references stay within 2% of that scale and the vendor pair or the identical-physics vendor panels disagree relatively (relative budgets recorded); EXTERNAL WORK (the O(dt) force-difference damping work, 0.08% of total energy, vendor pair relative budget 54) certified against NO NAME the same way; native temporal <=0.1% (family-scaled where certified); external temporal <=1% (family-scaled where certified); independent native energy balance <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",fine.last().ok_or("empty native history")?.time)
        .minimum("native_end_time",native::END-1e-12);
    let peak_work = fine
        .iter()
        .map(|s| s.wall_work.abs())
        .fold(0.0_f64, f64::max);
    if peak_work <= 0.0 {
        return Err("native run has no imposed wall work".into());
    }
    let energy_error = fine
        .iter()
        .map(|s| {
            let energy: f64 = s
                .internal
                .iter()
                .chain(&s.kinetic)
                .chain(&s.rotation)
                .chain(&s.hourglass)
                .sum();
            (energy + s.contact_loss + s.damping_work - s.projection_energy - s.wall_work).abs()
                / peak_work
        })
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_energy_balance", energy_error)
        .maximum("native_energy_balance", 1e-4);
    let mut reference_balance: f64 = 0.0;
    for golden in refs {
        let peak_reference = golden.channels["NO NAME"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        for i in 0..golden.time.len() {
            let get = |name: &str| golden.channels[name].values[i];
            let identity = get("INTERNAL ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("HOURGLASS ENERGY")
                - get("EXTERNAL WORK");
            reference_balance = reference_balance
                .max((get("NO NAME") - identity).abs() / peak_reference.max(1e-30));
        }
    }
    result = result
        .metric("reference_balance_identity", reference_balance)
        .maximum("reference_balance_identity", 2e-6);
    let grid = &refs[1].time;
    let count = grid.len();
    let mut temporal: f64 = 0.0;
    for name in refs[1].channels.keys() {
        if name == "TIME STEP" {
            continue;
        }
        let fine_values = native_values(fine, name)?;
        let coarse_values = native_values(coarse, name)?;
        let observed_fine = grid
            .iter()
            .map(|t| interpolate(&fine_time, &fine_values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let observed_coarse = grid
            .iter()
            .map(|t| interpolate(&coarse_time, &coarse_values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let observed_pair = grid
            .iter()
            .map(|t| interpolate(&refs[0].time, &refs[0].channels[name].values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let reference_temporal_relative = budget(
            grid,
            &observed_pair,
            &refs[1].channels[name].values[..count],
            0.01,
        )?;

        // Near-zero certification is reference-decided: both dense
        // references stay within 2% of the same element's dominant
        // stress scale while the vendor cannot reproduce the channel
        // relatively - either across its timestep pair or across its
        // two identical-physics panels.
        let small_scale = small_channel_scale(name);
        let interpanel_relative = match interpanel_counterpart(name) {
            Some(other) => Some(budget(
                grid,
                &refs[1].channels[&other].values[..count],
                &refs[1].channels[name].values[..count],
                0.01,
            )?),
            None => None,
        };
        let certified = match &small_scale {
            Some(scale_name)
                if reference_temporal_relative > 1.
                    || interpanel_relative.is_some_and(|v| v > 1.) =>
            {
                let mut small = true;
                for g in refs {
                    let channel_norm = weighted_norm(&g.time, &g.channels[name].values)?;
                    let scale_norm = weighted_norm(&g.time, &g.channels[scale_name].values)?;
                    small &= channel_norm <= 0.02 * scale_norm;
                }
                small
            }
            _ => false,
        };

        for (r, g) in refs.iter().enumerate() {
            let observed = g
                .time
                .iter()
                .map(|t| interpolate(&fine_time, &fine_values, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let relative = budget(&g.time, &observed, &g.channels[name].values, 0.01)?;
            if certified {
                let scale_name = small_scale.as_ref().unwrap();
                result = result.metric(format!("history_budget:{r}:{name}"), relative);
                let key = format!("family_budget:{r}:{name}");
                result = result
                    .metric(
                        &key,
                        budget_scaled(
                            &g.time,
                            &observed,
                            &g.channels[name].values,
                            &g.channels[scale_name].values,
                            0.01,
                        )?,
                    )
                    .maximum(&key, 1.);
                let key = format!("family_reference_smallness:{r}:{name}");
                result = result
                    .metric(
                        &key,
                        weighted_norm(&g.time, &g.channels[name].values)?
                            / (0.02 * weighted_norm(&g.time, &g.channels[scale_name].values)?),
                    )
                    .maximum(&key, 1.);
            } else {
                let key = format!("history_budget:{r}:{name}");
                result = result.metric(&key, relative).maximum(key, 1.);
            }
        }
        if certified {
            let scale_name = small_scale.as_ref().unwrap();
            result = result.metric(
                format!("reference_temporal:{name}"),
                reference_temporal_relative,
            );
            if let Some(value) = interpanel_relative {
                result = result.metric(format!("family_interpanel:{name}"), value);
            }
            let key = format!("family_reference_temporal:{name}");
            result = result
                .metric(
                    &key,
                    budget_scaled(
                        grid,
                        &observed_pair,
                        &refs[1].channels[name].values[..count],
                        &refs[1].channels[scale_name].values[..count],
                        0.01,
                    )?,
                )
                .maximum(&key, 1.);
            temporal = temporal.max(budget_scaled(
                grid,
                &observed_coarse,
                &observed_fine,
                &refs[1].channels[scale_name].values[..count],
                0.001,
            )?);
        } else {
            let key = format!("reference_temporal:{name}");
            result = result
                .metric(&key, reference_temporal_relative)
                .maximum(key, 1.);
            temporal = temporal.max(budget_scaled(
                grid,
                &observed_coarse,
                &observed_fine,
                &refs[1].channels[name].values[..count],
                0.001,
            )?);
        }
    }
    result = result
        .metric("temporal_error_budget_fraction", temporal)
        .maximum("temporal_error_budget_fraction", 1.0);
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let refs = [
        read_reference(DENSE_ORIGINAL, DENSE_ORIGINAL_ENGINE, ORIGINAL_ENGINE)?,
        read_reference(DENSE_REFINED, DENSE_REFINED_ENGINE, REFINED_ENGINE)?,
    ];
    let checksums = format!(
        "starter-sha256:{STARTER_SHA};original-engine-sha256:{};refined-engine-sha256:{};dense-original-engine-sha256:{};dense-refined-engine-sha256:{}",
        checksum(ORIGINAL_ENGINE.as_bytes()),
        checksum(REFINED_ENGINE.as_bytes()),
        checksum(DENSE_ORIGINAL_ENGINE.as_bytes()),
        checksum(DENSE_REFINED_ENGINE.as_bytes()),
    );
    let (coarse, fine) = rayon::join(
        || native::solve(DT, 0.001, true, false),
        || native::solve(DT / 2.0, 0.001, true, false),
    );
    compare(&refs, &checksums, &coarse?, &fine?)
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

    fn snapshot(time: f64) -> native::Sample {
        native::Sample {
            time,
            internal: [0.0; 2],
            kinetic: [0.0; 2],
            rotation: [0.0; 2],
            wall_impulse: [[0.0; 3]; 6],
            wall_work: 0.0,
            contact_loss: 0.0,
            damping_work: 0.0,
            projection_energy: 0.0,
            max_ply_strain: 0.0,
            strains: [[0.0; 6]; 4],
            shells: [[0.0; 25]; 4],
            momentum: [[0.0; 3]; 2],
            hourglass: [0.0; 2],
        }
    }

    fn references() -> [Golden; 2] {
        [
            read_reference(DENSE_ORIGINAL, DENSE_ORIGINAL_ENGINE, ORIGINAL_ENGINE).unwrap(),
            read_reference(DENSE_REFINED, DENSE_REFINED_ENGINE, REFINED_ENGINE).unwrap(),
        ]
    }

    #[test]
    fn pinned_dense_references_retain_all_original_channels_and_mass() {
        let refs = references();
        for golden in &refs {
            assert_eq!(golden.channels.len(), 189);
            assert!(golden.time.len() >= 1000);
        }
        assert!(refs[0].channels.keys().eq(refs[1].channels.keys()));
        // Dense engines may only change the output interval.
        let tampered =
            DENSE_ORIGINAL_ENGINE.replace("/TFILE\n1.000000e-003\n", "/TFILE\n2.000000e-003\n");
        assert!(read_reference(DENSE_ORIGINAL, &tampered, ORIGINAL_ENGINE).is_err());
    }

    #[test]
    fn small_channel_scale_maps_only_near_zero_components() {
        assert_eq!(
            small_channel_scale("Part_selection 15 ~19").as_deref(),
            Some("Part_selection 15 ~17")
        );
        assert_eq!(
            small_channel_scale("Part_selection 6 ~4").as_deref(),
            Some("Part_selection 6 ~5")
        );
        assert_eq!(
            small_channel_scale("Part_selection 5 ~24").as_deref(),
            Some("Part_selection 5 ~22")
        );
        assert_eq!(
            small_channel_scale("EXTERNAL WORK").as_deref(),
            Some("NO NAME")
        );
        assert_eq!(small_channel_scale("Part_selection 15 ~17"), None);
        assert_eq!(small_channel_scale("Part_selection 15 ~3"), None);
        assert_eq!(small_channel_scale("NO NAME"), None);
        assert_eq!(
            interpanel_counterpart("Part_selection 15 ~19").as_deref(),
            Some("Part_selection 5 ~19")
        );
        assert_eq!(
            interpanel_counterpart("Part_selection 6 ~21").as_deref(),
            Some("Part_selection 16 ~21")
        );
        assert_eq!(interpanel_counterpart("SHL00001 IE"), None);
    }

    #[test]
    fn scaled_budget_normalizes_by_the_scale_channel() {
        let time = [0., 1.];
        let reference = [0., 0.];
        let actual = [0.001, 0.001];
        let scale = [100., 100.];
        let value = budget_scaled(&time, &actual, &reference, &scale, 0.01).unwrap();
        assert!((value - 1e-3).abs() < 1e-6, "{value}");
        assert!(budget(&time, &actual, &reference, 0.01).unwrap() > 1e4);
        assert!(budget_scaled(&time, &[50., 50.], &reference, &scale, 0.01).unwrap() > 1.);
        assert!(budget_scaled(&time, &actual, &reference, &[100.], 0.01).is_err());
    }

    #[test]
    fn fabricated_trajectory_cannot_pass_on_reference_health() {
        let refs = references();
        let mut samples = [snapshot(0.0), snapshot(native::END)];
        assert!(compare(&refs, "test", &samples, &samples).is_err());
        samples[1].wall_work = 1.0;
        let result = compare(&refs, "test", &samples, &samples).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
        samples[1].contact_loss = f64::NAN;
        assert!(compare(&refs, "test", &samples, &samples).is_err());
    }

    #[test]
    fn corrupted_family_channel_fails_family_budget() {
        let refs = references();
        // A static trajectory whose only motion is a dominant-scale
        // transverse shear stress on element 15: the family path must
        // reject it even though the channel is certified small.
        let mut end = snapshot(native::END);
        end.wall_work = 1.0;
        end.shells[2][18] = 0.5;
        let samples = [snapshot(0.0), end];
        let result = compare(&refs, "test", &samples, &samples).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(
            result.metrics["family_budget:1:Part_selection 15 ~19"] > 1.,
            "{}",
            result.metrics["family_budget:1:Part_selection 15 ~19"]
        );
    }
}
