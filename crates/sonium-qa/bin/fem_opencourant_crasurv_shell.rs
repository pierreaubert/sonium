//! Full-history native parity gate for the original LAW25 CRASURV patch.
//!
//! Both retained external `/DT/SHELL` refinements and both independent
//! native timesteps are required. NO NAME is work-normalized as in the
//! verified spring-hardening gates. The transverse shell resultants
//! (`th_Shell ~3..~5`) vanish by symmetry for this in-plane tensile
//! patch: both references carry them at about 1e-7 of the same
//! element's axial-stress scale and disagree with each other
//! relatively, so they are certified against that same-element scale
//! instead of by an uncertifiable self-relative budget (see
//! `small_channel_scale`).

// Rust guideline compliant 2026-02-21
#[path = "support/crasurv_shell.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.crasurv-shell.native-parity.v1";
const DT: f64 = 5e-7;
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/original_starter.rad"
);
const STARTER_SHA: &str = "952f9dccaf0c7a873a77fd28b830a0aefa4c9ccbed670b6fa72f079e29bd2e3a";
const ORIGINAL_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/original_engine.rad"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/v5_coarse_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/v5_fine_engine.rad"
);
const COARSE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/v5_coarse_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/v5_fine_reference.json.gz"
);

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA {
        return Err("original starter identity mismatch".into());
    }
    // Refined engines may differ from the original only by the
    // /DT/SHELL scale (and its minimum-step floor on the first change).
    let expected = match scale {
        "0.0005" => ORIGINAL_ENGINE.replace("0.5 1e-05", "0.0005 1e-8"),
        "0.00025" => ORIGINAL_ENGINE.replace("0.5 1e-05", "0.00025 1e-8"),
        _ => return Err("unknown refinement scale".into()),
    };
    if engine != expected {
        return Err("refinement changed physical input cards".into());
    }
    let mut input = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    let g: Golden = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    if g.schema != "opencourant-golden-v1"
        || g.case != "LOIS/LOI25/test_crasurv_bloc/input_44"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(&*checksum(engine.as_bytes()))
        || g.channels.len() != 107
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, native::END - 0.02)?;
    if g.time.len() < 190 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    for (name, expected) in [("MASS", 51.2325), ("ADDED MASS", 0.)] {
        if g.channels[name]
            .values
            .iter()
            .any(|x| (x - expected).abs() > 1e-9)
        {
            return Err(format!("refinement changed original {name}"));
        }
    }
    Ok(g)
}

fn validate_grid(time: &[f64], minimum_end: f64) -> Result<(), String> {
    if time.len() < 2
        || time[0] != 0.
        || *time.last().unwrap() < minimum_end
        || *time.last().unwrap() > native::END
        || !time.windows(2).all(|p| p[1] > p[0] && p[1].is_finite())
    {
        Err("invalid time grid".into())
    } else {
        Ok(())
    }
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
/// Used for NO NAME (scale EXTERNAL WORK, as in the verified
/// spring-hardening gates) and for symmetry-zero transverse shell
/// resultants (scale: same element's dominant stress channel). In
/// both cases a self-relative norm is scale-invariant as the channel
/// converges to zero and can never certify agreement.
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

/// Same-element dominant stress channel for a transverse resultant.
///
/// `th_Shell {n} ~3..~5` are the out-of-plane stress couple of the
/// two-ply section; for this flat in-plane tensile patch they vanish
/// by symmetry, while `~1` is the element's dominant in-plane stress
/// in the same units. Returns `None` for channels that always take
/// the relative budget.
fn small_channel_scale(name: &str) -> Option<String> {
    let (element, variable) = name.strip_prefix("th_Shell ")?.split_once(" ~")?;
    if matches!(variable, "3" | "4" | "5") {
        Some(format!("th_Shell {element} ~1"))
    } else {
        None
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
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    for time in [&coarse_time, &fine_time] {
        validate_grid(time, native::END - 1e-12)?;
    }
    if refs[0].channels.keys().ne(refs[1].channels.keys()) {
        return Err("reference channel coverage mismatch".into());
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant LAW25 deck and two independently executed refined histories")
        .reference_checksum(format!("coarse-sha256:{};fine-sha256:{}", checksum(COARSE), checksum(FINE)))
        .input_checksum(checksums)
        .dimension("4 nodes, 3 coincident two-ply shells, 24 coordinates with 14 free DOFs; full 2 ms")
        .formulation("native Q4 V5 convected frame, CRASURV explicit tangent-plane projection per ply, transverse-shear damage, quadratic hourglass and Dm=0.05 membrane damping")
        .tolerance("all 106 histories <=1% weighted RMS plus 1e-8 absolute floor; NO NAME normalized by EXTERNAL WORK; symmetry-zero transverse resultants th_Shell ~3..~5 certified against the same element's dominant stress channel when both references stay within 1% of that scale and their relative temporal budget exceeds 1 (relative budgets recorded); native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6");
    let work_scale = fine
        .last()
        .map(|s| s.external_work.abs())
        .filter(|x| *x > 0. && x.is_finite())
        .ok_or("invalid final external work")?;
    result = result
        .metric("native_end_time", *fine_time.last().unwrap())
        .minimum("native_end_time", native::END);
    for (n, samples) in [coarse, fine].into_iter().enumerate() {
        let mut error: f64 = 0.;
        for s in samples {
            let balance: f64 = s.channel("NO NAME").ok_or("missing native balance")?;
            error = error.max(balance.abs() / work_scale);
        }
        let key = format!("native_work_error:{n}");
        result = result.metric(&key, error).maximum(key, 1e-4);
    }
    for (r, g) in refs.iter().enumerate() {
        let mut identity: f64 = 0.;
        for i in 0..g.time.len() {
            let get = |name: &str| g.channels[name].values[i];
            let residual = get("INTERNAL ENERGY")
                + get("HOURGLASS ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("CONTACT ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            let scale = get("INTERNAL ENERGY").abs()
                + get("HOURGLASS ENERGY").abs()
                + get("KINETIC ENERGY").abs()
                + get("ROTATION ENERGY").abs()
                + get("CONTACT ENERGY").abs()
                + get("EXTERNAL WORK").abs()
                + get("NO NAME").abs();
            if scale > 0. {
                identity = identity.max(residual.abs() / scale);
            } else if residual != 0. {
                return Err("reference energy identity has zero scale but nonzero residual".into());
            }
        }
        let key = format!("reference_energy_identity:{r}");
        result = result.metric(&key, identity).maximum(key, 2e-6);
    }
    for name in refs[0]
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let a = native_values(coarse, name)?;
        let b = native_values(fine, name)?;
        let previous = fine_time
            .iter()
            .map(|t| interpolate(&coarse_time, &a, *t))
            .collect::<Result<Vec<_>, _>>()?;
        // NO NAME budgets normalize by EXTERNAL WORK (see `budget_scaled`).
        let native_temporal = if name == "NO NAME" {
            let scale = native_values(fine, "EXTERNAL WORK")?;
            budget_scaled(&fine_time, &previous, &b, &scale, 0.001)?
        } else {
            budget(&fine_time, &previous, &b, 0.001)?
        };
        let key = format!("native_temporal:{name}");
        result = result.metric(&key, native_temporal).maximum(key, 1.);

        let end = refs[0]
            .time
            .last()
            .unwrap()
            .min(*refs[1].time.last().unwrap());
        let count = refs[1].time.partition_point(|t| *t <= end);
        let grid = &refs[1].time[..count];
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

        // Symmetry-zero certification is reference-decided: the pair
        // cannot agree relatively while both references stay within
        // 1% of the same element's dominant stress scale.
        let small_scale = small_channel_scale(name);
        let certified = match &small_scale {
            Some(scale_name) if reference_temporal_relative > 1. => {
                let mut small = true;
                for g in refs {
                    let channel_norm = weighted_norm(&g.time, &g.channels[name].values)?;
                    let scale_norm = weighted_norm(&g.time, &g.channels[scale_name].values)?;
                    small &= channel_norm <= 0.01 * scale_norm;
                }
                small
            }
            _ => false,
        };

        for (r, g) in refs.iter().enumerate() {
            let observed = g
                .time
                .iter()
                .map(|t| interpolate(&fine_time, &b, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let relative = budget(&g.time, &observed, &g.channels[name].values, 0.01)?;
            if name == "NO NAME" {
                let value = budget_scaled(
                    &g.time,
                    &observed,
                    &g.channels[name].values,
                    &g.channels["EXTERNAL WORK"].values,
                    0.01,
                )?;
                let key = format!("history_budget:{r}:{name}");
                result = result.metric(&key, value).maximum(key, 1.);
            } else if certified {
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
                            / (0.01 * weighted_norm(&g.time, &g.channels[scale_name].values)?),
                    )
                    .maximum(&key, 1.);
            } else {
                let key = format!("history_budget:{r}:{name}");
                result = result.metric(&key, relative).maximum(key, 1.);
            }
        }
        if name == "NO NAME" {
            let value = budget_scaled(
                grid,
                &observed_pair,
                &refs[1].channels[name].values[..count],
                &refs[1].channels["EXTERNAL WORK"].values[..count],
                0.01,
            )?;
            let key = format!("reference_temporal:{name}");
            result = result.metric(&key, value).maximum(key, 1.);
        } else if certified {
            let scale_name = small_scale.as_ref().unwrap();
            result = result.metric(
                format!("reference_temporal:{name}"),
                reference_temporal_relative,
            );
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
        } else {
            let key = format!("reference_temporal:{name}");
            result = result
                .metric(&key, reference_temporal_relative)
                .maximum(key, 1.);
        }
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, "0.0005")?,
        read_reference(FINE, FINE_ENGINE, "0.00025")?,
    ];
    let (coarse, fine) = rayon::join(|| native::solve(DT), || native::solve(DT / 2.));
    compare(
        &refs,
        &format!(
            "starter-sha256:{};original-engine-sha256:{};coarse-engine-sha256:{};fine-engine-sha256:{}",
            checksum(STARTER),
            checksum(ORIGINAL_ENGINE.as_bytes()),
            checksum(COARSE_ENGINE.as_bytes()),
            checksum(FINE_ENGINE.as_bytes())
        ),
        &coarse?,
        &fine?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn references() -> [Golden; 2] {
        [
            read_reference(COARSE, COARSE_ENGINE, "0.0005").unwrap(),
            read_reference(FINE, FINE_ENGINE, "0.00025").unwrap(),
        ]
    }

    #[test]
    fn reference_identity_and_engine_edits_are_checked() {
        let refs = references();
        assert_eq!(refs[0].channels.len(), 107);
        assert_eq!(refs[1].channels.len(), 107);
        assert!(read_reference(COARSE, FINE_ENGINE, "0.00025").is_err());
        assert!(
            read_reference(COARSE, &COARSE_ENGINE.replace("0.0005", "0.0006"), "0.0005").is_err()
        );
        assert!(read_reference(&COARSE[..COARSE.len() / 2], COARSE_ENGINE, "0.0005").is_err());
        assert!(read_reference(COARSE, COARSE_ENGINE, "0.001").is_err());
    }

    #[test]
    fn small_channel_scale_maps_only_transverse_resultants() {
        assert_eq!(
            small_channel_scale("th_Shell 101 ~4").as_deref(),
            Some("th_Shell 101 ~1")
        );
        assert_eq!(small_channel_scale("th_Shell 101 ~1"), None);
        assert_eq!(small_channel_scale("th_Shell 101 ~6"), None);
        assert_eq!(small_channel_scale("NO NAME"), None);
        assert_eq!(small_channel_scale("Part number 60 ZMOM ~1"), None);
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
    fn static_native_results_cannot_pass_on_reference_health() {
        let refs = references();
        let fake = |time: f64| native::Sample {
            time,
            displacement: [0.; 24],
            velocity: [0.; 24],
            internal: [0.; 3],
            membrane_work: [0.; 3],
            bending_work: [0.; 3],
            hourglass: [0.; 3],
            kinetic: 0.,
            rotation: 0.,
            external_work: 1.,
            plastic: 0.,
            observed_plastic: 0.,
            layer_stress: [[[0.; 3]; 2]; 3],
            layer_work: [[0.; 2]; 3],
            layer_damage: [[[0.; 2]; 2]; 3],
            viscous_stress: [0.; 3],
        };
        let coarse = [fake(0.), fake(2.)];
        let result = compare(&refs, "test", &coarse, &coarse).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        // The symmetry-zero family path must not certify a static
        // trajectory: family budgets use the dominant stress scale,
        // and every ordinary history still fails relatively.
        assert!(result.metrics["history_budget:1:EXTERNAL WORK"] > 1.);
    }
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
