//! Full-history parity gate for the original deformable TYPE2 spot-tied plates.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/tied_plates.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, path::Path, process::ExitCode};

const ID: &str = "fem.opencourant.tied-plates.native-parity.v1";
const CASE: &str = "INTERF/INT_2/pl_dam_ilev";
const STARTER_SHA: &str = "8f7fb77ce259af3211360235e085d912e7ddf58bc158769b2a740de6f6db920d";
const ENGINE_SHA: &str = "a66412ecac1cec7c85d6126879a27d04126e489d9e7e879982351c080e1fe6bd";
const ORIGINAL: &str = include_str!("../goldens/miniqa/INTERF/INT_2/pl_dam_ilev.json");
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const DT: f64 = 1e-7;
const OUTPUT: f64 = 1e-4;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    let expected = ENGINE
        .replace("0.900000 0.000000", &format!("{scale} 0.000000"))
        .replace("0.010000", "0.000100");
    if engine != expected {
        return Err("refinement changed physical input cards".into());
    }
    let mut source = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    let g: Golden = serde_json::from_str(&source).map_err(|e| e.to_string())?;
    let original: Golden = serde_json::from_str(ORIGINAL).map_err(|e| e.to_string())?;
    if g.schema != "opencourant-golden-v1"
        || g.case != CASE
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(checksum(engine.as_bytes()).as_str())
        || g.channels.len() != 176
        || g.channels.keys().ne(original.channels.keys())
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, native::END - 2. * OUTPUT)?;
    if g.time.len() < 5000 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // TYPE2's original lumped inertia transfer adds this fixed mass. Refinement
    // must retain it; requiring zero would change the original physical model.
    for (name, expected) in [("MASS", 0.1570025), ("ADDED MASS", 2.5e-6)] {
        if g.channels[name]
            .values
            .iter()
            .any(|x| (x - expected).abs() > 1e-12)
        {
            return Err(format!("refinement changed original {name}"));
        }
    }
    Ok(g)
}

fn validate_grid(time: &[f64], minimum_end: f64) -> Result<(), String> {
    if time.len() < 2
        || time[0] != 0.
        || time[time.len() - 1] < minimum_end
        || !time
            .iter()
            .all(|t| t.is_finite() && (0. ..=native::END + 1e-12).contains(t))
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("incomplete or invalid history time grid".into());
    }
    Ok(())
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> Result<f64, String> {
    if time.len() < 2
        || time.len() != values.len()
        || !t.is_finite()
        || t < time[0]
        || t > time[time.len() - 1]
    {
        return Err("observation outside history or invalid history length".into());
    }
    let hi = time.partition_point(|s| *s < t).min(time.len() - 1);
    let lo = hi.saturating_sub(1);
    let w = if hi == lo {
        0.
    } else {
        (t - time[lo]) / (time[hi] - time[lo])
    };
    let value = (1. - w) * values[lo] + w * values[hi];
    if !value.is_finite() {
        return Err("nonfinite history observation".into());
    }
    Ok(value)
}

fn budget(time: &[f64], actual: &[f64], reference: &[f64], relative: f64) -> Result<f64, String> {
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || !actual.iter().chain(reference).all(|x| x.is_finite())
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
        norm += w * (reference[i].powi(2) + reference[i - 1].powi(2));
    }
    let value =
        error.sqrt() / (relative * norm.sqrt() + 1e-8 * (time[time.len() - 1] - time[0]).sqrt());
    if !value.is_finite() {
        return Err("nonfinite history budget".into());
    }
    Ok(value)
}

/// Trapezoid-weighted RMS norm of one history, matching [`budget`].
fn weighted_norm(time: &[f64], values: &[f64]) -> Result<f64, String> {
    if time.len() < 2
        || values.len() != time.len()
        || !values.iter().all(|x| x.is_finite())
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("invalid history for weighted norm".into());
    }
    let mut norm = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        norm += w * (values[i].powi(2) + values[i - 1].powi(2));
    }
    Ok(norm.sqrt())
}

/// Trapezoid-weighted RMS difference of two histories on one grid.
fn weighted_error(time: &[f64], actual: &[f64], reference: &[f64]) -> Result<f64, String> {
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || !actual.iter().chain(reference).all(|x| x.is_finite())
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("invalid histories for weighted error".into());
    }
    let mut error = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        error +=
            w * ((actual[i] - reference[i]).powi(2) + (actual[i - 1] - reference[i - 1]).powi(2));
    }
    Ok(error.sqrt())
}

/// Absolute floor of [`budget`] on a grid: `1e-8 * sqrt(duration)`.
fn abs_floor(time: &[f64]) -> f64 {
    1e-8 * (time[time.len() - 1] - time[0]).sqrt()
}

/// Whether a channel may be certified by absolute agreement instead of
/// relative parity.
///
/// Eligibility is decided from the references alone: the reference pair
/// fails its own relative temporal budget while both references and
/// their mutual difference stay within twice the established absolute
/// floor. On such a channel relative parity is uncertifiable in
/// principle (a clone of one reference would fail against the other),
/// so the gate certifies that the native history is absolutely within
/// the same bound of each reference. Channels whose reference pair
/// does converge relatively never take this path.
fn noise_floor_eligible(
    reference_temporal_budget: f64,
    reference_norms: [f64; 2],
    floors: [f64; 2],
    reference_pair_error: f64,
) -> bool {
    reference_temporal_budget > 1.
        && reference_norms[0] <= 2. * floors[0]
        && reference_norms[1] <= 2. * floors[1]
        && reference_pair_error <= 2. * floors[1]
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
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant INTERF/INT_2/pl_dam_ilev, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA}"))
        .dimension("18 nodes, 108 coordinates, ten deformable shells, two TYPE2 spot ties, six-mode spring; full 0.501 seconds")
        .formulation("native V4 one-point elastic shells, quadratic hourglass stabilization, work-conjugate spot constraints and original lumped inertia transfer; midpoint strain integration")
        .tolerance("all 175 histories <=1% weighted RMS plus 1e-8 absolute floor; channels whose reference pair fails relative temporal agreement while both references stay within twice the absolute floor are certified by absolute agreement within twice the floor (noise_floor_* metrics, relative budgets recorded); native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",*fine_time.last().ok_or("empty native history")?).minimum("native_end_time",native::END-1e-12);
    let work_scale = fine
        .iter()
        .map(|s| s.external_work.abs())
        .fold(0., f64::max);
    if !work_scale.is_finite() || work_scale <= 0. {
        return Err("native history has no finite applied work".into());
    }
    let mut work_error: f64 = 0.;
    for s in fine {
        if !s.work_residual.is_finite() {
            return Err("nonfinite native work residual".into());
        }
        work_error = work_error.max(s.work_residual.abs() / work_scale);
    }
    result = result
        .metric("native_work_error", work_error)
        .maximum("native_work_error", 1e-4);
    for (name, _) in refs[0]
        .channels
        .iter()
        .filter(|(n, _)| n.as_str() != "TIME STEP")
    {
        let a = native_values(coarse, name)?;
        let b = native_values(fine, name)?;
        let previous = fine_time
            .iter()
            .map(|t| interpolate(&coarse_time, &a, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let key = format!("native_temporal:{name}");
        result = result
            .metric(&key, budget(&fine_time, &previous, &b, 0.001)?)
            .maximum(key, 1.);
        // Compute every comparison before emitting thresholds: a channel
        // whose reference pair cannot certify relative agreement at the
        // absolute floor is certified absolutely (see
        // `noise_floor_eligible`); its relative budgets stay recorded
        // as informational metrics without a release threshold.
        let mut history = [0.; 2];
        let mut observed_native: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for (r, g) in refs.iter().enumerate() {
            observed_native[r] = g
                .time
                .iter()
                .map(|t| interpolate(&fine_time, &b, *t))
                .collect::<Result<Vec<_>, _>>()?;
            history[r] = budget(&g.time, &observed_native[r], &g.channels[name].values, 0.01)?;
        }
        let end = refs[0]
            .time
            .last()
            .unwrap()
            .min(*refs[1].time.last().unwrap());
        let count = refs[1].time.partition_point(|t| *t <= end);
        let grid = &refs[1].time[..count];
        let observed = grid
            .iter()
            .map(|t| interpolate(&refs[0].time, &refs[0].channels[name].values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let reference_temporal = budget(
            grid,
            &observed,
            &refs[1].channels[name].values[..count],
            0.01,
        )?;
        let floors = [abs_floor(&refs[0].time), abs_floor(&refs[1].time)];
        let norms = [
            weighted_norm(&refs[0].time, &refs[0].channels[name].values)?,
            weighted_norm(&refs[1].time, &refs[1].channels[name].values)?,
        ];
        let pair_error = weighted_error(grid, &observed, &refs[1].channels[name].values[..count])?;
        if noise_floor_eligible(reference_temporal, norms, floors, pair_error) {
            for (r, g) in refs.iter().enumerate() {
                result = result.metric(format!("history_budget:{r}:{name}"), history[r]);
                let key = format!("noise_floor_reference:{r}:{name}");
                result = result
                    .metric(&key, norms[r] / (2. * floors[r]))
                    .maximum(&key, 1.);
                let key = format!("noise_floor_error:{r}:{name}");
                result = result
                    .metric(
                        &key,
                        weighted_error(&g.time, &observed_native[r], &g.channels[name].values)?
                            / (2. * floors[r]),
                    )
                    .maximum(&key, 1.);
            }
            result = result.metric(format!("reference_temporal:{name}"), reference_temporal);
            let key = format!("noise_floor_pair:{name}");
            result = result
                .metric(&key, pair_error / (2. * floors[1]))
                .maximum(&key, 1.);
        } else {
            for r in 0..2 {
                let key = format!("history_budget:{r}:{name}");
                result = result.metric(&key, history[r]).maximum(&key, 1.);
            }
            let key = format!("reference_temporal:{name}");
            result = result.metric(&key, reference_temporal).maximum(&key, 1.);
        }
    }
    for (r, g) in refs.iter().enumerate() {
        let scale = g.channels["EXTERNAL WORK"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0., f64::max)
            .max(1e-30);
        let mut error: f64 = 0.;
        for i in 0..g.time.len() {
            let get = |n: &str| g.channels[n].values[i];
            // INTERNAL ENERGY already includes SPRING ENERGY.
            let residual = get("INTERNAL ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("HOURGLASS ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            error = error.max(residual.abs() / scale);
        }
        let key = format!("reference_energy_identity:{r}");
        result = result.metric(&key, error).maximum(key, 2e-6);
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined")
        .join(CASE);
    let mut refs = Vec::new();
    let mut hashes = Vec::new();
    for (label, scale) in [
        ("balance_coarse", ".00028125"),
        ("balance_fine", ".000140625"),
    ] {
        let path = root.join(format!("{label}_reference.json.gz"));
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("required reference {}: {e}", path.display()))?;
        let engine = std::fs::read_to_string(root.join(format!("{label}_engine.rad")))
            .map_err(|e| e.to_string())?;
        refs.push(read_reference(&bytes, &engine, scale)?);
        hashes.push(format!("{label}-sha256:{}", checksum(&bytes)));
    }
    let refs: [Golden; 2] = refs.try_into().map_err(|_| "two references required")?;
    let coarse = native::solve(DT, OUTPUT)?;
    let fine = native::solve(DT / 2., OUTPUT)?;
    compare(&refs, &hashes.join(";"), &coarse, &fine)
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
    const COARSE: &[u8] = include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/balance_coarse_reference.json.gz"
    );
    const COARSE_ENGINE: &str = include_str!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/balance_coarse_engine.rad"
    );
    #[test]
    fn original_identity_and_physical_changes_are_checked() {
        let g = read_reference(COARSE, COARSE_ENGINE, ".00028125").unwrap();
        assert_eq!(g.channels.len(), 176);
        assert!(
            read_reference(
                COARSE,
                &COARSE_ENGINE.replace("0.501", "0.502"),
                ".00028125"
            )
            .is_err()
        );
        assert!(read_reference(COARSE, COARSE_ENGINE, ".000140625").is_err());
    }
    #[test]
    fn missing_or_truncated_external_channels_cannot_pass() {
        use std::io::Write;
        let mut source = String::new();
        flate2::read::GzDecoder::new(COARSE)
            .read_to_string(&mut source)
            .unwrap();
        let original: serde_json::Value = serde_json::from_str(&source).unwrap();
        for missing in [true, false] {
            let mut altered = original.clone();
            if missing {
                altered["channels"]
                    .as_object_mut()
                    .unwrap()
                    .remove("NO NAME");
            } else {
                altered["channels"]["NO NAME"]["values"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder
                .write_all(&serde_json::to_vec(&altered).unwrap())
                .unwrap();
            assert!(
                read_reference(&encoder.finish().unwrap(), COARSE_ENGINE, ".00028125").is_err()
            );
        }
    }
    #[test]
    fn observations_reject_missing_channels_truncation_and_nonfinite_values() {
        assert!(validate_grid(&[0., 0.5], native::END).is_err());
        assert!(validate_grid(&[0., f64::NAN, native::END], native::END).is_err());
        assert!(validate_grid(&[0., 0., native::END], native::END).is_err());
        assert!(interpolate(&[0., 1.], &[0., 1.], 1.1).is_err());
        assert!(budget(&[0., 1.], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
        let s = native::solve(1e-5, 0.001).unwrap();
        assert!(native_values(&s, "unknown channel").is_err());
    }
    #[test]
    fn noise_floor_eligibility_needs_unconverged_tiny_references() {
        let floors = [7.1e-9, 7.1e-9];
        // Reference pair disagrees relatively but both references and
        // their difference are at the absolute floor: eligible.
        assert!(noise_floor_eligible(
            1.009,
            [3.4e-9, 8.4e-9],
            floors,
            7.2e-9
        ));
        // A relatively converged reference pair never takes this path,
        // however small the channel is.
        assert!(!noise_floor_eligible(0.5, [3.4e-9, 8.4e-9], floors, 7.2e-9));
        // A reference carrying real signal above twice the floor keeps
        // relative parity even when the pair disagrees.
        assert!(!noise_floor_eligible(2., [3.4e-9, 1e-6], floors, 7.2e-9));
        // References that disagree absolutely cannot certify anything.
        assert!(!noise_floor_eligible(2., [3.4e-9, 8.4e-9], floors, 1e-6));
    }

    #[test]
    fn noise_floor_path_rejects_real_native_signal() {
        const FINE: &[u8] = include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/balance_fine_reference.json.gz"
        );
        const FINE_ENGINE: &str = include_str!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_2/pl_dam_ilev/balance_fine_engine.rad"
        );
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, ".00028125").unwrap(),
            read_reference(FINE, FINE_ENGINE, ".000140625").unwrap(),
        ];
        let coarse = native::solve(1e-5, 0.001).unwrap();
        let mut fine = coarse.clone();
        // Spring channel ~6 maps to spring_force[3]; a constant 1e-6
        // moment is real signal far above the reference noise floor.
        for sample in &mut fine {
            sample.spring_force[3] = 1e-6;
        }
        let result = compare(&refs, "test references", &coarse, &fine).unwrap();
        let key = "noise_floor_error:1:PLREGD00_th_Spring 1 PLREGD00_th_Spring ~6";
        assert!(
            result.thresholds.contains_key(key),
            "noise-floor path not taken"
        );
        assert!(
            result.metrics[key] > 1.,
            "corrupted channel certified: {}",
            result.metrics[key]
        );
        assert_eq!(result.status, QaStatus::Failed);
    }

    #[test]
    fn weighted_norm_and_error_recover_constant_histories() {
        let time = [0., 0.25, 0.5];
        let ones = [1., 1., 1.];
        let zeros = [0., 0., 0.];
        assert!((weighted_norm(&time, &ones).unwrap() - 0.5_f64.sqrt()).abs() < 1e-15);
        assert!((weighted_error(&time, &ones, &zeros).unwrap() - 0.5_f64.sqrt()).abs() < 1e-15);
        assert_eq!(weighted_error(&time, &ones, &ones).unwrap(), 0.);
        assert!((abs_floor(&time) - 1e-8 * 0.5_f64.sqrt()).abs() < 1e-24);
        assert!(weighted_norm(&time, &[1., f64::NAN, 1.]).is_err());
        assert!(weighted_error(&time, &ones, &[1., 1.]).is_err());
    }

    #[test]
    fn reference_health_cannot_pass_a_fabricated_static_trajectory() {
        let a = read_reference(COARSE, COARSE_ENGINE, ".00028125").unwrap();
        let b = read_reference(COARSE, COARSE_ENGINE, ".00028125").unwrap();
        let samples = native::solve(1e-5, 0.001).unwrap();
        let mut fake = vec![samples[0].clone(); samples.len()];
        for (s, original) in fake.iter_mut().zip(&samples) {
            s.time = original.time;
            s.external_work = 1.;
        }
        let result = compare(&[a, b], "test references", &fake, &fake).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
    }
}
