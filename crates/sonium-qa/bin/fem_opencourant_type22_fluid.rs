//! Full-history parity gate for the original TYPE22 moving fluid interface.
//!
//! Both external refinements and both independent native time steps are required.
//! Missing reference artifacts fail closed; external health alone cannot pass.

// Rust guideline compliant 2026-02-21
#[path = "support/type22_dynamics.rs"]
mod dynamics;
#[path = "support/type22_fluid.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::{io::Read, process::ExitCode};

const ID: &str = "fem.opencourant.type22-fluid.native-parity.v1";
const CASE: &str = "INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM";
const STARTER_SHA: &str = "752c31b866b1358435c5cb2bfb390d2991a772f84559e3090838d69644cdd875";
const ENGINE_SHA: &str = "d0885dc57c0030ecd3a66d3962d94426d9a2d4309c7d10d23ed84011063d49ee";
const ORIGINAL: &str = include_str!(
    "../goldens/miniqa/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM.json"
);
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/original_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/original_starter.rad"
);
// Native steps are independent of every external response and engine step.
const DT: f64 = 0.01;
const END: f64 = 500.;
const MATERIAL_SHA: &str = "fab01cc2d047cf2f7b645294919ce3ac4a2b2db3aee0d3f712ab8ecf2e8e6b89";
const OUTPUT: f64 = 0.25;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(bytes: &[u8], engine: &str, scale: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA
        || checksum(ENGINE.as_bytes()) != ENGINE_SHA
        || checksum(native::MATERIALS.as_bytes()) != MATERIAL_SHA
    {
        return Err("original physical deck identity mismatch".into());
    }
    let expected = ENGINE.replace("/DTIX\n1. 1.", &format!("/DTIX\n{scale} {scale}"));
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
        || g.channels.len() != 121
        || g.channels.keys().ne(original.channels.keys())
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    validate_grid(&g.time, END - 1e-12)?;
    if g.time.len() < 64001 {
        return Err("reference output is not dense enough".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    // Retain original mass; tolerate only floating-point accumulation in ADDED MASS.
    for (name, expected) in [("MASS", 1147852.), ("ADDED MASS", 0.)] {
        if g.channels[name]
            .values
            .iter()
            .any(|x| (x - expected).abs() > 1e-6)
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
            .all(|t| t.is_finite() && (0. ..=END + 1e-12).contains(t))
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

// Adaptive trajectories have different knots. Retain both grids so every bend
// in either piecewise-linear interpolant contributes to the error integral.
fn common_grid(a: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    if a.len() < 2 || b.len() < 2 {
        return Err("empty history grid".into());
    }
    let start = a[0].max(b[0]);
    let end = a[a.len() - 1].min(b[b.len() - 1]);
    let mut grid: Vec<_> = a
        .iter()
        .chain(b)
        .copied()
        .filter(|t| *t >= start && *t <= end)
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    if grid.len() < 2 || !grid.iter().all(|t| t.is_finite()) {
        return Err("invalid common history domain".into());
    }
    Ok(grid)
}

fn native_values(samples: &[dynamics::Sample], name: &str) -> Result<Vec<f64>, String> {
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
    coarse: &[dynamics::Sample],
    fine: &[dynamics::Sample],
) -> Result<QaResult, String> {
    let coarse_time: Vec<_> = coarse.iter().map(|s| s.time).collect();
    let fine_time: Vec<_> = fine.iter().map(|s| s.time).collect();
    for time in [&coarse_time, &fine_time] {
        validate_grid(time, END - 1e-12)?;
        if time.len() < 50001 {
            return Err("native history lacks integration-step observations".into());
        }
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM, two independently executed numerical refinements")
        .reference_checksum(checksums).input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA};materials-sha256:{MATERIAL_SHA}"))
        .dimension("71 original nodes, nine 3D fluid bricks, three rigid shells, eight void triangles, original constraints; full 500 seconds")
        .formulation("native TYPE22 conservative cut-cell fluid evolution, effective acoustic solver 5, moving master-cell topology, original rigid motion, distinct physical and structural reaction-work accounting")
        .tolerance("all 120 histories <=1% weighted RMS plus 1e-8 absolute floor; native temporal <=0.1%; external temporal <=1%; native work <=1e-4; reference energy identity <=2e-6")
        .metric("native_end_time",*fine_time.last().ok_or("empty native history")?).minimum("native_end_time",END-1e-12);
    let initial_energy = fine[0].internal;
    let work_scale = fine
        .iter()
        .map(|s| s.external.abs())
        .fold(initial_energy.abs(), f64::max);
    if !work_scale.is_finite() || work_scale <= 0. {
        return Err("native history has no finite applied work".into());
    }
    let mut work_error: f64 = 0.;
    for s in fine {
        if !s.balance.is_finite() {
            return Err("nonfinite native work residual".into());
        }
        work_error = work_error.max((s.balance - initial_energy).abs() / work_scale);
    }
    result = result
        .metric("native_work_error", work_error)
        .maximum("native_work_error", 1e-4);
    let mut mass_error: f64 = 0.;
    let mut work_identity: f64 = 0.;
    for sample in coarse.iter().chain(fine) {
        for (actual, expected) in sample.region_mass.iter().zip([829600., 134200., 134200.]) {
            if !actual.is_finite() {
                return Err("nonfinite native region mass".into());
            }
            mass_error = mass_error.max((actual - expected).abs() / expected);
        }
        let defect = sample.reported_external - sample.external - sample.interface_work_defect;
        if !defect.is_finite() {
            return Err("nonfinite native reaction-work observation".into());
        }
        work_identity = work_identity.max(defect.abs() / work_scale);
    }
    result = result
        .metric("native_region_mass_error", mass_error)
        .maximum("native_region_mass_error", 1e-10)
        .metric("reaction_work_identity", work_identity)
        .maximum("reaction_work_identity", 1e-12);
    for (name, _) in refs[0]
        .channels
        .iter()
        .filter(|(n, _)| n.as_str() != "TIME STEP")
    {
        let a = native_values(coarse, name)?;
        let b = native_values(fine, name)?;
        let native_grid = common_grid(&coarse_time, &fine_time)?;
        let previous = native_grid
            .iter()
            .map(|t| interpolate(&coarse_time, &a, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let current = native_grid
            .iter()
            .map(|t| interpolate(&fine_time, &b, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let key = format!("native_temporal:{name}");
        result = result
            .metric(&key, budget(&native_grid, &previous, &current, 0.001)?)
            .maximum(key, 1.);
        for (r, g) in refs.iter().enumerate() {
            let grid = common_grid(&fine_time, &g.time)?;
            let observed = grid
                .iter()
                .map(|t| interpolate(&fine_time, &b, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let reference = grid
                .iter()
                .map(|t| interpolate(&g.time, &g.channels[name].values, *t))
                .collect::<Result<Vec<_>, _>>()?;
            let key = format!("history_budget:{r}:{name}");
            result = result
                .metric(&key, budget(&grid, &observed, &reference, 0.01)?)
                .maximum(key, 1.);
        }
        let grid = common_grid(&refs[0].time, &refs[1].time)?;
        let a = grid
            .iter()
            .map(|t| interpolate(&refs[0].time, &refs[0].channels[name].values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let b = grid
            .iter()
            .map(|t| interpolate(&refs[1].time, &refs[1].channels[name].values, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let key = format!("reference_temporal:{name}");
        result = result
            .metric(&key, budget(&grid, &a, &b, 0.01)?)
            .maximum(key, 1.);
    }
    for (r, g) in refs.iter().enumerate() {
        let scale = g.channels["EXTERNAL WORK"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(g.channels["INTERNAL ENERGY"].values[0].abs(), f64::max)
            .max(1e-30);
        let mut error: f64 = 0.;
        for i in 0..g.time.len() {
            let get = |n: &str| g.channels[n].values[i];
            // Plastic work is already included in INTERNAL ENERGY.
            let residual = get("INTERNAL ENERGY")
                + get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("HOURGLASS ENERGY")
                + get("CONTACT ENERGY")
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

const COARSE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/onehundredtwentyeighth_reference.json.gz"
);
const FINE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/256_reference.json.gz"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/onehundredtwentyeighth_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/256_engine.rad"
);

fn run() -> Result<QaResult, String> {
    let model = native::Model::original()?;
    let refs = [
        read_reference(COARSE, COARSE_ENGINE, ".0078125")?,
        read_reference(FINE, FINE_ENGINE, ".00390625")?,
    ];
    let hashes = format!(
        "coarse-sha256:{};fine-sha256:{}",
        checksum(COARSE),
        checksum(FINE)
    );
    let (coarse, fine) = rayon::join(
        || dynamics::solve(&model, DT, OUTPUT),
        || dynamics::solve(&model, DT / 2., OUTPUT),
    );
    compare(&refs, &hashes, &coarse?, &fine?)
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
    fn references_retain_original_inputs_and_complete_histories() {
        for (bytes, engine, scale) in [
            (COARSE, COARSE_ENGINE, ".0078125"),
            (FINE, FINE_ENGINE, ".00390625"),
        ] {
            assert_eq!(
                read_reference(bytes, engine, scale).unwrap().channels.len(),
                121
            );
            assert!(read_reference(bytes, &engine.replace("500.0", "501.0"), scale).is_err());
            assert!(read_reference(&bytes[..bytes.len() / 2], engine, scale).is_err());
        }
    }
    #[test]
    fn observations_reject_nonfinite_and_incomplete_histories() {
        assert!(validate_grid(&[0., 499.], END).is_err());
        assert!(budget(&[0., 1.], &[0., f64::NAN], &[0., 1.], 0.01).is_err());
        assert!(interpolate(&[0., 1.], &[0., 1.], 2.).is_err());
        assert!(common_grid(&[], &[0., 1.]).is_err());
    }
    #[test]
    fn adaptive_comparison_retains_both_sets_of_interpolation_knots() {
        let a = [0., 0.5, 0.6, 1.];
        let b = [0., 0.5, 0.55, 1.];
        assert_eq!(common_grid(&a, &b).unwrap(), [0., 0.5, 0.55, 0.6, 1.]);
    }
    #[test]
    fn external_health_alone_cannot_pass() {
        let refs = [
            read_reference(COARSE, COARSE_ENGINE, ".0078125").unwrap(),
            read_reference(FINE, FINE_ENGINE, ".00390625").unwrap(),
        ];
        assert!(compare(&refs, "test", &[], &[]).is_err());
    }
}
