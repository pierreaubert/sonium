//! Original LAW35 shell parity with independent physical and observation solves.
//!
//! Both timestep-refined references retain every physical history. Neither
//! reference response nor observation timestep drives the physical integration.

// Rust guideline compliant 2026-02-21

#[path = "support/viscoelastic_shell.rs"]
mod native;
#[path = "support/viscoelastic_observation.rs"]
mod observation;
use observation::Observation;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;
const ID: &str = "fem.opencourant.viscoelastic-shell.native-parity.v1";
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/original_engine.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/reference_engine.rad"
);
const HALF_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/half_reference_engine.rad"
);
const REFINED: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/reference.json.gz"
);
const HALF: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/half_reference.json.gz"
);
const REFINED_SHA: &str = "d3c15159b558fbc9f13404ab3dfc20635d9b14050cb6e54bed61864c33df997f";
const HALF_SHA: &str = "56569b79b3a58ecbe119bce98ef83c8a92f10b1676ab402c47c05e8e5eb2ad6d";
const STARTER_SHA: &str = "3df5dd43348c939228aecd2d07ff9bde24c310ef04ce87dc976e7f1b533cff40";
const ENGINE_SHA: &str = "2564af7d02b0a64542ed08e748c10a4154e115d34fec60955c4092d494c25706";
const DT: f64 = 1e-8;
const EPSILON: f64 = 1e-9;
fn sha(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn load(bytes: &[u8], expected: &str) -> Result<Golden, String> {
    use std::io::Read;
    let mut s = String::new();
    flate2::read::GzDecoder::new(bytes)
        .take(128 * 1024 * 1024)
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    if sha(&s) != expected {
        return Err("reference history checksum mismatch".into());
    }
    serde_json::from_str(&s).map_err(|e| e.to_string())
}
fn validate_refinement(engine: &str, factor: &str) -> Result<(), String> {
    if sha(ENGINE) != ENGINE_SHA || engine != ENGINE.replace(".670000", factor) {
        return Err("changed more than reference timestep".into());
    }
    Ok(())
}
fn validate(g: &Golden, engine: &str) -> Result<(), String> {
    if g.schema != "opencourant-golden-v1"
        || g.case != "LOIS/LOI35/NewTests/Coques/test2"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(engine)
        || g.channels.len() != 40
    {
        return Err("reference identity, deck hashes, termination or coverage mismatch".into());
    }
    if g.time.len()
        != if engine == sha(REFINED_ENGINE) {
            36293
        } else {
            72585
        }
        || g.time[0] != 0.0
        || *g.time.last().unwrap() < 3.999e-5
        || !g
            .time
            .iter()
            .all(|t| t.is_finite() && (0.0..=native::END).contains(t))
        || !g.time.windows(2).all(|w| w[1] > w[0])
    {
        return Err("incomplete reference trajectory".into());
    }
    for (name, c) in &g.channels {
        if c.values.len() != g.time.len() || !c.values.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid history {name}"));
        }
    }
    for (name, target, tolerance) in [("MASS", native::MASS, 1e-12), ("ADDED MASS", 0.0, 1e-12)] {
        if g.channels
            .get(name)
            .ok_or("missing mass history")?
            .values
            .iter()
            .any(|v| (v - target).abs() > tolerance)
        {
            return Err("reference mass changed".into());
        }
    }
    Ok(())
}
fn run() -> Result<QaResult, String> {
    validate_refinement(REFINED_ENGINE, ".000670")?;
    validate_refinement(HALF_ENGINE, ".000335")?;
    let load_start = std::time::Instant::now();
    let (first, half) = std::thread::scope(|s| {
        let h_first = s.spawn(|| load(REFINED, REFINED_SHA));
        let half = load(HALF, HALF_SHA);
        let first = h_first
            .join()
            .map_err(|_| "refined load thread panicked".to_string())?;
        Ok::<_, String>((first?, half?))
    })?;
    let load_ms = load_start.elapsed().as_millis() as u64;
    Ok(run_references(&first, &half)?.timing_ms("load_ms", load_ms))
}
fn run_references(original: &Golden, half: &Golden) -> Result<QaResult, String> {
    validate(original, &sha(REFINED_ENGINE))?;
    validate(half, &sha(HALF_ENGINE))?;
    if original.channels.keys().ne(half.channels.keys()) {
        return Err("reference coverage changed".into());
    }
    let solve_start = std::time::Instant::now();
    let (coarse, fine, smaller_probe) = std::thread::scope(|s| {
        let h_coarse = s.spawn(|| Observation::solve(DT, EPSILON));
        let h_fine = s.spawn(|| Observation::solve(DT / 2.0, EPSILON));
        let smaller = Observation::solve(DT / 2.0, EPSILON / 2.0);
        let coarse = h_coarse
            .join()
            .map_err(|_| "coarse solve thread panicked".to_string())?;
        let fine = h_fine
            .join()
            .map_err(|_| "fine solve thread panicked".to_string())?;
        Ok::<_, String>((coarse?, fine?, smaller?))
    })?;
    let solve_ms = solve_start.elapsed().as_millis() as u64;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .timing_ms("solve_ms", solve_ms)
        .reference("Original OpenCourant LAW35 physics at two independently refined external timesteps; complete histories preserved losslessly")
        .reference_checksum(format!("refined-sha256:{};half-sha256:{}",REFINED_SHA,HALF_SHA))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA};refined-engine-sha256:{};half-engine-sha256:{}",sha(REFINED_ENGINE),sha(HALF_ENGINE)))
        .dimension("original four-node shell, four free in-plane coordinates, full time 4e-5")
        .formulation("native Kelvin-state LAW35, QBAT assumed shear and default membrane viscosity; independent ordered-thickness shear sensitivity in the shell frame")
        .tolerance("all 39 physical histories at both external timesteps <=1%; native half-step <=0.1%; absolute RMS floor 1e-8; physical work balance <=1e-4; probe-size refinement <=0.1%; reference identity <=2e-6")
        .metric("native_end_time",fine.physical.last().unwrap().time).minimum("native_end_time",native::END);
    let work_scale = fine.physical.last().unwrap().work;
    let balance = fine
        .physical
        .iter()
        .map(|s| s.balance().abs() / work_scale)
        .fold(0.0_f64, f64::max);
    result = result
        .metric("native_physical_work_balance", balance)
        .maximum("native_physical_work_balance", 1e-4);
    let mut probe_change = 0.0_f64;
    let mut temporal = 0.0_f64;
    for (label, g) in [("refined", original), ("half", half)] {
        let mut reference_balance = 0.0_f64;
        for i in 0..g.time.len() {
            let get = |name: &str| {
                g.channels
                    .get(name)
                    .map(|c| c.values[i])
                    .ok_or("missing energy history")
            };
            let residual = get("NO NAME")? - get("INTERNAL ENERGY")? - get("KINETIC ENERGY")?
                + get("EXTERNAL WORK")?;
            reference_balance = reference_balance.max(residual.abs() / work_scale);
        }
        let key = format!("reference_identity:{label}");
        result = result.metric(&key, reference_balance).maximum(key, 2e-6);
        for (name, reference) in &g.channels {
            if name == "TIME STEP" {
                continue;
            }
            let mut error = 0.0;
            let mut scale = 0.0;
            let mut change = 0.0;
            let mut probe_error = 0.0;
            for (i, &time) in g.time.iter().enumerate() {
                let weight = 0.5
                    * (g.time.get(i + 1).copied().unwrap_or(time)
                        - if i > 0 { g.time[i - 1] } else { time });
                let observation_dt = g
                    .channels
                    .get("TIME STEP")
                    .ok_or("missing observation step")?
                    .values[i];
                let f = fine.at(time, name, observation_dt)?;
                let c = coarse.at(time, name, observation_dt)?;
                if !f.is_finite() || !c.is_finite() {
                    return Err("nonfinite native observation".into());
                }
                error += weight * (f - reference.values[i]).powi(2);
                scale += weight * reference.values[i].powi(2);
                change += weight * (f - c).powi(2);
                probe_error += weight * (f - smaller_probe.at(time, name, observation_dt)?).powi(2);
            }
            let floor = 1e-8 * g.time.last().unwrap().sqrt();
            let metric = format!("history_budget:{label}:{name}");
            result = result
                .metric(&metric, error.sqrt() / (floor + 0.01 * scale.sqrt()))
                .maximum(metric, 1.0);
            probe_change = probe_change.max(probe_error.sqrt() / (floor + 0.001 * scale.sqrt()));
            temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
        }
    }
    result = result
        .metric("probe_size_error_budget_fraction", probe_change)
        .maximum("probe_size_error_budget_fraction", 1.0)
        .metric("temporal_error_budget_fraction", temporal)
        .maximum("temporal_error_budget_fraction", 1.0);
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(e);
    }
    Ok(result)
}
fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(s) => println!("QA_RESULT: {s}"),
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
    fn complete_gate_passes_both_full_histories() {
        let r = run().unwrap();
        assert_eq!(r.status, QaStatus::Passed, "{:?}", r.message);
        r.release_eligible().unwrap();
    }
    #[test]
    fn coarse_original_reference_remains_a_failing_diagnostic() {
        let g: Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/LOIS/LOI35/NewTests/Coques/test2.json"
        ))
        .unwrap();
        let r = Observation::solve(DT, EPSILON).unwrap();
        let mut error = 0.0;
        let mut norm = 0.0;
        for (i, &t) in g.time.iter().enumerate() {
            let w = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            let reference = g.channels["NO NAME"].values[i];
            error += w
                * (r.at(t, "NO NAME", g.channels["TIME STEP"].values[i])
                    .unwrap()
                    - reference)
                    .powi(2);
            norm += w * reference.powi(2);
        }
        assert!(error.sqrt() > 0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt());
    }
    #[test]
    fn corrupted_shear_fails_with_other_histories_unchanged() {
        let mut a = load(REFINED, REFINED_SHA).unwrap();
        let b = load(HALF, HALF_SHA).unwrap();
        for v in &mut a
            .channels
            .get_mut("shell 1 FLEXPURSD00_th_3Dsolid ~3")
            .unwrap()
            .values
        {
            *v *= 1.1;
        }
        assert_eq!(run_references(&a, &b).unwrap().status, QaStatus::Failed);
    }
    #[test]
    fn refinement_hashes_mass_and_duration_fail_closed() {
        assert!(load(REFINED, HALF_SHA).is_err());
        assert!(
            validate_refinement(&REFINED_ENGINE.replace(".000000", ".000001"), ".000670").is_err()
        );
        let mut a = load(REFINED, REFINED_SHA).unwrap();
        a.channels.get_mut("ADDED MASS").unwrap().values[1] = 1e-6;
        assert!(validate(&a, &sha(REFINED_ENGINE)).is_err());
        let r = native::solve(DT).unwrap();
        assert!(native::at(&r[..10], 1e-8, "MASS", 1e-9).is_err());
    }
}
