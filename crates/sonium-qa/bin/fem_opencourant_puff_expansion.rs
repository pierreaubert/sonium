//! Full original PUFF copper expansion: native EOS, plasticity and thermal work.
// Rust guideline compliant 2026-02-21

#[path = "support/puff_expansion.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.puff-expansion.native-parity.v1";
const REFERENCE: &str = include_str!("../goldens/miniqa/EOS/EOS_PUFF_2.json");
const STARTER_SHA: &str = "2bf734d98308817cea1b873c97b109b4bc7acee58715f91fa2784639a6ccf738";
const ENGINE_SHA: &str = "461a4e16b97dcfb628ee27c7698e3ca050304b77162b35aa02027101d38094b9";
const DT: f64 = 0.125;

fn validate(g: &Golden) -> Result<(), String> {
    if g.schema != "opencourant-golden-v1"
        || g.case != "EOS/EOS_PUFF_2"
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(ENGINE_SHA)
        || g.channels.len() != 55
    {
        return Err("reference identity, termination or physical coverage mismatch".into());
    }
    if g.time.len() < 1200
        || g.time[0] != 0.0
        || *g.time.last().unwrap() != native::END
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
            return Err(format!("invalid reference channel {name}"));
        }
    }
    Ok(())
}
fn compare(g: &Golden, source: &str) -> Result<QaResult, String> {
    validate(g)?;
    let coarse = native::solve(DT)?;
    let fine = native::solve(DT / 2.0)?;
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("OpenCourant original EOS/EOS_PUFF_2; original unrefined reference")
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(source.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};engine-sha256:{ENGINE_SHA}"))
        .dimension("original eight-node brick, all 24 prescribed nodal DOFs, full 1200 time units")
        .formulation("native PUFF EOS coupled to Johnson-Cook deviatoric return, solid EOS thermal convention and assembled nodal work")
        .tolerance("all 54 physical histories L2 <=1%; half-step <=0.1%; absolute RMS floor 1e-8; work balance <=1e-4; volume compatibility <=1e-10; reference identity <=2e-6")
        .metric("native_end_time",fine.last().unwrap().time).minimum("native_end_time",native::END);
    let work_scale = fine
        .iter()
        .map(|s| s.external_work.abs())
        .fold(0.0_f64, f64::max);
    let balance = fine
        .iter()
        .map(|s| s.balance().abs() / work_scale)
        .fold(0.0_f64, f64::max);
    let volume = fine.iter().map(|s| s.volume_defect).fold(0.0_f64, f64::max);
    let mut reference_balance = 0.0_f64;
    for i in 0..g.time.len() {
        let get = |name: &str| {
            g.channels
                .get(name)
                .map(|c| c.values[i])
                .ok_or_else(|| format!("missing {name}"))
        };
        let residual = get("NO NAME")? - get("INTERNAL ENERGY")? - get("KINETIC ENERGY")?
            + get("EXTERNAL WORK")?;
        reference_balance = reference_balance.max(residual.abs() / work_scale);
    }
    result = result
        .metric("native_work_balance", balance)
        .maximum("native_work_balance", 1e-4)
        .metric("native_volume_compatibility", volume)
        .maximum("native_volume_compatibility", 1e-10)
        .metric("reference_energy_identity", reference_balance)
        .maximum("reference_energy_identity", 2e-6);
    let mut temporal = 0.0_f64;
    for (name, reference) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        let mut error = 0.0;
        let mut scale = 0.0;
        let mut change = 0.0;
        for (i, &t) in g.time.iter().enumerate() {
            let w = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
            let f = native::at(&fine, t, name)?;
            let c = native::at(&coarse, t, name)?;
            if !f.is_finite() || !c.is_finite() {
                return Err(format!("nonfinite native history {name}"));
            }
            error += w * (f - reference.values[i]).powi(2);
            scale += w * reference.values[i].powi(2);
            change += w * (f - c).powi(2);
        }
        let floor = 1e-8 * native::END.sqrt();
        let metric = format!("history_budget:{name}");
        result = result
            .metric(&metric, error.sqrt() / (floor + 0.01 * scale.sqrt()))
            .maximum(metric, 1.0);
        temporal = temporal.max(change.sqrt() / (floor + 0.001 * scale.sqrt()));
    }
    result = result
        .metric("temporal_error_budget_fraction", temporal)
        .maximum("temporal_error_budget_fraction", 1.0);
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(e);
    }
    Ok(result)
}
fn run() -> Result<QaResult, String> {
    let golden = serde_json::from_str(REFERENCE).map_err(|e| e.to_string())?;
    compare(&golden, REFERENCE)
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
    fn original_coupled_expansion_passes_every_history() {
        let result = run().unwrap();
        assert_eq!(result.status, QaStatus::Passed, "{:?}", result.message);
        result.release_eligible().unwrap();
    }

    #[test]
    fn temperature_corruption_is_not_hidden_by_global_energy_agreement() {
        let mut g: Golden = serde_json::from_str(REFERENCE).unwrap();
        for temperature in &mut g.channels.get_mut("th_3Dsolid 1 ~11").unwrap().values {
            *temperature += 100.0;
        }
        let result = compare(&g, REFERENCE).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
    }

    #[test]
    fn incomplete_reference_and_unknown_channels_fail_closed() {
        let mut g: Golden = serde_json::from_str(REFERENCE).unwrap();
        g.time.pop();
        assert!(validate(&g).is_err());
        let run = native::solve(0.25).unwrap();
        assert!(native::at(&run, 10.0, "th_nodes 999 ~3").is_err());
        assert!(native::at(&run, native::END + 1.0, "MASS").is_err());
        assert!(native::solve(0.3).is_err());
    }

    #[test]
    fn native_plastic_strain_closes_the_logarithmic_decomposition() {
        let run = native::solve(0.25).unwrap();
        let last = run.last().unwrap();
        let shear = 1.30 / (2.0 * (1.0 + 0.34));
        let equivalent = last.stress[2] - last.stress[0];
        let total = (2.0 / 3.0) * 2.6_f64.ln();
        assert!((last.plastic_strain + equivalent / (3.0 * shear) - total).abs() < 1e-8);
        assert!(run.iter().all(|s| s.balance().abs() < 1e-10));
        let minimum = run
            .iter()
            .map(|s| s.temperature)
            .fold(f64::INFINITY, f64::min);
        assert!(minimum < 160.0 && last.temperature > minimum + 20.0);
    }
}
