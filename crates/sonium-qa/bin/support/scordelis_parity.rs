//! Live nonlinear roof displacement-field and timestep parity.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use sonium_qa::rad::{
    RadExtendedCase, TimeHistory, engine_exe, run_extended_case, write_extended_engine,
    write_extended_starter,
};
use sonium_qa::{QaResult, QaStatus};

type Error = Box<dyn std::error::Error>;

#[derive(serde::Deserialize)]
struct History {
    times_s: Vec<f64>,
    observations: Vec<Vec<f64>>,
    steps: usize,
}

fn norm(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err("complete finite roof fields required".into());
    }
    let denominator = b.iter().map(|x| x * x).sum::<f64>();
    if denominator <= 0.0 {
        return Err("nonzero roof field required".into());
    }
    Ok((a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / denominator).sqrt())
}

fn native_trace(
    value: &serde_json::Value,
    nodes: usize,
) -> Result<(TimeHistory, usize, f64), Error> {
    let history: History = serde_json::from_value(value["history"].clone())?;
    if history.times_s.len() < 2
        || history.times_s[0] != 0.0
        || history.times_s.iter().any(|v| !v.is_finite())
        || history.times_s.windows(2).any(|w| w[0] >= w[1])
        || history.times_s.last() != Some(&8.0)
        || history.steps == 0
        || history.observations.len() != history.times_s.len()
        || history
            .observations
            .iter()
            .any(|v| v.len() != 6 * nodes || v.iter().any(|x| !x.is_finite()))
    {
        return Err("complete eight-second native roof and every nodal DOF required".into());
    }
    let mut channels = std::collections::BTreeMap::new();
    for node in 0..nodes {
        for (axis, tag) in ["DX", "DY", "DZ"].iter().enumerate() {
            channels.insert(
                format!("{tag}/{}", node + 1),
                history
                    .observations
                    .iter()
                    .map(|v| v[6 * node + axis])
                    .collect(),
            );
        }
    }
    let energy = value["final_physical_energy_balance_relative_error"]
        .as_f64()
        .ok_or("missing physical energy balance")?;
    Ok((
        TimeHistory {
            times: history.times_s,
            channels,
        },
        history.steps,
        energy,
    ))
}

fn hold_field(history: &TimeHistory, times: &[f64], nodes: usize) -> Result<Vec<f64>, Error> {
    if times.is_empty() {
        return Err("empty roof hold window".into());
    }
    let mut field = Vec::new();
    for node in 1..=nodes {
        for tag in ["DX", "DY", "DZ"] {
            let values = times
                .iter()
                .map(|&t| history.value_at(&format!("{tag}/{node}"), t))
                .collect::<Result<Vec<_>, _>>()?;
            field.push(values.iter().sum::<f64>() / values.len() as f64);
        }
    }
    Ok(field)
}

/// Compare full nonlinear roof fields at the independent reference timestamps.
///
/// # Errors
/// Rejects unhealthy reference probes, changed geometry and incomplete native histories.
pub(crate) fn run(original: &RadExtendedCase, id: &str, healthy: bool) -> Result<QaResult, Error> {
    if !healthy {
        return Err("original roof reference health failed".into());
    }
    let cells = (original.shells.quads.len() as f64).sqrt() as usize;
    let canonical = super::scordelis_native::refined_case(cells)?;
    if write_extended_starter(&canonical) != write_extended_starter(original) {
        return Err("original roof fixture identity changed".into());
    }
    let mut case = original.clone();
    case.base.th_nodes = (1..=case.base.mesh.nodes.len()).collect();
    let starter = write_extended_starter(&case);
    let deck = write_extended_engine(&case);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let work = std::env::temp_dir().join(format!(
        "sonium_scordelis_parity_{}_{stamp}",
        std::process::id()
    ));
    std::fs::create_dir(&work)?;
    std::fs::write(work.join(format!("{}_0000.rad", case.base.name)), &starter)?;
    std::fs::write(work.join(format!("{}_0001.rad", case.base.name)), &deck)?;
    println!("Full roof field reference; evidence in {}", work.display());
    let output = run_extended_case(&work, &engine_exe().ok_or("OpenCourant required")?, &case)?;
    let reference = &output.history;
    if reference.times.len() < 2
        || reference.times[0] != 0.0
        || reference.times.iter().any(|t| !t.is_finite())
        || reference.times.windows(2).any(|w| w[0] >= w[1])
        || *reference.times.last().ok_or("empty reference")? < 8.0 - 1.05 * case.base.th_period_s
        || *reference.times.last().ok_or("empty reference")? > 8.0
    {
        return Err("complete eight-second external roof history required".into());
    }
    let times = reference
        .times
        .iter()
        .copied()
        .filter(|t| *t >= 5.5)
        .collect::<Vec<_>>();
    let nodes = case.base.mesh.nodes.len();
    let external = hold_field(reference, &times, nodes)?;
    let mut runs = Vec::new();
    for scale in [1.0, 0.5] {
        let value = super::scordelis_native::quadrilateral::full_history(cells, scale)?;
        std::fs::write(
            work.join(format!("native-{scale}.json")),
            serde_json::to_vec(&value)?,
        )?;
        runs.push(native_trace(&value, nodes)?);
    }
    let fields = runs
        .iter()
        .map(|r| hold_field(&r.0, &times, nodes))
        .collect::<Result<Vec<_>, _>>()?;
    let channel = &original.base.probes[0].channel;
    let edge = reference.channel(channel)?;
    let traces = runs
        .iter()
        .map(|r| {
            reference
                .times
                .iter()
                .map(|&t| r.0.value_at(channel, t))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut result=QaResult::passed(id).requested_backend("cpu+opencourant").actual_backend("cpu+opencourant")
        .metric("external_reference_executed",1.0).minimum("external_reference_executed",1.0)
        .metric("external_reference_health_passed",1.0).minimum("external_reference_health_passed",1.0)
        .metric("native_parity_executed",1.0).minimum("native_parity_executed",1.0)
        .metric("hold_displacement_field_relative_error",norm(&fields[1],&external)?).maximum("hold_displacement_field_relative_error",0.03)
        .metric("hold_field_temporal_change",norm(&fields[0],&fields[1])?).maximum("hold_field_temporal_change",0.003)
        .metric("edge_history_relative_error",norm(&traces[1],edge)?).maximum("edge_history_relative_error",0.03)
        .metric("edge_history_temporal_change",norm(&traces[0],&traces[1])?).maximum("edge_history_temporal_change",0.003)
        .metric("half_cfl_step_ratio",runs[1].1 as f64/runs[0].1 as f64).minimum("half_cfl_step_ratio",1.5)
        .input_checksum(format!("sha256:{:x}",Sha256::digest(format!("{starter}{deck}").as_bytes())))
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(format!("{reference:?}").as_bytes())))
        .reference(output.engine).dimension(format!("original complete {cells}x{cells} roof; physical gravity ramp/hold to 8s"))
        .formulation("Native nonlinear corotational MITC4; physical mass, original diaphragms; full nodal displacement hold means sampled at actual external epochs and complete edge trajectory. Same-mesh numerical parity only; linear MacNeal accuracy and continuum convergence are separate.")
        .tolerance("Full-field and edge-history parity <=3%; half-timestep changes <=0.3%; physical energy balance <=1%; no load scaling or damping.");
    for (i, run) in runs.iter().enumerate() {
        let name = format!("native_{i}_physical_energy_error");
        result = result.metric(&name, run.2).maximum(&name, 0.01);
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    std::fs::write(work.join("result.json"), result.to_json_line()?)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_roof_cannot_supply_parity_evidence() {
        let value = serde_json::json!({"history":{"times_s":[0.0,4.0],"observations":vec![vec![0.0;6];2],"steps":2},"final_physical_energy_balance_relative_error":0.0});
        assert!(native_trace(&value, 1).is_err());
        assert!(norm(&[f64::NAN], &[1.0]).is_err());
        assert!(norm(&[], &[]).is_err());
    }
}
