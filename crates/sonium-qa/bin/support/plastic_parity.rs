//! Live full-field parity for the complete plastic rail and tensile bar.

// Rust guideline compliant 2026-02-21

#[path = "../oc_bench.rs"]
#[expect(dead_code, reason = "Only complete native plastic histories are used")]
pub(crate) mod engine;

use engine::NativePlasticityHistory;
use sha2::{Digest, Sha256};
use sonium_qa::rad::{
    RadExtendedCase, TimeHistory, bric_channel, engine_exe, probes_json, run_extended_case,
    write_extended_engine,
};
use sonium_qa::{QaResult, QaStatus};
use std::path::Path;

type Error = Box<dyn std::error::Error>;

// Same conservative budgets as the full plastic Taylor gate. These are
// acceptance limits, not a fit to the known rail/necking disagreements.
const PARITY: f64 = 0.03;
const TEMPORAL: f64 = 0.003;

pub(crate) fn relative(actual: &[f64], reference: &[f64]) -> Result<f64, Error> {
    if actual.is_empty()
        || actual.len() != reference.len()
        || actual.iter().chain(reference).any(|v| !v.is_finite())
    {
        return Err("aligned nonempty finite fields required".into());
    }
    let norm = reference.iter().map(|v| v * v).sum::<f64>();
    let error = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>();
    if norm == 0.0 {
        if error == 0.0 {
            return Ok(0.0);
        }
        return Err("nonzero field against zero reference".into());
    }
    let value = (error / norm).sqrt();
    if !value.is_finite() {
        return Err("nonfinite relative field error".into());
    }
    Ok(value)
}

fn history(run: &NativePlasticityHistory) -> Result<TimeHistory, Error> {
    if run.times_s.len() < 2
        || run.times_s[0] != 0.0
        || run.times_s.iter().any(|t| !t.is_finite())
        || run.times_s.windows(2).any(|w| w[0] >= w[1])
        || run.probe_channels.len() != run.probe_values.len()
        || run
            .probe_values
            .iter()
            .any(|v| v.len() != run.times_s.len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err("complete finite ordered native history required".into());
    }
    let channels = run
        .probe_channels
        .iter()
        .cloned()
        .zip(run.probe_values.iter().cloned())
        .collect::<std::collections::BTreeMap<_, _>>();
    if channels.len() != run.probe_channels.len() {
        return Err("duplicate native channels".into());
    }
    Ok(TimeHistory {
        times: run.times_s.clone(),
        channels,
    })
}

fn fields(
    case: &RadExtendedCase,
    positions: &[[f64; 3]],
    plastic: &[f64],
) -> Result<[Vec<f64>; 3], Error> {
    if positions.len() != case.base.th_nodes.len()
        || plastic.len() != case.base.mesh.bricks.len()
        || positions
            .iter()
            .flatten()
            .chain(plastic)
            .any(|v| !v.is_finite())
        || plastic.iter().any(|v| *v < 0.0)
    {
        return Err("all original structural nodes and plastic elements required".into());
    }
    let mut axial = Vec::new();
    let mut transverse = Vec::new();
    for (&id, p) in case.base.th_nodes.iter().zip(positions) {
        let original = case.base.mesh.nodes[id - 1];
        axial.push(p[0] - original[0]);
        transverse.extend([p[1] - original[1], p[2] - original[2]]);
    }
    Ok([axial, transverse, plastic.to_vec()])
}

// Material sections retain their identities after deformation. Measuring their
// area and centroid catches uniform extension and rigid rail rotation masquerading
// as necking/folding. End grips are excluded only from the neck localization test.
fn sections(case: &RadExtendedCase, positions: &[[f64; 3]]) -> Vec<(f64, f64, f64)> {
    let mut rows = case
        .base
        .th_nodes
        .iter()
        .zip(positions)
        .map(|(&id, p)| (case.base.mesh.nodes[id - 1][0], *p))
        .collect::<Vec<_>>();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut result = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let mut j = i + 1;
        while j < rows.len() && (rows[j].0 - rows[i].0).abs() < 1e-10 {
            j += 1;
        }
        let group = &rows[i..j];
        let width = |axis: usize| {
            group
                .iter()
                .map(|p| p.1[axis])
                .fold(f64::NEG_INFINITY, f64::max)
                - group
                    .iter()
                    .map(|p| p.1[axis])
                    .fold(f64::INFINITY, f64::min)
        };
        result.push((
            rows[i].0,
            group.iter().map(|p| p.1[0]).sum::<f64>() / group.len() as f64,
            width(1) * width(2),
        ));
        i = j;
    }
    result
}

fn phenomenon(
    mut result: QaResult,
    case: &RadExtendedCase,
    label: &str,
    positions: &[[f64; 3]],
    plastic: &[f64],
    trace: &TimeHistory,
) -> Result<QaResult, Error> {
    let peak = plastic.iter().copied().fold(0.0, f64::max);
    let name = format!("{label}_peak_plastic_strain");
    result = result.metric(&name, peak).minimum(&name, 0.1);
    let rows = sections(case, positions);
    if case.base.name == "necking_bar_full_plastic" {
        let gauge = rows
            .iter()
            .filter(|r| r.0 > 0.02 && r.0 < 0.08)
            .map(|r| r.2)
            .collect::<Vec<_>>();
        if gauge.len() < 3 {
            return Err("resolved neck gauge sections required".into());
        }
        let ratio = gauge.iter().copied().fold(f64::INFINITY, f64::min)
            / gauge.iter().copied().fold(0.0, f64::max);
        let name = format!("{label}_neck_area_ratio");
        result = result.metric(&name, ratio).maximum(&name, 0.95);
        let forces = trace.channel("FNX/RWALL/1")?;
        let peak = forces.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if peak <= 0.0 {
            return Err("nonzero tensile reaction required".into());
        }
        let name = format!("{label}_post_peak_force_ratio");
        result = result
            .metric(&name, forces.last().ok_or("missing force")?.abs() / peak)
            .maximum(&name, 0.98);
    } else {
        let folds = rows.windows(2).filter(|p| p[1].1 < p[0].1 - 1e-6).count();
        let name = format!("{label}_folded_section_intervals");
        result = result.metric(&name, folds as f64).minimum(&name, 1.0);
    }
    Ok(result)
}

fn compare(
    case: &RadExtendedCase,
    starter: &str,
    id: &str,
    reference: &TimeHistory,
    engine: &str,
    runs: &[NativePlasticityHistory; 2],
) -> Result<QaResult, Error> {
    let stop = case.base.stop_time_s;
    let time = *reference.times.last().ok_or("missing reference time")?;
    if reference.times.len() < 2
        || reference.times[0] != 0.0
        || reference.times.iter().any(|v| !v.is_finite())
        || reference.times.windows(2).any(|w| w[0] >= w[1])
        || time < stop - 1.05 * case.base.th_period_s
        || time > stop
    {
        return Err("complete ordered external physical history required".into());
    }
    let positions = case
        .base
        .th_nodes
        .iter()
        .map(|&id| {
            let mut p = case.base.mesh.nodes[id - 1];
            for (axis, tag) in ["DX", "DY", "DZ"].iter().enumerate() {
                p[axis] += reference.value_at(&format!("{tag}/{id}"), time)?;
            }
            Ok(p)
        })
        .collect::<Result<Vec<_>, sonium_qa::rad::RadError>>()?;
    let plastic = (1..=case.base.mesh.bricks.len())
        .map(|id| reference.value_at(&bric_channel("PLAS", id), time))
        .collect::<Result<Vec<_>, _>>()?;
    let external_fields = fields(case, &positions, &plastic)?;
    let engine_deck = write_extended_engine(case);
    let starter_hash = format!("{:x}", Sha256::digest(starter.as_bytes()));
    let engine_hash = format!("{:x}", Sha256::digest(engine_deck.as_bytes()));
    let mut result=QaResult::passed(id).requested_backend("cpu+opencourant").actual_backend("cpu+opencourant")
        .metric("external_reference_executed",1.0).minimum("external_reference_executed",1.0)
        .metric("external_reference_health_passed",1.0).minimum("external_reference_health_passed",1.0)
        .metric("native_parity_executed",1.0).minimum("native_parity_executed",1.0)
        .metric("profile_comparison_time_s",time)
        .input_checksum(format!("sha256:{starter_hash}:{engine_hash}"))
        .reference_checksum(format!("sha256:{:x}",Sha256::digest(format!("{reference:?}").as_bytes())))
        .reference(engine).dimension(format!("{}; {} bricks; full {stop}s",case.base.name,case.base.mesh.bricks.len()))
        .formulation("Original full plastic fixture, objective LAW36 native integration, all structural displacement and plastic fields at actual reference timestamp; complete force histories; half-CFL temporal check. Numerical same-mesh parity, not continuum convergence or experimental validation.")
        .tolerance("Field/history parity <=3%; half-CFL changes <=0.3%; work-ledger drift <=1%; no erosion; full duration; plastic localization/folding required in both arms.");
    let mut native_fields = Vec::new();
    let mut traces = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        if run.steps == 0
            || run.starter_sha256 != starter_hash
            || run.engine_deck_sha256 != engine_hash
            || run.profile_sample_time_s != Some(time)
            || run.node_ids
                != case
                    .base
                    .th_nodes
                    .iter()
                    .map(|&n| n as i64)
                    .collect::<Vec<_>>()
            || run.element_ids
                != (1..=case.base.mesh.bricks.len())
                    .map(|n| n as i64)
                    .collect::<Vec<_>>()
        {
            return Err(
                "matching deck hashes, original identities and actual native profile time required"
                    .into(),
            );
        }
        let trace = history(run)?;
        for (name, value, budget) in [
            ("stop_error_s", (run.final_time_s - stop).abs(), 1e-12),
            (
                "trace_stop_error_s",
                (trace.times.last().ok_or("empty trace")? - stop).abs(),
                1e-12,
            ),
            ("work_ledger_drift", run.relative_energy_drift, 0.01),
            ("eroded_elements", run.eroded_elements as f64, 0.0),
        ] {
            let name = format!("native_{i}_{name}");
            result = result.metric(&name, value).maximum(&name, budget);
        }
        native_fields.push(fields(
            case,
            &run.profile_sample_positions_m,
            &run.profile_sample_element_plastic_strain,
        )?);
        traces.push(trace);
    }
    result = result
        .metric(
            "half_cfl_step_ratio",
            runs[1].steps as f64 / runs[0].steps as f64,
        )
        .minimum("half_cfl_step_ratio", 1.5);
    for (i, label) in [
        "axial_displacement",
        "transverse_displacement",
        "plastic_strain",
    ]
    .iter()
    .enumerate()
    {
        let name = format!("{label}_relative_error");
        let temporal = format!("{label}_temporal_change");
        result = result
            .metric(&name, relative(&native_fields[1][i], &external_fields[i])?)
            .maximum(&name, PARITY)
            .metric(
                &temporal,
                relative(&native_fields[0][i], &native_fields[1][i])?,
            )
            .maximum(&temporal, TEMPORAL);
    }
    if runs[0].probe_channels != runs[1].probe_channels || runs[1].probe_channels.is_empty() {
        return Err("matching physical force channels required".into());
    }
    for (i, channel) in runs[1].probe_channels.iter().enumerate() {
        let external = reference.channel(channel)?;
        let values = traces
            .iter()
            .map(|h| {
                reference
                    .times
                    .iter()
                    .map(|&t| h.value_at(channel, t))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let name = format!("history_{i}_relative_error");
        let temporal = format!("history_{i}_temporal_change");
        result = result
            .metric(&name, relative(&values[1], external)?)
            .maximum(&name, PARITY)
            .metric(&temporal, relative(&values[0], &values[1])?)
            .maximum(&temporal, TEMPORAL);
    }
    result = phenomenon(result, case, "external", &positions, &plastic, reference)?;
    let matched_trace = TimeHistory {
        times: reference.times.clone(),
        channels: runs[1]
            .probe_channels
            .iter()
            .map(|channel| {
                let values = reference
                    .times
                    .iter()
                    .map(|&time| traces[1].value_at(channel, time))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((channel.clone(), values))
            })
            .collect::<Result<_, sonium_qa::rad::RadError>>()?,
    };
    result = phenomenon(
        result,
        case,
        "native",
        &runs[1].profile_sample_positions_m,
        &runs[1].profile_sample_element_plastic_strain,
        &matched_trace,
    )?;
    if case.base.name == "rail_crush_full_platens" {
        result = result
            .metric(
                "native_self_contact_peak_pairs",
                runs[1]
                    .self_contact_peak_pairs
                    .ok_or("missing self-contact observations")? as f64,
            )
            .minimum("native_self_contact_peak_pairs", 1.0);
    }
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn write_observations(
    path: &Path,
    run: &NativePlasticityHistory,
    times: &[f64],
) -> Result<(), Error> {
    let trace = history(run)?;
    let channels = run
        .probe_channels
        .iter()
        .map(|channel| {
            let values = times
                .iter()
                .map(|&t| trace.value_at(channel, t))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((channel.clone(), values))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>, sonium_qa::rad::RadError>>()?;
    let evidence = serde_json::json!({
        "scope":"Complete native integration; compact observations at independent reference times; admission is in result.json",
        "times_s":times,"channels":channels,"steps":run.steps,"final_time_s":run.final_time_s,
        "profile_sample_time_s":run.profile_sample_time_s,"node_ids":run.node_ids,"element_ids":run.element_ids,
        "positions_m":run.profile_sample_positions_m,"plastic_strain":run.profile_sample_element_plastic_strain,
        "starter_sha256":run.starter_sha256,"engine_deck_sha256":run.engine_deck_sha256,
        "integration_formulation":run.integration_formulation,"rigid_wall_formulation":run.rigid_wall_formulation,
        "bulk_viscosity_coefficients":run.bulk_viscosity_coefficients,"self_contact_execution":run.self_contact_execution,
        "self_contact_peak_pairs":run.self_contact_peak_pairs,"relative_work_ledger_drift":run.relative_energy_drift,
        "eroded_elements":run.eroded_elements,
    });
    std::fs::write(path, serde_json::to_vec(&evidence)?)?;
    Ok(())
}

/// Execute independent full-duration reference and native histories at two timesteps.
///
/// # Errors
/// Rejects unhealthy original probes, incomplete integrations and malformed evidence.
pub(crate) fn run(
    case: &RadExtendedCase,
    starter: &str,
    id: &str,
    healthy: bool,
    mut native: impl FnMut(&Path, f64, f64) -> Result<NativePlasticityHistory, String>,
) -> Result<QaResult, Error> {
    if !healthy {
        return Err("original elastic reference health failed".into());
    }
    case.validate()?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let work = std::env::temp_dir().join(format!(
        "sonium_{}_parity_{}_{stamp}",
        case.base.name,
        std::process::id()
    ));
    std::fs::create_dir(&work)?;
    std::fs::write(work.join(format!("{}_0000.rad", case.base.name)), starter)?;
    std::fs::write(
        work.join(format!("{}_0001.rad", case.base.name)),
        write_extended_engine(case),
    )?;
    std::fs::write(
        work.join("probes.json"),
        probes_json(&case.base, "live parity"),
    )?;
    println!(
        "Full plastic parity {}: independent reference; evidence in {}",
        case.base.name,
        work.display()
    );
    let output = run_extended_case(&work, &engine_exe().ok_or("OpenCourant required")?, case)?;
    let time = *output.history.times.last().ok_or("empty reference")?;
    println!("Full plastic parity {}: native full CFL", case.base.name);
    let coarse = native(&work, 1.0, time)?;
    write_observations(
        &work.join("native-full-cfl.json"),
        &coarse,
        &output.history.times,
    )?;
    println!("Full plastic parity {}: native half CFL", case.base.name);
    let fine = native(&work, 0.5, time)?;
    write_observations(
        &work.join("native-half-cfl.json"),
        &fine,
        &output.history.times,
    )?;
    let result = compare(
        case,
        starter,
        id,
        &output.history,
        &output.engine,
        &[coarse, fine],
    )?;
    std::fs::write(work.join("result.json"), result.to_json_line()?)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Synthetic observations exercise admission only; they are never solver evidence.
    fn evidence() -> (
        RadExtendedCase,
        String,
        TimeHistory,
        [NativePlasticityHistory; 2],
    ) {
        let mut base = sonium_qa::rad::cantilever_case();
        base.name = "necking_bar_full_plastic".into();
        base.mesh = sonium_qa::rad::cantilever_brick_mesh(10, 2, 2, 0.1, 0.01, 0.01).0;
        base.node_sets.clear();
        base.bcs.clear();
        base.cloads.clear();
        base.walls.clear();
        base.th_nodes = (1..=base.mesh.nodes.len()).collect();
        base.stop_time_s = 1.0;
        base.th_period_s = 0.01;
        let case = RadExtendedCase::wrap_elastic(base);
        let positions = case
            .base
            .mesh
            .nodes
            .iter()
            .map(|p| {
                let contraction = 0.9 - 0.4 * (-((p[0] - 0.05) / 0.01).powi(2)).exp();
                [p[0] * 1.4, p[1] * contraction, p[2] * contraction]
            })
            .collect::<Vec<_>>();
        let mut channels = std::collections::BTreeMap::new();
        for (i, p) in positions.iter().enumerate() {
            for (axis, tag) in ["DX", "DY", "DZ"].iter().enumerate() {
                let d = p[axis] - case.base.mesh.nodes[i][axis];
                channels.insert(format!("{tag}/{}", i + 1), vec![0.0, d / 2.0, d]);
            }
        }
        for i in 1..=case.base.mesh.bricks.len() {
            channels.insert(bric_channel("PLAS", i), vec![0.0, 0.2, 0.4]);
        }
        channels.insert("FNX/RWALL/1".into(), vec![0.0, 100.0, 80.0]);
        let external = TimeHistory {
            times: vec![0.0, 0.5, 1.0],
            channels,
        };
        let starter = sonium_qa::rad::write_extended_starter(&case);
        let run = NativePlasticityHistory {
            times_s: external.times.clone(),
            probe_channels: vec!["FNX/RWALL/1".into()],
            probe_values: vec![vec![0.0, 100.0, 80.0]],
            node_ids: case.base.th_nodes.iter().map(|&n| n as i64).collect(),
            element_ids: (1..=case.base.mesh.bricks.len())
                .map(|n| n as i64)
                .collect(),
            profile_sample_positions_m: positions,
            profile_sample_element_plastic_strain: vec![0.4; case.base.mesh.bricks.len()],
            profile_sample_time_s: Some(1.0),
            final_time_s: 1.0,
            steps: 10,
            starter_sha256: format!("{:x}", Sha256::digest(starter.as_bytes())),
            engine_deck_sha256: format!(
                "{:x}",
                Sha256::digest(write_extended_engine(&case).as_bytes())
            ),
            ..Default::default()
        };
        let mut fine = run.clone();
        fine.steps = 20;
        (case, starter, external, [run, fine])
    }

    #[test]
    fn complete_comparison_rejects_forged_or_inaccurate_evidence() {
        let (case, starter, external, runs) = evidence();
        assert!(
            compare(&case, &starter, "test", &external, "test", &runs)
                .unwrap()
                .release_eligible()
                .is_ok()
        );
        for mutation in 0..9 {
            let mut bad = runs.clone();
            match mutation {
                0 => bad[1].profile_sample_element_plastic_strain.fill(0.0),
                1 => bad[1].profile_sample_positions_m.pop().map(|_| ()).unwrap(),
                2 => bad[1].starter_sha256.clear(),
                3 => bad[1].node_ids.swap(0, 1),
                4 => bad[1].profile_sample_time_s = Some(0.5),
                5 => bad[1].final_time_s = 0.5,
                6 => bad[1].eroded_elements = 1,
                7 => bad[1].relative_energy_drift = 0.1,
                _ => bad[1].probe_values[0][1] *= 1.2,
            }
            assert!(
                !compare(&case, &starter, "test", &external, "test", &bad)
                    .is_ok_and(|r| r.release_eligible().is_ok()),
                "mutation {mutation}"
            );
        }
        let mut uniform = runs.clone();
        for run in &mut uniform {
            for (p, original) in run
                .profile_sample_positions_m
                .iter_mut()
                .zip(&case.base.mesh.nodes)
            {
                p[1] = 0.8 * original[1];
                p[2] = 0.8 * original[2];
            }
        }
        // Even perfectly matching uniform thinning cannot demonstrate neck localization.
        let trace = history(&uniform[1]).unwrap();
        let result = phenomenon(
            QaResult::passed("test"),
            &case,
            "native",
            &uniform[1].profile_sample_positions_m,
            &uniform[1].profile_sample_element_plastic_strain,
            &trace,
        )
        .unwrap();
        assert!(result.release_eligible().is_err());
    }

    #[test]
    fn field_norm_rejects_missing_nonfinite_and_zero_reference_mismatch() {
        assert!(relative(&[], &[]).is_err());
        assert!(relative(&[1.0], &[1.0, 2.0]).is_err());
        assert!(relative(&[f64::NAN], &[1.0]).is_err());
        assert!(relative(&[1.0], &[0.0]).is_err());
        assert_eq!(relative(&[0.0], &[0.0]).unwrap(), 0.0);
        assert!((relative(&[1.04], &[1.0]).unwrap() - 0.04).abs() < 1e-12);
    }
    #[test]
    fn incomplete_or_duplicate_native_history_is_rejected() {
        let mut h = NativePlasticityHistory {
            times_s: vec![0.0, 1.0],
            probe_channels: vec!["force".into()],
            probe_values: vec![vec![0.0, 1.0]],
            ..Default::default()
        };
        assert!(history(&h).is_ok());
        h.times_s[1] = 0.0;
        assert!(history(&h).is_err());
        h.times_s[1] = 1.0;
        h.probe_channels.push("force".into());
        h.probe_values.push(vec![0.0, 1.0]);
        assert!(history(&h).is_err());
    }
}
