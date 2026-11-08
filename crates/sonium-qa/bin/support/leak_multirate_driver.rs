//! Diagnostic histories for independently refined gas and structural intervals.

// Rust guideline compliant 2026-10-09
use super::{history, native};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
};

fn model(case: &str) -> Result<native::Coupled, String> {
    native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original")
            .join(case)
            .join("RBPLI_0000.rad"),
        0.9_f32 as f64,
    )
}

fn endpoint(state: &native::Coupled) -> Result<serde_json::Value, String> {
    let mut translation = 0.;
    let mut rotation = 0.;
    for node in state.mechanics.nodes.values() {
        for axis in 0..3 {
            translation += 0.5 * node.parameters.mass * node.state.velocity[axis].powi(2);
            rotation += 0.5 * node.parameters.inertia * node.state.angular[axis].powi(2);
        }
    }
    Ok(
        serde_json::json!({"kinetic_translation":translation,"kinetic_rotation":rotation,
        "volume":state.pressure_loads()?.volume,"gas_volume":state.gas.physical_volume(),
        "gas_reported_work":state.gas.state.reported_work,"gas_pressure_work":state.gas.state.pressure_work}),
    )
}

/// Runs explicitly requested diagnostic intervals and writes all original histories.
///
/// # Errors
/// Rejects invalid CLI arguments, existing output paths, or failing integration.
pub(crate) fn run(case: &str) -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(4..=6).contains(&args.len()) {
        return Err(
            "expected END_MS STRUCTURAL_DT_MS GAS_DT_MS NEW_HISTORY_PATH [AUDIT_GAS_WORK [AUDIT_COUPLED_WORK]]".into(),
        );
    }
    let parse = |index: usize| args[index].parse::<f64>().map_err(|e| e.to_string());
    let end = parse(0)?;
    let macro_dt = parse(1)?;
    let gas_dt = parse(2)?;
    let audit_work = args
        .get(4)
        .map(|v| v.parse::<bool>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(false);
    let audit_coupled = args
        .get(5)
        .map(|v| v.parse::<bool>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(false);
    if [end, macro_dt, gas_dt]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || end > 40.
    {
        return Err("finite positive intervals and diagnostic END<=40 required".into());
    }
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&args[3])
            .map_err(|e| e.to_string())?,
    );
    let summary = trajectory(
        case,
        Controls {
            end,
            macro_dt,
            gas_dt,
            audit_work,
            audit_coupled,
        },
        &mut writer,
    )?;
    println!("{summary}");
    println!("SUCCESS: diagnostic gas subcycling completed");
    Ok(())
}

/// Explicit independent gas and structural integration controls.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) end: f64,
    pub(crate) macro_dt: f64,
    pub(crate) gas_dt: f64,
    pub(crate) audit_work: bool,
    pub(crate) audit_coupled: bool,
}

/// Integrates original physical inputs and retains every original history channel.
///
/// # Errors
/// Rejects invalid intervals, failed physical operators, or output errors.
pub(crate) fn trajectory(
    case: &str,
    controls: Controls,
    writer: &mut dyn Write,
) -> Result<serde_json::Value, String> {
    let Controls {
        end,
        macro_dt,
        gas_dt,
        audit_work,
        audit_coupled,
    } = controls;
    if [end, macro_dt, gas_dt]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || end > 40.
    {
        return Err("finite positive intervals and diagnostic END<=40 required".into());
    }
    let mut state = model(case)?;
    if audit_coupled {
        state.mechanics.enable_shell_work_audit();
    }
    let initial_work_state = audit_coupled.then(|| endpoint(&state)).transpose()?;
    let write = |writer: &mut dyn Write, state: &native::Coupled| -> Result<(), String> {
        let _span = native::multirate::profile::span(
            native::multirate::profile::stage::HISTORY_WRITE,
        );
        let row = serde_json::json!({"time":state.mechanics.time,
            "original_histories":history::observe(state, macro_dt.min(state.timestep_limit()))?,
            "full_case_qualified":false,"physical_work_certified":false});
        serde_json::to_writer(&mut *writer, &row).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())
    };
    write(writer, &state)?;
    let mut output_index = 1_u64;
    let mut steps = 0_u64;
    let mut gas_steps = 0_u64;
    let mut iterations = 0_u64;
    let mut worst_mismatch: f64 = 0.;
    let mut maximum_structural_dt: f64 = 0.;
    let mut gas_work = (audit_work || audit_coupled).then(native::thermo::work::Ledger::default);
    let mut coupled_work = audit_coupled.then(native::multirate::work::Ledger::default);
    while state.mechanics.time < end {
        // Integer endpoint scheduling avoids a spurious near-zero terminal
        // gas step caused by repeatedly accumulating the structural interval.
        let endpoint = ((steps + 1) as f64 * macro_dt).min(end);
        let dt = endpoint - state.mechanics.time;
        let response = if let Some(ledger) = coupled_work {
            state.advance_subcycled_work(dt, gas_dt, ledger)?
        } else if let Some(ledger) = gas_work {
            state.advance_subcycled_audited(dt, gas_dt, ledger)?
        } else {
            state.advance_subcycled(dt, gas_dt)?
        };
        gas_work = response.gas_work;
        coupled_work = response.work;
        maximum_structural_dt = maximum_structural_dt.max(dt);
        steps += 1;
        gas_steps += response.substeps as u64;
        iterations += response.iterations as u64;
        worst_mismatch = worst_mismatch.max(response.geometry_mismatch);
        if state.mechanics.time >= output_index as f64 * 0.001 || state.mechanics.time >= end {
            write(writer, &state)?;
            writer.flush().map_err(|e| e.to_string())?;
            output_index += 1;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    native::multirate::profile::report();
    Ok(
        serde_json::json!({"case":case,"end":end,"structural_steps":steps,
        "gas_steps":gas_steps,"coupling_iterations":iterations,"maximum_geometry_mismatch":worst_mismatch,
        "maximum_structural_dt":maximum_structural_dt,
        "gas_work":gas_work,
        "coupled_work":coupled_work,
        "initial_work_state":initial_work_state,
        "final_work_state":audit_coupled.then(||endpoint(&state)).transpose()?,
        "full_case_qualified":false,"physical_work_certified":false}),
    )
}

#[cfg(test)]
pub(crate) fn check(case: &str) {
    let controls = Controls {
        end: 0.001,
        macro_dt: 0.00003125,
        gas_dt: 0.000000125,
        audit_work: true,
        audit_coupled: true,
    };
    for invalid in [
        Controls {
            end: f64::NAN,
            ..controls
        },
        Controls {
            end: 41.,
            ..controls
        },
        Controls {
            macro_dt: 0.,
            ..controls
        },
        Controls {
            gas_dt: f64::NAN,
            ..controls
        },
    ] {
        let mut output = Vec::new();
        assert!(trajectory(case, invalid, &mut output).is_err());
        assert!(output.is_empty(), "invalid controls wrote a trajectory");
    }
    let mut output = Vec::new();
    let summary = trajectory(case, controls, &mut output).expect("shared complete trajectory");
    let rows: Vec<serde_json::Value> = output
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["time"], 0.);
    assert_eq!(rows[1]["time"], controls.end);
    assert!(
        rows.iter()
            .all(|r| r["original_histories"].as_object().unwrap().len() == 36)
    );
    assert_eq!(summary["structural_steps"], 32);
    assert_eq!(
        summary["coupled_work"]["gas"]["steps"],
        summary["gas_steps"]
    );
    for component in ["nodal", "shell", "pressure", "contact"] {
        assert_eq!(summary["coupled_work"][component]["steps"], 32);
    }
    assert_eq!(summary["full_case_qualified"], false);
    assert_eq!(summary["physical_work_certified"], false);
    let mut state = model(case).expect("original coupled startup");
    let old_gas = state.gas.state;
    let old_nodes: Vec<_> = state.mechanics.nodes.values().map(|n| n.state).collect();
    for (dt, gas_dt) in [(f64::NAN, 1e-7), (1e-5, 0.), (1e-5, 1e-15)] {
        assert!(
            state.advance_subcycled(dt, gas_dt).is_err(),
            "invalid intervals must fail"
        );
        assert_eq!(state.gas.state, old_gas, "rejected integration changed gas");
        assert_eq!(
            state.mechanics.time, 0.,
            "rejected integration changed time"
        );
        assert_eq!(
            state
                .mechanics
                .nodes
                .values()
                .map(|n| n.state)
                .collect::<Vec<_>>(),
            old_nodes,
            "rejected integration changed nodes"
        );
    }
    let mut audited = state.clone();
    let mut fully_audited = state.clone();
    fully_audited.mechanics.enable_shell_work_audit();
    let mut coupled = native::multirate::work::Ledger::default();
    let mut work = native::thermo::work::Ledger::default();
    let mut accepted_substeps = 0;
    for _ in 0..3 {
        let result = state
            .advance_subcycled(0.00003125, 0.000000125)
            .expect("native gas/structure predictor must converge");
        let measured = audited
            .advance_subcycled_audited(0.00003125, 0.000000125, work)
            .expect("every gas substep must satisfy caloric accounting");
        work = measured.gas_work.expect("requested gas ledger");
        let measured = fully_audited
            .advance_subcycled_work(0.00003125, 0.000000125, coupled)
            .expect("all coupled work operators must close");
        coupled = measured.work.expect("requested coupled ledger");
        assert_eq!(
            coupled.nodal.steps, coupled.shell.steps,
            "shell work omitted a macrostep"
        );
        assert_eq!(
            coupled.nodal.steps, coupled.pressure.steps,
            "pressure work omitted a macrostep"
        );
        assert_eq!(
            fully_audited.gas.state, state.gas.state,
            "coupled audit changed gas"
        );
        assert_eq!(
            history::observe(&fully_audited, 0.00003125).expect("audited histories"),
            history::observe(&state, 0.00003125).expect("plain histories"),
            "coupled audit changed original histories"
        );
        accepted_substeps += measured.substeps;
        assert_eq!(
            work.steps, accepted_substeps,
            "gas audit omitted or duplicated substeps"
        );
        assert_eq!(
            audited.gas.state, state.gas.state,
            "gas audit changed thermodynamics"
        );
        assert_eq!(
            audited
                .mechanics
                .nodes
                .values()
                .map(|n| n.state)
                .collect::<Vec<_>>(),
            state
                .mechanics
                .nodes
                .values()
                .map(|n| n.state)
                .collect::<Vec<_>>(),
            "gas audit changed structural motion"
        );
        assert!(result.gas_dt <= 0.000000125, "gas cap exceeded");
        assert_eq!(
            result.mechanics.nodes.len(),
            old_nodes.len(),
            "incomplete nodal update"
        );
        assert_eq!(
            history::observe(&state, 0.00003125)
                .expect("all histories")
                .len(),
            36,
            "missing original histories"
        );
    }
    let before_full_gas = fully_audited.gas.state;
    let before_full_time = fully_audited.mechanics.time;
    let before_full_nodes: Vec<_> = fully_audited
        .mechanics
        .nodes
        .values()
        .map(|n| n.state)
        .collect();
    coupled.pressure.subcycle_endpoint_volume_defect = f64::NAN;
    assert!(
        fully_audited
            .advance_subcycled_work(0.00003125, 0.000000125, coupled)
            .is_err(),
        "invalid pressure accounting must reject the complete coupled step"
    );
    assert_eq!(
        fully_audited.gas.state, before_full_gas,
        "failed pressure audit changed gas"
    );
    assert_eq!(
        fully_audited.mechanics.time, before_full_time,
        "failed pressure audit advanced time"
    );
    assert_eq!(
        fully_audited
            .mechanics
            .nodes
            .values()
            .map(|n| n.state)
            .collect::<Vec<_>>(),
        before_full_nodes,
        "failed pressure audit changed nodes"
    );
    let before_audited = audited.gas.state;
    work.component_closure = f64::NAN;
    assert!(
        audited
            .advance_subcycled_audited(0.00003125, 0.000000125, work)
            .is_err(),
        "nonfinite work must reject the entire coupled step"
    );
    assert_eq!(
        audited.gas.state, before_audited,
        "failed work audit committed gas state"
    );
    let before = state.gas.state;
    assert!(
        state.advance_original_porous(1e-7).is_err(),
        "mode switching must fail"
    );
    assert_eq!(state.gas.state, before, "mode switch changed gas");
}
