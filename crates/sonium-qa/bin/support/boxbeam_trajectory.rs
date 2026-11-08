//! Shared original BOXBEAM trajectory and full drift work observations.

// Rust guideline compliant 2026-10-09
use super::{history, native, work, work_audit};
use std::io::Write;

/// Numerical controls for an independent original-input trajectory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) end: f64,
    pub(crate) dt: f64,
    pub(crate) target: f64,
    pub(crate) work: bool,
}

fn sample_work(
    ledger: &mut Option<work::Ledger>,
    state: &native::State,
    step: &native::Step,
    worst: &mut f64,
    audit: Option<&mut work_audit::Audit>,
) -> Result<Option<work::Sample>, String> {
    let Some(previous) = ledger.as_ref() else {
        return Ok(None);
    };
    let (next, sample) = previous.observe(state, step)?;
    if let Some(audit) = audit {
        audit.observe(&sample)?;
    }
    let scale = sample.internal_energy.abs()
        + sample.shell_work.physical_hourglass.abs()
        + sample.contact_potential.abs()
        + sample.contact_work.damping.abs()
        + sample.cross_kinetic.abs()
        + sample.work.constraint.abs()
        + sample.work.added_inertia.abs()
        + sample.work.timestep.abs();
    *worst = worst.max(sample.accounted_total_balance.abs() / scale.max(1.));
    *ledger = Some(next);
    Ok(Some(sample))
}

/// Integrates original physical inputs and retains original history scheduling.
///
/// # Errors
/// Rejects invalid controls, failed operators, incomplete work, or output failures.
pub(crate) fn run(options: &Controls, writer: &mut dyn Write) -> Result<serde_json::Value, String> {
    run_with_audit(options, writer, false).map(|(summary, _)| summary)
}

/// Integrates a fresh trajectory with independent checks at every work epoch.
///
/// # Errors
/// Rejects disabled work, invalid evolution, failed work identities, or output errors.
pub(crate) fn run_checked(
    options: &Controls,
    writer: &mut dyn Write,
) -> Result<(serde_json::Value, work_audit::Audit), String> {
    if !options.work {
        return Err("BOXBEAM gate requires independent work observations".into());
    }
    let (summary, audit) = run_with_audit(options, writer, true)?;
    Ok((
        summary,
        audit.ok_or("missing independently checked BOXBEAM work")?,
    ))
}

fn run_with_audit(
    options: &Controls,
    writer: &mut dyn Write,
    check_work: bool,
) -> Result<(serde_json::Value, Option<work_audit::Audit>), String> {
    if [options.end, options.dt, options.target]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || options.end > 8.01
    {
        return Err("diagnostic end must be positive and no later than original8.01".into());
    }
    let mut state = native::State::original()?;
    let mut ledger = history::Ledger::new(&state);
    let mut next_output = 0.;
    let mut samples = 0;
    let mut contact_pairs = 0;
    let mut work_ledger = options.work.then(work::Ledger::default);
    let mut worst_work = 0_f64;
    let mut audit = check_work.then(work_audit::Audit::default);
    // Opt-in stage timers (SONIUM_BOXBEAM_PROFILE): evaluate, history, work.
    let profile = std::env::var_os("SONIUM_BOXBEAM_PROFILE").is_some();
    let mut profile_ns = [0u128; 3];
    while state.time < options.end - 1e-12 * options.end {
        let controls = native::Controls {
            maximum_dt: options.dt.min(options.end - state.time),
            target: options.target,
            factor: 0.67,
            tolerance: 1e-11,
        };
        let t0 = profile.then(std::time::Instant::now);
        let step = state.evaluate(controls).map_err(|e| {
            format!(
                "BOXBEAM history cycle{} time{}:{e}",
                state.cycle, state.time
            )
        })?;
        if let Some(t) = t0 {
            profile_ns[0] += t.elapsed().as_nanos();
        }
        let t1 = profile.then(std::time::Instant::now);
        let report = history::observe(&state, &step, &ledger)?;
        if let Some(t) = t1 {
            profile_ns[1] += t.elapsed().as_nanos();
        }
        if let Some(audit) = &mut audit {
            audit.maximum_executed_dt = audit.maximum_executed_dt.max(step.dt);
            audit.active_cap_steps += usize::from(step.dt == options.dt);
        }
        let t2 = profile.then(std::time::Instant::now);
        let work_sample = sample_work(
            &mut work_ledger,
            &state,
            &step,
            &mut worst_work,
            audit.as_mut(),
        )?;
        if let Some(t) = t2 {
            profile_ns[2] += t.elapsed().as_nanos();
        }
        if state.time + 1e-12 >= next_output {
            let mut row = serde_json::json!({"time":state.time,"timestep":step.dt,"original_histories":report.channels});
            if let Some(sample) = &work_sample {
                row["work"] = serde_json::to_value(sample).map_err(|e| e.to_string())?;
            }
            serde_json::to_writer(&mut *writer, &row).map_err(|e| e.to_string())?;
            writeln!(writer).map_err(|e| e.to_string())?;
            samples += 1;
            // Original TFILE scheduling samples a force epoch at/after each
            // threshold. Keep the actual time; never resample or drop channels.
            while next_output <= state.time + 1e-12 {
                next_output += 0.01;
            }
        }
        contact_pairs += step.contact.pairs.len();
        ledger = report.ledger;
        state.commit(step);
    }
    if profile {
        eprintln!(
            "BOXBEAM_PROFILE steps={} evaluate_s={:.3} history_s={:.3} work_s={:.3}",
            state.cycle,
            profile_ns[0] as f64 / 1e9,
            profile_ns[1] as f64 / 1e9,
            profile_ns[2] as f64 / 1e9,
        );
        let ns = native::profile_snapshot();
        eprintln!(
            "BOXBEAM_EVAL_PROFILE shells_s={:.3} contact_s={:.3} mass_build_s={:.3} mass_solve_s={:.3}",
            ns[0] as f64 / 1e9,
            ns[1] as f64 / 1e9,
            ns[2] as f64 / 1e9,
            ns[3] as f64 / 1e9,
        );
    }
    writer.flush().map_err(|e| e.to_string())?;
    let mut summary = serde_json::json!({"steps":state.cycle,"time":state.time,"samples":samples,"physical_histories":37,
        "target":options.target,"maximum_dt":options.dt,"contact_pair_evaluations":contact_pairs,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Independent native BOXBEAM force-epoch histories from physical inputs and native reporting ledgers. All37 original physical channels retained. Full source/native convergence and independent physical-work qualification remain required."});
    if work_ledger.is_some() {
        // Observe the completed final drift with a diagnostic endpoint kick.
        // No extra drift is committed and no TFILE history sample is added.
        let endpoint = state.evaluate(native::Controls {
            maximum_dt: options.dt,
            target: options.target,
            factor: 0.67,
            tolerance: 1e-11,
        })?;
        let sample = sample_work(
            &mut work_ledger,
            &state,
            &endpoint,
            &mut worst_work,
            audit.as_mut(),
        )?;
        summary["work_audit"] = serde_json::json!({"last":sample,"worst_relative_accounted_total_balance":worst_work,
            "physical_work_certified":false,"full_case_qualified":false});
    }
    if let Some(audit) = &audit {
        audit.finish(state.cycle, options.end)?;
    }
    Ok((summary, audit))
}
