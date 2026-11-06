//! Emits every original IDEL physical history from independent native dynamics.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_history.rs"]
mod history;
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
#[path = "../bin/support/idel_work.rs"]
mod work;
use clap::Parser;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
};
#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0.05)]
    end: f64,
    #[arg(long, default_value_t = 0.0001)]
    maximum_dt: f64,
    #[arg(long, default_value_t = 5000000)]
    maximum_cycles: usize,
    #[arg(long)]
    work: bool,
    /// Use the same inactive-floor policy as the admitted source refinements.
    #[arg(long)]
    refined: bool,
}
fn run(a: &Args) -> Result<serde_json::Value, String> {
    let mut state = if a.refined {
        native::State::refined()?
    } else {
        native::State::original()?
    };
    if !a.end.is_finite()
        || a.end <= 0.
        || a.end > state.shells.model.end
        || !a.maximum_dt.is_finite()
        || a.maximum_dt <= 0.
    {
        return Err("invalid original IDEL history interval/step".into());
    }
    let mut output = BufWriter::new(File::create_new(&a.output).map_err(|e| e.to_string())?);
    let mut ledger = history::Ledger::new();
    let mut samples = 0;
    let mut pairs = 0;
    let mut work_ledger = a.work.then(work::Ledger::default);
    let mut worst_work = 0_f64;
    let mut worst_accounted = 0_f64;
    let mut worst_fully_accounted = 0_f64;
    let mut last_work = None;
    let mut minimum_shell_dt = f64::INFINITY;
    let mut minimum_nodal_dt = f64::INFINITY;
    let mut minimum_contact_dt = f64::INFINITY;
    loop {
        let final_epoch = state.time >= a.end;
        if state.cycle >= a.maximum_cycles {
            return Err(format!("IDEL cycle limit at{}", state.time));
        }
        let maximum_dt = if final_epoch {
            a.maximum_dt
        } else {
            a.maximum_dt.min(a.end - state.time)
        };
        let step = state
            .evaluate(maximum_dt)
            .map_err(|e| format!("IDEL cycle{},time{}:{e}", state.cycle, state.time))?;
        let report = history::observe(&state, &step, &ledger)?;
        minimum_shell_dt = minimum_shell_dt.min(step.controller.shell_dt);
        minimum_nodal_dt = minimum_nodal_dt.min(step.controller.nodal_dt);
        minimum_contact_dt = minimum_contact_dt.min(step.controller.contact_kinematic_dt);
        let mut row = serde_json::json!({"time":state.time,"cycle":state.cycle,"timestep":step.dt,"original_histories":report.channels});
        if let Some(w) = work_ledger.as_mut() {
            let sample = w.observe(&state, &step, report.ledger.friction_work)?;
            worst_work = worst_work.max(sample.relative_raw_total_balance);
            worst_accounted = worst_accounted.max(sample.relative_accounted_total_balance);
            worst_fully_accounted =
                worst_fully_accounted.max(sample.relative_fully_accounted_total_balance);
            row["work"] = serde_json::to_value(&sample).map_err(|e| e.to_string())?;
            last_work = Some(sample);
        }
        serde_json::to_writer(&mut output, &row).map_err(|e| e.to_string())?;
        writeln!(&mut output).map_err(|e| e.to_string())?;
        samples += 1;
        pairs += step.contact.pairs.len();
        if final_epoch {
            break;
        }
        ledger = report.ledger;
        state.commit(step);
    }
    output.flush().map_err(|e| e.to_string())?;
    let mut summary = serde_json::json!({"case":"INTERF/INT_7/idel7=2","steps":state.cycle,"time":state.time,"samples":samples,"physical_histories":70,"maximum_dt":a.maximum_dt,"contact_pair_evaluations":pairs,"full_case_qualified":false,"physical_work_certified":false,"controller_audit":{"admitted_without_floor_activation":true,"epochs":samples,"minimum_shell_dt":minimum_shell_dt,"minimum_nodal_dt":minimum_nodal_dt,"minimum_unscaled_contact_kinematic_dt":minimum_contact_dt},"work_audit":{"last":last_work,"worst_relative_raw_total_balance":worst_work,"worst_relative_accounted_total_balance":worst_accounted,"worst_relative_fully_accounted_total_balance":worst_fully_accounted,"physical_work_certified":false},"scope":"All70 original physical histories, every native force epoch through END0.05, from virgin physical shell/rigid/contact state. Source/native refinement and independent physical-work gates remain required."});
    summary["original_controls"] = serde_json::json!(!a.refined);
    summary["cst_target"] = serde_json::json!(if a.refined { 1e-12 } else { 1e-6 });
    summary["scope"] = serde_json::json!(
        "All70 histories through the requested END from virgin shell/rigid/contact state. This diagnostic alone does not qualify the complete original case."
    );
    Ok(summary)
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&run(&Args::parse())?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_histories_are_present_and_initial_physics_matches() {
        let state = native::State::original().unwrap();
        let step = state.evaluate(1e-4).unwrap();
        let r = history::observe(&state, &step, &history::Ledger::new()).unwrap();
        let source: serde_json::Value =
            serde_json::from_str(include_str!("../goldens/miniqa/INTERF/INT_7/idel7=2.json"))
                .unwrap();
        let names = source["channels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|n| n.as_str() != "TIMESTEP" && n.as_str() != "TIME STEP")
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            r.channels
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            names
        );
        for (name, value) in &r.channels {
            let expected = source["channels"][name]["values"][0].as_f64().unwrap();
            assert!(
                (value - expected).abs() < 1e-7 * expected.abs().max(1.),
                "{name}:{value}/{expected}"
            );
        }
    }
    #[test]
    fn reporting_after_first_contact_uses_prior_kick_and_keeps_committed_state() {
        let mut s = native::State::original().unwrap();
        let mut ledger = history::Ledger::new();
        for _ in 0..15 {
            let step = s.evaluate(1e-4).unwrap();
            let old = ledger.clone();
            let r = history::observe(&s, &step, &ledger).unwrap();
            assert_eq!(ledger.cycle, old.cycle);
            assert_eq!(ledger.impulses, old.impulses);
            if s.cycle >= 8 {
                assert!(r.ledger.friction_work > 0.);
            }
            ledger = r.ledger;
            s.commit(step);
        }
    }
    #[test]
    fn independent_work_closes_before_contact_and_rejects_duplicate_epochs() {
        let mut s = native::State::original().unwrap();
        let mut w = work::Ledger::default();
        for _ in 0..8 {
            let step = s.evaluate(1e-4).unwrap();
            let r = w.observe(&s, &step, 0.).unwrap();
            assert_eq!(r.raw_total_balance, 0.);
            assert_eq!(r.nodal_balance, 0.);
            assert!(w.observe(&s, &step, 0.).is_err());
            s.commit(step);
        }
    }
    #[test]
    fn full_impact_closes_independent_components_and_preserves_raw_balance() {
        let mut state = native::State::original().unwrap();
        let mut reporting = history::Ledger::new();
        let mut accounting = work::Ledger::default();
        let mut worst = 0_f64;
        let mut raw = 0_f64;
        loop {
            let terminal = state.time >= 0.05;
            let maximum_dt = if terminal {
                1e-4
            } else {
                (0.05 - state.time).min(1e-4)
            };
            let step = state.evaluate(maximum_dt).unwrap();
            let report = history::observe(&state, &step, &reporting).unwrap();
            let sample = accounting
                .observe(&state, &step, report.ledger.friction_work)
                .unwrap();
            worst = worst.max(sample.relative_fully_accounted_total_balance);
            raw = raw.max(sample.relative_raw_total_balance);
            if terminal {
                break;
            }
            reporting = report.ledger;
            state.commit(step);
        }
        assert!(worst < 1e-6, "full-run accounted balance {worst}");
        assert!(
            raw > 0.1,
            "the physical raw imbalance must remain visible: {raw}"
        );
    }
}
