//! Runs the complete native original model without source-driven motion.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_dynamics.rs"]
mod dynamics;
use dynamics as native;
use std::io::Write;
fn record(
    state: &native::State,
    step: &native::Step,
    report: &native::history::Report,
    work: native::work::Sample,
    final_epoch: bool,
) -> serde_json::Value {
    let masters=[789,790].map(|id| {let i=state.node_ids.binary_search(&id).expect("original master present");
        serde_json::json!({"id":id,"displacement":state.displacement[i],"velocity":state.velocity[i],"force":step.force[i],
            "reaction":step.reaction[i],"mass":step.mass[i],"inertia":step.inertia[i]})});
    serde_json::json!({"time":state.time,"cycle":state.cycle,"dt":step.dt,"mass":step.mass.iter().sum::<f64>(),
        "kinetic":report.channels["KINETIC ENERGY"],"rotation":report.channels["ROTATION ENERGY"],
        "momentum":[report.channels["X-MOMENTUM"],report.channels["Y-MOMENTUM"],report.channels["Z-MOMENTUM"]],
        "shell_energy":step.shell_energy,"shell_damping":step.shell_damping,"plastic_work":step.plastic_work,
        "spring_energy":step.spring_energy,"contact_energy":step.contact_energy,"contact_dissipation":step.contact_dissipation,
        "contact_friction_work":step.contact_friction_work,"contact_pairs":step.contact_pairs,"added_inertia":step.added_inertia,
        "external":report.ledger.external_work,"masters":masters,"spring_force":step.spring_force,
        "spring_displacement":step.spring_displacement,"spring_active":step.spring_active,"channels":report.channels,
        "work":work,"final_force_epoch":final_epoch})
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let dt = args
        .first()
        .map_or(Ok(3e-7), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    let end = args
        .get(1)
        .map_or(Ok(0.015), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    let output = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("target/miniqa-auto-selection-native.jsonl");
    let target = args
        .get(3)
        .map_or(Ok(dt), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    let interval = args
        .get(4)
        .map_or(Ok(1e-4), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    if !end.is_finite() || end <= 0. || end > 0.015 || !interval.is_finite() || interval <= 0. {
        return Err("invalid diagnostic END/output interval".into());
    }
    let state = native::State::original()?;
    state.run_trajectory(|mut state| {
    let mut writer =
        std::io::BufWriter::new(std::fs::File::create(output).map_err(|e| e.to_string())?);
    let mut next = 0.;
    let mut samples = 0;
    let mut maximum_contact_pairs = 0;
    let mut maximum_displacement = 0_f64;
    let mut maximum_executed_dt = 0_f64;
    let mut minimum_unclipped_dt: Option<f64> = None;
    let mut active_cap_steps = 0;
    let mut ledger = native::history::Ledger::original(&state);
    let mut accounting = native::work::Ledger::default();
    while state.time < end {
        let step = state
            .evaluate(native::Controls {
                maximum_dt: dt.min(end - state.time),
                target,
                factor: 0.7,
            })
            .map_err(|e| format!("cycle{} time{}: {e}", state.cycle, state.time))?;
        let work = accounting.observe(&state, &step)?;
        maximum_contact_pairs = maximum_contact_pairs.max(step.contact_pairs);
        maximum_displacement = maximum_displacement.max(
            step.displacement
                .iter()
                .flatten()
                .map(|v| v.abs())
                .fold(0., f64::max),
        );
        maximum_executed_dt = maximum_executed_dt.max(step.dt);
        if state.time + step.dt < end {
            minimum_unclipped_dt = Some(minimum_unclipped_dt.map_or(step.dt, |x| x.min(step.dt)));
        }
        active_cap_steps += usize::from(step.dt == dt);
        if state.time >= next {
            let report = native::history::observe(&state, &step, &ledger)?;
            serde_json::to_writer(&mut writer, &record(&state, &step, &report, work, false))
                .map_err(|e| e.to_string())?;
            writeln!(writer).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            samples += 1;
            next += interval;
            ledger = report.ledger;
        } else {
            ledger = native::history::advance_ledger(&state, &step, &ledger)?;
        }
        state.commit(step);
    }
    // Observe the last completed drift without committing a future kick/drift.
    // This closes material histories and independent physical work at END.
    let step = state.evaluate(native::Controls {
        maximum_dt: dt,
        target,
        factor: 0.7,
    })?;
    let report = native::history::observe(&state, &step, &ledger)?;
    let work = accounting.observe(&state, &step)?;
    serde_json::to_writer(&mut writer, &record(&state, &step, &report, work, true))
        .map_err(|e| e.to_string())?;
    writeln!(writer).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    samples += 1;
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"case":"AMS/auto_element_selection","time":state.time,"steps":state.cycle,
        "force_epochs":state.cycle+1,"shells":state.model.shells.len(),"springs":state.model.springs.len(),"nodes":state.node_ids.len(),
        "physical_input_only":true,"source_response_drives_motion":false,"physical_histories":175,"maximum_dt":dt,"target":target,"factor":0.7,
        "output_interval":interval,"maximum_contact_pairs":maximum_contact_pairs,"maximum_displacement":maximum_displacement,
        "maximum_executed_dt":maximum_executed_dt,"minimum_unclipped_dt":minimum_unclipped_dt,"active_cap_steps":active_cap_steps,
        "samples":samples,"history":output,"work_audit":accounting.audit(),"full_case_qualified":false,"physical_work_certified":false})).map_err(|e|e.to_string())?);
    Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reporting_cadence_preserves_all_cumulative_physical_histories_exactly() {
        let mut state = native::State::original().unwrap();
        let mut dense = native::history::Ledger::original(&state);
        let mut sparse = dense.clone();
        for epoch in 0..40 {
            let step = state
                .evaluate(native::Controls {
                    maximum_dt: 1e-4,
                    target: 3e-7,
                    factor: 0.7,
                })
                .unwrap();
            let report = native::history::observe(&state, &step, &dense).unwrap();
            if epoch % 7 == 0 || epoch == 39 {
                let sampled = native::history::observe(&state, &step, &sparse).unwrap();
                assert_eq!(sampled.channels, report.channels);
                sparse = sampled.ledger;
            } else {
                sparse = native::history::advance_ledger(&state, &step, &sparse).unwrap();
            }
            dense = report.ledger;
            assert_eq!(sparse.external_work, dense.external_work);
            assert_eq!(sparse.cycle, dense.cycle);
            state.commit(step);
        }
    }
    #[test]
    fn first_complete_step_retains_scope_and_imposes_original_grip_motion() {
        let s = native::State::original().unwrap();
        let step = s
            .evaluate(native::Controls {
                maximum_dt: 1e-4,
                target: 3e-7,
                factor: 0.7,
            })
            .unwrap();
        assert_eq!(step.position.len(), 786);
        assert_eq!(step.spring_force.len(), 7);
        assert_eq!(s.model.shells.len(), 322);
        assert_eq!(step.contact_pairs, 0);
        for id in [789, 790] {
            let i = s.node_ids.binary_search(&id).unwrap();
            assert_eq!(step.velocity[i][0], if id == 790 { 1000. } else { 0. });
            assert!(step.velocity[i][1..].iter().all(|v| *v == 0.));
        }
    }
    #[test]
    fn physical_tie_and_rigid_mass_is_transferred_once() {
        let mut s = native::State::original().unwrap();
        let c = native::Controls {
            maximum_dt: 3e-7,
            target: 3e-7,
            factor: 0.7,
        };
        let first = s.evaluate(c).unwrap();
        let mass = first.mass.clone();
        let inertia = first.inertia.clone();
        s.commit(first);
        let second = s.evaluate(c).unwrap();
        assert_eq!(second.mass, mass);
        assert_eq!(second.inertia, inertia);
        assert!(
            (mass.iter().sum::<f64>() - s.model.nodes.values().map(|n| n.mass).sum::<f64>()).abs()
                < 1e-16
        );
    }
    #[test]
    fn rejected_ams_activation_leaves_virgin_physical_state_unchanged() {
        let s = native::State::original().unwrap();
        assert!(
            s.evaluate(native::Controls {
                maximum_dt: 1e-4,
                target: 1e-4,
                factor: 0.7
            })
            .is_err()
        );
        assert_eq!(s.time, 0.);
        assert_eq!(s.cycle, 0);
        assert!(s.velocity.iter().flatten().all(|v| *v == 0.));
    }
    #[test]
    fn all175_original_physical_histories_are_emitted_at_every_force_epoch() {
        let s = native::State::original().unwrap();
        let step = s
            .evaluate(native::Controls {
                maximum_dt: 3e-7,
                target: 3e-7,
                factor: 0.7,
            })
            .unwrap();
        let report =
            native::history::observe(&s, &step, &native::history::Ledger::original(&s)).unwrap();
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/source_v4_fine_reference.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let expected = source["channels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| k.as_str() != "TIME STEP")
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            report
                .channels
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expected
        );
        let mut wrong = report.ledger;
        wrong.cycle += 1;
        assert!(native::history::observe(&s, &step, &wrong).is_err());
    }
    #[test]
    fn first_original_force_epochs_match_source_nodal_kinematics() {
        #[derive(serde::Deserialize)]
        struct Input {
            corners: [[f64; 3]; 4],
            velocity: [f64; 24],
        }
        #[derive(serde::Deserialize)]
        struct Control {
            cycle: usize,
            element: i64,
            increment: Input,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            controls: Vec<Control>,
        }
        let fixture: Fixture = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/shell_runtime_source.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let mut state = native::State::original().unwrap();
        let mut errors = [0_f64; 2];
        let mut worst = String::new();
        for cycle in 0..=2 {
            for c in fixture.controls.iter().filter(|c| c.cycle == cycle) {
                let q = state
                    .model
                    .shells
                    .iter()
                    .find(|q| q.id == c.element)
                    .unwrap();
                for (corner, id) in q.nodes.into_iter().enumerate() {
                    let i = state.node_ids.binary_search(&id).unwrap();
                    for d in 0..3 {
                        let a = state.position[i][d];
                        let b = c.increment.corners[corner][d];
                        errors[0] = errors[0].max((a - b).abs() / (1. + a.abs().max(b.abs())));
                    }
                    for d in 0..6 {
                        let a = state.velocity[i][d];
                        let b = c.increment.velocity[6 * corner + d];
                        let e = (a - b).abs() / (1. + a.abs().max(b.abs()));
                        if e > errors[1] {
                            errors[1] = e;
                            worst = format!("cycle{cycle} node{id} axis{d} native{a} source{b}");
                        }
                    }
                }
            }
            let step = state
                .evaluate(native::Controls {
                    maximum_dt: 1e-4,
                    target: 3e-7,
                    factor: 0.7,
                })
                .unwrap();
            state.commit(step);
        }
        assert!(
            errors.iter().all(|e| *e < 2e-10),
            "native/source first three epochs {errors:?}, {worst}"
        );
    }
    #[test]
    fn independent_work_detects_a_corrupted_physical_velocity_kick() {
        let state = native::State::original().unwrap();
        let mut step = state
            .evaluate(native::Controls {
                maximum_dt: 1e-4,
                target: 3e-7,
                factor: 0.7,
            })
            .unwrap();
        let mut good = native::work::Ledger::default();
        good.observe(&state, &step).unwrap();
        assert!(good.audit().local_kinetic < 1e-12);
        let node = state.node_ids.binary_search(&790).unwrap();
        step.velocity[node][0] += 1.;
        let mut bad = native::work::Ledger::default();
        bad.observe(&state, &step).unwrap();
        assert!(bad.audit().local_kinetic > 1e-8);
    }
}
