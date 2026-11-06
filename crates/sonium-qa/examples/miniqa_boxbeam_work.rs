//! Audits independent BOXBEAM nodal work with physical and added inertia separated.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/boxbeam_contact_work.rs"]
mod contact_work;
#[expect(
    dead_code,
    reason = "Other examples consume remaining force and source diagnostics."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
#[path = "../bin/support/boxbeam_shell_work.rs"]
mod shell_work;
#[path = "../bin/support/boxbeam_work.rs"]
mod work;

fn run(steps: usize, end: Option<f64>) -> Result<serde_json::Value, String> {
    if end.is_some_and(|t| !t.is_finite() || t <= 0. || t > 8.01) {
        return Err("nodal-work end must be positive and no later than original8.01".into());
    }
    let mut state = native::State::original()?;
    let mut ledger = work::Ledger::default();
    let mut last = None;
    let mut worst = 0_f64;
    let mut staggering = 0_f64;
    let mut contact_error = 0_f64;
    let mut contact_force = 0_f64;
    let mut total_error = 0_f64;
    let mut hourglass_error = 0_f64;
    for cycle in 0..=steps {
        let endpoint = end.is_some_and(|t| state.time >= t - 1e-12 * t);
        let maximum_dt: f64 = if cycle % 2 == 0 { 0.0015 } else { 0.00075 };
        let maximum_dt = if endpoint {
            maximum_dt
        } else {
            end.map_or(maximum_dt, |t| maximum_dt.min(t - state.time))
        };
        let step = state.evaluate(native::Controls {
            maximum_dt,
            target: 0.0015,
            factor: 0.67,
            tolerance: 1e-11,
        })?;
        let (next, sample) = ledger.observe(&state, &step)?;
        let scale = sample.cross_kinetic.abs()
            + sample.work.shell.abs()
            + sample.work.contact.abs()
            + sample.work.constraint.abs()
            + sample.work.added_inertia.abs()
            + sample.work.timestep.abs();
        worst = worst.max(sample.accounted_kinetic_balance.abs() / scale.max(1e-30));
        staggering = staggering
            .max(sample.staggering_identity_error.abs() / sample.centered_kinetic.abs().max(1e-30));
        let contact_scale = sample.contact_potential.abs()
            + sample.work.contact.abs()
            + sample.contact_work.damping.abs()
            + sample.contact_work.geometric.abs()
            + sample.contact_work.interpolation.abs()
            + sample.contact_work.potential_quadrature.abs()
            + sample.contact_work.force_time.abs()
            + sample.contact_work.arithmetic.abs();
        contact_error =
            contact_error.max(sample.accounted_contact_balance.abs() / contact_scale.max(1.));
        contact_force = contact_force.max(sample.contact_force_error);
        let total_scale = sample.internal_energy.abs()
            + sample.shell_work.physical_hourglass.abs()
            + sample.contact_potential.abs()
            + sample.contact_work.damping.abs()
            + sample.cross_kinetic.abs()
            + sample.work.constraint.abs()
            + sample.work.added_inertia.abs()
            + sample.work.timestep.abs();
        total_error = total_error.max(sample.accounted_total_balance.abs() / total_scale.max(1.));
        hourglass_error = hourglass_error.max(
            sample.reported_hourglass_identity_error.abs()
                / (sample.reported_hourglass.abs()
                    + sample.shell_work.physical_hourglass.abs()
                    + sample.shell_work.hourglass_endpoint.abs())
                .max(1.),
        );
        ledger = next;
        last = Some(sample);
        if endpoint || cycle == steps {
            break;
        }
        state.commit(step);
    }
    Ok(
        serde_json::json!({"completed_drifts":last.as_ref().map(|s|s.cycle),"end":end,"last":last,"worst_relative_nodal_balance":worst,
        "worst_relative_staggering_error":staggering,"full_case_qualified":false,"physical_work_certified":false,
        "worst_relative_contact_balance":contact_error,"worst_scaled_contact_force_error":contact_force,
        "worst_relative_accounted_total_balance":total_error,"worst_relative_reported_hourglass_identity":hourglass_error,
        "scope":"Independent full-model work over actual completed drifts. Raw cross/centered balances,physical material/hourglass/contact/kinetic terms,constraint/AMS-inertia work,and all signed material/frame/finite-increment/hourglass/contact/time/arithmetic defects remain separate. Accounted closure is not physical conservation. Full original-duration and strict history/convergence/cross/work qualification remain required."}),
    )
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [] => run(100, None)?,
        [flag, value] if flag == "--end" => run(
            usize::MAX,
            Some(value.parse().map_err(|_| "invalid nodal-work end")?),
        )?,
        _ => return Err("usage:miniqa_boxbeam_work [--end END]".into()),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: independent BOXBEAM nodal-work diagnostic;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_force_has_analytic_physical_work_and_initial_halfkick() {
        let mut state = native::State::original().unwrap();
        state.shells.model.fixed.clear();
        state.shells.model.driven.clear();
        let mut step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let masses = state
            .shells
            .model
            .nodes
            .iter()
            .map(|(&n, v)| (n, v.mass))
            .collect();
        let selected = state
            .shells
            .model
            .nodes
            .keys()
            .map(|&n| (n, true))
            .collect();
        step.mass = native::mass::Mass::from_quads(&masses, &selected, &[]).unwrap();
        step.inertia = state
            .shells
            .model
            .nodes
            .iter()
            .map(|(&n, v)| (n, v.inertia))
            .collect();
        step.dt = 0.125;
        step.force.values_mut().for_each(|v| *v = [0.; 6]);
        step.shells.force.values_mut().for_each(|v| *v = [0.; 6]);
        step.acceleration.values_mut().for_each(|v| *v = [0.; 6]);
        step.velocity.values_mut().for_each(|v| *v = [0.; 6]);
        step.contact.pairs.clear();
        let id = *state.velocity.keys().next().unwrap();
        let mass = state.shells.model.nodes[&id].mass;
        step.acceleration.get_mut(&id).unwrap()[0] = 3.;
        step.force.get_mut(&id).unwrap()[0] = 3. * mass;
        step.shells.force.get_mut(&id).unwrap()[0] = 3. * mass;
        step.velocity.get_mut(&id).unwrap()[0] = 0.1875;
        let (ledger, _) = work::Ledger::default().observe(&state, &step).unwrap();
        state.velocity = step.velocity.clone();
        state.position.get_mut(&id).unwrap()[0] += 0.0234375;
        state.time = 0.125;
        state.previous_dt = 0.125;
        state.cycle = 1;
        step.velocity.get_mut(&id).unwrap()[0] = 0.5625;
        let (_, sample) = ledger.observe(&state, &step).unwrap();
        assert!((sample.work.shell / mass - 0.0703125).abs() < 1e-12);
        assert!((sample.work.timestep / mass + 0.017578125).abs() < 1e-12);
        assert!((sample.cross_kinetic / mass - 0.052734375).abs() < 1e-13);
        assert_eq!(sample.work.added_inertia, 0.);
        assert_eq!(sample.work.constraint, 0.);
        assert_eq!(sample.work.free_residual, 0.);
        assert!(sample.accounted_kinetic_balance.abs() < 1e-12);
    }

    #[test]
    fn variable_steps_close_with_physical_and_added_inertia_separated() {
        let result = run(8, None).unwrap();
        assert!(
            result["worst_relative_nodal_balance"].as_f64().unwrap() < 1e-11,
            "{result}"
        );
        assert!(
            result["worst_relative_staggering_error"].as_f64().unwrap() < 1e-13,
            "{result}"
        );
        assert!(
            result["last"]["work"]["added_inertia"]
                .as_f64()
                .unwrap()
                .abs()
                > 1e-8
        );
        assert!(result["last"]["work"]["timestep"].as_f64().unwrap().abs() > 1e-8);
        assert!(
            result["worst_relative_contact_balance"].as_f64().unwrap() < 1e-12,
            "{result}"
        );
        assert!(result["last"]["contact_work"]["damping"].as_f64().unwrap() > 0.);
        assert!(
            result["worst_relative_accounted_total_balance"]
                .as_f64()
                .unwrap()
                < 1e-11,
            "{result}"
        );
        assert!(
            result["worst_relative_reported_hourglass_identity"]
                .as_f64()
                .unwrap()
                < 1e-11,
            "{result}"
        );
    }

    #[test]
    fn skipped_repeated_and_nonfinite_epochs_leave_ledger_reusable() {
        let mut state = native::State::original().unwrap();
        let step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let (ledger, _) = work::Ledger::default().observe(&state, &step).unwrap();
        assert!(ledger.observe(&state, &step).is_err());
        state.commit(step);
        let mut step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let id = *state.velocity.keys().next().unwrap();
        let original = step.velocity[&id];
        step.velocity.get_mut(&id).unwrap()[0] = f64::NAN;
        assert!(ledger.observe(&state, &step).is_err());
        step.velocity.insert(id, original);
        state.cycle += 1;
        assert!(ledger.observe(&state, &step).is_err());
        state.cycle -= 1;
        assert!(ledger.observe(&state, &step).is_ok());
    }

    #[test]
    fn corrupted_velocity_is_detected_by_independent_kinetic_balance() {
        let mut state = native::State::original().unwrap();
        let controls = native::Controls {
            maximum_dt: 0.0015,
            target: 0.0015,
            factor: 0.67,
            tolerance: 1e-11,
        };
        let step = state.evaluate(controls).unwrap();
        let (ledger, _) = work::Ledger::default().observe(&state, &step).unwrap();
        state.commit(step);
        let mut step = state.evaluate(controls).unwrap();
        let (&id, _) = state
            .velocity
            .iter()
            .max_by(|a, b| a.1[2].abs().total_cmp(&b.1[2].abs()))
            .unwrap();
        step.velocity.get_mut(&id).unwrap()[2] += 1.;
        let (_, sample) = ledger.observe(&state, &step).unwrap();
        assert!(sample.accounted_kinetic_balance.abs() > 1e-3, "{sample:?}");
    }

    #[test]
    fn material_energy_corruption_survives_full_work_accounting() {
        let mut state = native::State::original().unwrap();
        let controls = native::Controls {
            maximum_dt: 0.0015,
            target: 0.0015,
            factor: 0.67,
            tolerance: 1e-11,
        };
        let step = state.evaluate(controls).unwrap();
        let (ledger, _) = work::Ledger::default().observe(&state, &step).unwrap();
        state.commit(step);
        let mut step = state.evaluate(controls).unwrap();
        let (_, before) = ledger.observe(&state, &step).unwrap();
        step.shells
            .elements
            .first_entry()
            .unwrap()
            .get_mut()
            .material
            .energy[0] += 1.;
        let (_, after) = ledger.observe(&state, &step).unwrap();
        assert!(
            (after.accounted_total_balance - before.accounted_total_balance - 1.).abs() < 1e-10,
            "{after:?}"
        );
        assert_eq!(
            before.shell_work.material_frame,
            after.shell_work.material_frame
        );
        assert_eq!(
            before.shell_work.material_finite,
            after.shell_work.material_finite
        );
        assert_eq!(
            before.shell_work.material_drift,
            after.shell_work.material_drift
        );
    }
}
