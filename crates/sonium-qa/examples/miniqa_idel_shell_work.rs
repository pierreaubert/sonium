//! Check independent section/frame/hourglass work over the full original IDEL impact.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
#[path = "../bin/support/idel_shell_work.rs"]
mod work;

fn validate(maximum_dt: f64) -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut previous = state.position.clone();
    let mut old_force = std::collections::BTreeMap::<usize, [f64; 6]>::new();
    let mut total = work::Report::default();
    let mut global_work = 0.;
    let mut worst_local = 0_f64;
    let mut worst_force = 0_f64;
    let mut epochs = 0;
    loop {
        let terminal = state.time >= 0.05;
        let step = state.evaluate(if terminal {
            maximum_dt
        } else {
            maximum_dt.min(0.05 - state.time)
        })?;
        if state.cycle > 0 {
            let report = work::at_epoch(&state, &step, &previous)
                .map_err(|e| format!("cycle{}:{e}", state.cycle))?;
            let mut global = 0.;
            for (&id, f) in &step.shells.force {
                for i in 0..6 {
                    global += 0.5
                        * (f[i] + old_force[&id][i])
                        * state.previous_dt
                        * state.velocity[&id][i];
                }
            }
            worst_force = worst_force
                .max((global - report.material_restoring - report.hourglass_restoring).abs());
            worst_local = worst_local
                .max(report.material_identity.abs())
                .max(report.hourglass_identity.abs());
            global_work += global;
            total.add(report);
            epochs += 1;
        }
        if terminal {
            let reported = step.shells.internal_energy + step.shells.hourglass_energy;
            let accounted = reported
                - global_work
                - total.material_frame
                - total.material_finite
                - total.hourglass_kinematic
                - total.hourglass_time;
            if worst_local > 1e-10 || worst_force > 1e-10 || accounted.abs() > 1e-9 {
                return Err(format!(
                    "IDEL shell work mismatch:local{worst_local},force{worst_force},accounted{accounted};{}",
                    serde_json::to_string(&total).map_err(|e| e.to_string())?
                ));
            }
            return Ok(
                serde_json::json!({"end":state.time,"steps":epochs,"maximum_dt":maximum_dt,"total":total,
                "global_restoring_work":global_work,"reported_internal_and_hourglass":reported,
                "maximum_local_identity_error":worst_local,"maximum_global_force_work_error":worst_force,
                "accounted_shell_work_residual":accounted,"full_case_qualified":false,"physical_work_certified":false,
                "scope":"All358 original shells and every completed drift. Material/frame/nonlinear kinematic and hourglass modal/time defects independently evaluated; raw source energy defect retained. No physical-conservation or full-case qualification claim."}),
            );
        }
        previous = state.position.clone();
        old_force = step.shells.force.clone();
        state.commit(step);
    }
}
fn main() -> Result<(), String> {
    let maximum_dt = std::env::args()
        .nth(1)
        .map(|x| x.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(1e-4);
    println!(
        "{}",
        serde_json::to_string_pretty(&validate(maximum_dt)?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_original_shell_work_closes_with_all_signed_defects_retained() {
        validate(1e-4).unwrap();
    }
    #[test]
    fn incomplete_previous_geometry_is_rejected() {
        let mut state = native::State::original().unwrap();
        let first = state.evaluate(1e-4).unwrap();
        state.commit(first);
        let step = state.evaluate(1e-4).unwrap();
        assert!(work::at_epoch(&state, &step, &std::collections::BTreeMap::new()).is_err());
    }
    #[test]
    fn changed_reported_energy_cannot_be_absorbed_into_independent_defects() {
        let mut state = native::State::original().unwrap();
        let previous = state.position.clone();
        let first = state.evaluate(1e-4).unwrap();
        state.commit(first);
        let mut step = state.evaluate(1e-4).unwrap();
        let before = work::at_epoch(&state, &step, &previous).unwrap();
        step.shells.elements.get_mut(&25).unwrap().material.energy[0] += 1e-3;
        let after = work::at_epoch(&state, &step, &previous).unwrap();
        assert!((after.material_identity - before.material_identity - 1e-3).abs() < 1e-14);
        assert_eq!(after.material_frame, before.material_frame);
        assert_eq!(after.material_finite, before.material_finite);
        assert_eq!(after.hourglass_kinematic, before.hourglass_kinematic);
        assert_eq!(after.hourglass_time, before.hourglass_time);
    }
}
