//! Check kinetic, rotating-inertia and rigid-projection work for original IDEL.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
#[path = "../bin/support/idel_kinetic_work.rs"]
mod work;

fn validate(maximum_dt: f64) -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut ledger = work::Ledger::default();
    let mut worst = 0_f64;
    let mut worst_total = 0_f64;
    loop {
        let terminal = state.time >= 0.05;
        let step = state.evaluate(if terminal {
            maximum_dt
        } else {
            maximum_dt.min(0.05 - state.time)
        })?;
        let (next, sample) = ledger.observe(&state, &step)?;
        worst = worst.max(sample.local.identity.abs());
        worst_total = worst_total.max(sample.total.identity.abs());
        if worst > 1e-10 || worst_total > 1e-9 {
            return Err(format!(
                "independent IDEL kinetic identity:{worst}/{worst_total};{}",
                serde_json::to_string(&sample).map_err(|e| e.to_string())?
            ));
        }
        if terminal {
            return Ok(
                serde_json::json!({"steps":state.cycle,"end":state.time,"maximum_dt":maximum_dt,
            "worst_local_identity_error":worst,"worst_cumulative_identity_error":worst_total,"last":sample,
            "full_case_qualified":false,"physical_work_certified":false,
            "scope":"Every physical nodal translation/rotation and the aggregated rigid plate. Centered/staggered time,rotating inertia,rigid projection and arithmetic contractions evaluated independently. No global-residual correction or physical-conservation claim."}),
            );
        }
        ledger = next;
        state.commit(step);
    }
}
fn main() -> Result<(), String> {
    let maximum_dt = std::env::args()
        .nth(1)
        .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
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
    fn every_original_adaptive_drift_matches_independent_kinetic_work() {
        validate(1e-4).unwrap();
    }
    fn after_initial_epoch() -> (native::State, work::Ledger) {
        let mut state = native::State::original().unwrap();
        let step = state.evaluate(1e-4).unwrap();
        let (ledger, _) = work::Ledger::default().observe(&state, &step).unwrap();
        state.commit(step);
        (state, ledger)
    }
    #[test]
    fn changed_applied_force_is_rejected() {
        let (state, ledger) = after_initial_epoch();
        let mut step = state.evaluate(1e-4).unwrap();
        step.contact.force.get_mut(&93).unwrap()[0] += 1e-3;
        assert!(ledger.observe(&state, &step).is_err());
    }
    #[test]
    fn changed_condensed_torque_is_rejected() {
        let (state, ledger) = after_initial_epoch();
        let mut step = state.evaluate(1e-4).unwrap();
        step.plate.force[3] += 1e-3;
        assert!(ledger.observe(&state, &step).is_err());
    }
    #[test]
    fn nonfinite_initial_condensed_torque_is_rejected() {
        let state = native::State::original().unwrap();
        let mut step = state.evaluate(1e-4).unwrap();
        step.plate.force[3] = f64::NAN;
        assert!(work::Ledger::default().observe(&state, &step).is_err());
    }
    #[test]
    fn changed_rigid_member_force_is_rejected() {
        let (state, ledger) = after_initial_epoch();
        let mut step = state.evaluate(1e-4).unwrap();
        let id = state.plate.members.first().unwrap();
        step.contact.force.get_mut(id).unwrap()[0] += 1e-3;
        assert!(ledger.observe(&state, &step).is_err());
    }
    #[test]
    fn changed_reported_kinetic_energy_is_not_absorbed() {
        let (state, ledger) = after_initial_epoch();
        let mut step = state.evaluate(1e-4).unwrap();
        let (_, before) = ledger.observe(&state, &step).unwrap();
        step.kinetic_energy += 1e-3;
        let (_, after) = ledger.observe(&state, &step).unwrap();
        assert!((after.local.identity - before.local.identity - 1e-3).abs() < 1e-12);
        assert_eq!(after.local.defects(), before.local.defects());
    }
}
