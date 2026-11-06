//! Measures original IDEL timestep-control activation without changing dynamics.
//!
//! Every native epoch admits the original branch without floor activation.
//! Refinement caps are kept separate from the physical controller bounds.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;

fn audit(maximum_dt: f64) -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut shell_dt = f64::INFINITY;
    let mut contact_dt = f64::INFINITY;
    let mut nodal_dt = f64::INFINITY;
    let initial_inactive = state.contact.inactive.len();
    loop {
        let terminal = state.time >= 0.05;
        let step = state.evaluate(if terminal {
            maximum_dt
        } else {
            maximum_dt.min(0.05 - state.time)
        })?;
        shell_dt = shell_dt.min(step.controller.shell_dt);
        contact_dt = contact_dt.min(step.controller.contact_kinematic_dt);
        nodal_dt = nodal_dt.min(step.controller.nodal_dt);
        if terminal {
            return Ok(serde_json::json!({
                "case":"INTERF/INT_7/idel7=2", "end":state.time,
                "steps":state.cycle, "maximum_dt":maximum_dt,
                "minimum_shell_stability_dt":shell_dt,
                "minimum_unscaled_contact_kinematic_dt":contact_dt,
                "minimum_assembled_nodal_dt":nodal_dt,
                "shell_cst_floor":1e-6, "interface_cst_floor":1e-6,
                "interface_del_floor":1e-10,
                "shell_floor_crossed":shell_dt<=1e-6,
                "nodal_floor_crossed":nodal_dt<1e-6,
                "contact_del_floor_crossed":contact_dt<=1e-10,
                "initial_inactive_nodes":initial_inactive,
                "final_inactive_nodes":step.contact.inactive.len(),
                "full_case_qualified":false, "controller_admitted":true,
                "controller_scope":"Original physical trajectory without floor activation; active floor branches reject before commit"
            }));
        }
        state.commit(step);
    }
}

fn main() -> Result<(), String> {
    let maximum_dt = std::env::args()
        .nth(1)
        .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(1e-4);
    println!(
        "{}",
        serde_json::to_string_pretty(&audit(maximum_dt)?).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_trajectory_is_admitted_at_every_epoch() {
        let result = audit(1e-4).unwrap();
        assert_eq!(result["end"], 0.05);
        assert_eq!(result["controller_admitted"], true);
        assert_eq!(result["final_inactive_nodes"], 0);
    }
    #[test]
    fn shell_freezing_and_contact_removal_boundaries_are_rejected() {
        let c = native::controls::Controls::original().unwrap();
        assert!(c.admit(c.shell_floor, 1., 1.).is_err());
        assert!(c.admit(1., 1., c.contact_del_floor).is_err());
        assert!(c.admit(1., c.nodal_floor, 1.).is_ok());
        assert!(c.admit(1., c.nodal_floor * (1. - 1e-6), 1.).is_err());
    }
    #[test]
    fn invalid_physical_bounds_are_rejected() {
        let c = native::controls::Controls::original().unwrap();
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(c.admit(bad, 1., 1.).is_err());
            assert!(c.admit(1., bad, 1.).is_err());
            assert!(c.admit(1., 1., bad).is_err());
        }
    }
    #[test]
    fn original_cst_activation_is_not_hidden_by_refinement() {
        let original = native::controls::Controls::original().unwrap();
        let refined = native::controls::Controls::refined().unwrap();
        let observed_nodal_bound = 9.99995835455e-7;
        assert!(
            original
                .admit(
                    3.9386821639711745e-5,
                    observed_nodal_bound,
                    8.148722759056886e-4
                )
                .is_err()
        );
        assert!(
            refined
                .admit(
                    3.9386821639711745e-5,
                    observed_nodal_bound,
                    8.148722759056886e-4
                )
                .is_ok()
        );
        assert_eq!(refined.factor, original.factor);
        assert_eq!(refined.contact_del_floor, original.contact_del_floor);
        assert_eq!(refined.nodal_floor, 1e-12);
    }
}
