//! Audits independent material/frame and hourglass work over native BOXBEAM drifts.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Other examples consume the remaining native model diagnostics."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
#[path = "../bin/support/boxbeam_shell_work.rs"]
mod work;
use std::collections::BTreeMap;

type Positions = BTreeMap<i64, [f64; 3]>;
type Fields = BTreeMap<i64, [f64; 6]>;

fn validate(steps: usize) -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut previous: Option<(Positions, Fields, Fields)> = None;
    let mut worst = [0_f64; 4];
    let mut count = 0;
    let mut defects = [0_f64; 6];
    for cycle in 0..=steps {
        let step = state.evaluate(native::Controls {
            maximum_dt: if cycle % 2 == 0 { 0.0015 } else { 0.00075 },
            target: 0.0015,
            factor: 0.67,
            tolerance: 1e-11,
        })?;
        if let Some((old_positions, old_velocity, old_displacement)) = &previous {
            let mut forces: Fields = state
                .shells
                .model
                .nodes
                .keys()
                .map(|&n| (n, [0.; 6]))
                .collect();
            for (&id, q) in &state.shells.model.quads {
                let r = work::evaluate(work::Input {
                    old_corners: q.nodes.map(|n| old_positions[&n]),
                    corners: q.nodes.map(|n| state.position[&n]),
                    old_velocity: q.nodes.map(|n| old_velocity[&n]),
                    velocity: q.nodes.map(|n| state.velocity[&n]),
                    drift: q.nodes.map(|n| {
                        std::array::from_fn(|d| {
                            if d < 3 {
                                state.position[&n][d] - old_positions[&n][d]
                            } else {
                                state.displacement[&n][d] - old_displacement[&n][d]
                            }
                        })
                    }),
                    old: &state.shells.elements[&id],
                    new: &step.shells.elements[&id],
                    quad: q,
                    material: &state.shells.model.material,
                    dt: state.previous_dt,
                })?;
                let mat_scale = r.internal_increment.abs()
                    + r.material_restoring_work.abs()
                    + r.material_frame.abs()
                    + r.material_finite.abs()
                    + r.material_drift.abs();
                let hg_scale = r.hourglass_physical_work.abs()
                    + r.hourglass_restoring_work.abs()
                    + r.hourglass_frame.abs()
                    + r.hourglass_time.abs()
                    + r.hourglass_drift.abs();
                worst[0] = worst[0].max(r.material_balance.abs() / mat_scale.max(1.));
                worst[1] = worst[1].max(r.hourglass_balance.abs() / hg_scale.max(1.));
                worst[2] = worst[2].max(
                    r.reported_hourglass_balance.abs()
                        / (r.hourglass_physical_work.abs() + r.hourglass_endpoint.abs()).max(1.),
                );
                for (sum, value) in defects.iter_mut().zip([
                    r.material_frame,
                    r.material_finite,
                    r.material_drift,
                    r.hourglass_frame,
                    r.hourglass_time,
                    r.hourglass_drift,
                ]) {
                    *sum += value;
                }
                for (n, f) in q.nodes.iter().zip(r.new_force) {
                    for (sum, v) in forces
                        .get_mut(n)
                        .ok_or("missing shell-work node")?
                        .iter_mut()
                        .zip(f)
                    {
                        *sum -= v;
                    }
                }
                count += 1;
            }
            let mut error = 0_f64;
            let mut scale = 0_f64;
            for (&id, f) in &forces {
                for (a, b) in f.iter().zip(step.shells.force[&id]) {
                    error = error.hypot(a - b);
                    scale = scale.hypot(b);
                }
            }
            worst[3] = worst[3].max(error / scale.max(1.));
        }
        previous = Some((
            state.position.clone(),
            state.velocity.clone(),
            state.displacement.clone(),
        ));
        if cycle == steps {
            break;
        }
        state.commit(step);
    }
    Ok(
        serde_json::json!({"completed_drifts":steps,"shell_updates":count,"worst_scaled_errors":worst,
        "error_fields":["material_work","physical_hourglass_work","reported_hourglass_work","assembled_shell_forces"],
        "signed_defects":defects,"defect_fields":["material_frame","material_finite","material_drift","hourglass_frame","hourglass_viscous_time","hourglass_drift"],
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Independent shell material/frame/finite-increment and hourglass work over native physical evolution. Actual completed drifts,mean elastic hourglass force,current viscosity and source endpoint correction retained separately. Full original-duration/global work and strict history/convergence/cross qualification remain required."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate(100)?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: independent BOXBEAM shell-work diagnostic;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const CORNERS: [[f64; 3]; 4] = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];

    #[test]
    fn all_native_shell_work_and_force_identities_close() {
        let report = validate(8).unwrap();
        assert_eq!(report["shell_updates"], 8 * 897);
        for error in report["worst_scaled_errors"].as_array().unwrap() {
            assert!(error.as_f64().unwrap() < 1e-10, "{report}");
        }
        assert!(report["signed_defects"][1].as_f64().unwrap().abs() > 0.);
    }
    #[test]
    fn uniform_membrane_work_matches_analytic_elastic_energy() {
        let state = native::State::original().unwrap();
        let (&id, q) = state.shells.model.quads.first_key_value().unwrap();
        let old = &state.shells.elements[&id];
        let m = &state.shells.model.material;
        let velocity = CORNERS.map(|p| [0.1 * p[0], 0., 0., 0., 0., 0.]);
        let dt = 1e-5;
        let new = native::shells::element(
            CORNERS,
            velocity,
            q,
            m,
            old,
            native::shells::Controls {
                dt,
                target: 0.0015,
                factor: 0.67,
            },
        )
        .unwrap();
        let r = work::evaluate(work::Input {
            old_corners: CORNERS,
            corners: CORNERS,
            old_velocity: [[0.; 6]; 4],
            velocity,
            drift: velocity.map(|v| v.map(|v| dt * v)),
            old,
            new: &new.element,
            quad: q,
            material: m,
            dt,
        })
        .unwrap();
        let expected =
            0.5 * 4. * q.geometry.thickness * m.young / (1. - m.poisson * m.poisson) * 1e-12;
        assert!((r.internal_increment - expected).abs() < 1e-15, "{r:?}");
        assert!(r.material_balance.abs() < 1e-15, "{r:?}");
        assert_eq!(r.material_finite, 0.);
    }
    #[test]
    fn pure_hourglass_work_uses_mean_elastic_force_and_current_viscosity() {
        let state = native::State::original().unwrap();
        let (&id, q) = state.shells.model.quads.first_key_value().unwrap();
        let old = &state.shells.elements[&id];
        let m = &state.shells.model.material;
        let dt = 1e-4;
        let velocity =
            std::array::from_fn(|n| [if n % 2 == 0 { 0.01 } else { -0.01 }, 0., 0., 0., 0., 0.]);
        let new = native::shells::element(
            CORNERS,
            velocity,
            q,
            m,
            old,
            native::shells::Controls {
                dt,
                target: 0.0015,
                factor: 0.67,
            },
        )
        .unwrap();
        let r = work::evaluate(work::Input {
            old_corners: CORNERS,
            corners: CORNERS,
            old_velocity: [[0.; 6]; 4],
            velocity,
            drift: velocity.map(|v| v.map(|v| dt * v)),
            old,
            new: &new.element,
            quad: q,
            material: m,
            dt,
        })
        .unwrap();
        let t = q.geometry.thickness;
        let speed = 0.04;
        let h = m.young * 0.5 * 0.25 * 0.01 * t * dt * speed;
        let damping = 0.25 * m.density * 100. * 0.5 * 0.01 * t * 2. * speed * speed;
        let expected = (0.5 * h + damping) * speed * dt;
        assert!(
            (r.hourglass_physical_work - expected).abs() < 1e-15,
            "{r:?}"
        );
        assert!(
            (r.hourglass_endpoint - 0.5 * h * speed * dt).abs() < 1e-15,
            "{r:?}"
        );
        assert!(r.hourglass_viscous_work > 0.);
        assert!(r.hourglass_balance.abs() < 1e-15);
    }
    #[test]
    fn corrupted_internal_energy_is_not_absorbed_into_a_defect() {
        let state = native::State::original().unwrap();
        let (&id, q) = state.shells.model.quads.first_key_value().unwrap();
        let old = &state.shells.elements[&id];
        let mut new = old.clone();
        new.material.energy[0] = 1.;
        let r = work::evaluate(work::Input {
            old_corners: CORNERS,
            corners: CORNERS,
            old_velocity: [[0.; 6]; 4],
            velocity: [[0.; 6]; 4],
            drift: [[0.; 6]; 4],
            old,
            new: &new,
            quad: q,
            material: &state.shells.model.material,
            dt: 1e-4,
        })
        .unwrap();
        assert_eq!(r.material_balance, 1.);
        assert_eq!(r.material_frame, 0.);
        assert_eq!(r.material_finite, 0.);
    }
}
