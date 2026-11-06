//! Check independent IDEL frictional contact power against pinned original controls.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
#[path = "../bin/support/idel_contact_work.rs"]
mod work;
use native::contact::pair;
use serde::Deserialize;

#[derive(Deserialize)]
struct Expected {
    secondary_force: [f64; 3],
    master_forces: [[f64; 3]; 4],
}
#[derive(Deserialize)]
struct Control {
    #[serde(flatten)]
    input: pair::Input,
    response: Option<Expected>,
    friction: f64,
    viscosity: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    controls: Vec<Control>,
    full_case_qualified: bool,
    starter_sha256: String,
}
fn validate() -> Result<serde_json::Value, String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/friction_source.json.gz");
    let f: Fixture = serde_json::from_reader(flate2::read::GzDecoder::new(
        std::fs::File::open(path).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.controls.len() != 15048
        || f.starter_sha256 != "09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48"
    {
        return Err("original IDEL contact-work controls changed".into());
    }
    let mut active = 0;
    let mut triangles = 0;
    let mut worst = 0_f64;
    let mut worst_force = 0_f64;
    for (index, c) in f.controls.into_iter().enumerate() {
        let got = pair::evaluate_friction_terms(c.input, c.friction, c.viscosity)?;
        if got.is_some() != c.response.is_some() {
            return Err("original contact activation changed".into());
        }
        if let (Some((r, _, _)), Some(expected)) = (got, c.response) {
            for (a, b) in r
                .secondary_force
                .iter()
                .chain(r.master_forces.iter().flatten())
                .zip(
                    expected
                        .secondary_force
                        .iter()
                        .chain(expected.master_forces.iter().flatten()),
                )
            {
                if (a - b).abs() > 2e-12 * b.abs().max(1.) {
                    return Err("native contact force differs from source".into());
                }
            }
            let w = work::evaluate(c.input, &r, c.friction, c.viscosity)
                .map_err(|e| format!("control{index},triangle{}:{e}", c.input.triangle))?;
            active += 1;
            triangles += usize::from(c.input.triangle);
            let scale =
                (w.potential_rate.abs() + w.nodal_power.abs() + w.normal_damping + w.friction)
                    .max(1.);
            worst = worst.max(w.power_identity_error.abs() / scale);
            worst_force = worst_force.max(w.force_roundoff_ratio);
            if w.normal_damping < 0.
                || w.friction < 0.
                || w.power_identity_error.abs() > 1e-11 * scale
            {
                return Err("independent contact power identity failed".into());
            }
        }
    }
    if active == 0 || triangles == 0 {
        return Err("missing active triangle/quad work controls".into());
    }
    Ok(
        serde_json::json!({"source_controls":15048,"active_controls":active,"active_triangle_controls":triangles,
        "worst_scaled_power_identity_error":worst,"worst_force_roundoff_ratio":worst_force,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Independent nearest-triangle and library quad-fan potential derivatives,normal damping,unfiltered Coulomb friction and signed spatial power defects. Source pair forces checked; full transient physical work remains separate."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"operators":validate()?,"adaptive_run":runtime()?})
        )
        .map_err(|e| e.to_string())?
    );
    Ok(())
}
fn runtime() -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut epochs = 0;
    let mut pairs = 0;
    let mut worst = 0_f64;
    let mut force_ratio = 0_f64;
    loop {
        let terminal = state.time >= 0.05;
        let step = state.evaluate(if terminal {
            1e-4
        } else {
            (0.05 - state.time).min(1e-4)
        })?;
        let r = work::at_epoch(&state, &step.contact)
            .map_err(|e| format!("cycle{}:{e}", state.cycle))?;
        let scale =
            (r.potential_rate.abs() + r.nodal_power.abs() + r.normal_damping + r.friction).max(1.);
        worst = worst.max(r.power_identity_error.abs() / scale);
        force_ratio = force_ratio.max(r.force_roundoff_ratio);
        if (r.normal_damping - step.contact.normal_dissipation).abs()
            > 1e-10 * r.normal_damping.max(1.)
            || (r.friction * state.previous_dt - step.contact.friction_work).abs()
                > 1e-10 * step.contact.friction_work.max(1.)
            || worst > 1e-11
        {
            return Err(format!(
                "independent full IDEL dissipation or power mismatch at cycle{}",
                state.cycle
            ));
        }
        pairs += step.contact.pairs.len();
        epochs += 1;
        if terminal {
            break;
        }
        state.commit(step);
    }
    Ok(
        serde_json::json!({"epochs":epochs,"pair_evaluations":pairs,"end":state.time,"worst_scaled_power_identity_error":worst,"worst_force_roundoff_ratio":force_ratio,"full_case_qualified":false,"physical_work_certified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_face_controls_match_independent_contact_power() {
        validate().unwrap();
    }
    #[test]
    fn all_active_pairs_in_the_full_original_adaptive_impact_pass_independent_power_checks() {
        runtime().unwrap();
    }
    #[test]
    fn incomplete_active_pair_motion_is_rejected_without_mutation() {
        let mut state = native::State::original().unwrap();
        for _ in 0..8 {
            let step = state.evaluate(1e-4).unwrap();
            state.commit(step);
        }
        let step = state.evaluate(1e-4).unwrap();
        let secondary = step.contact.pairs.first().unwrap().2;
        state.velocity.remove(&secondary);
        let before = format!("{state:?}");
        assert!(work::at_epoch(&state, &step.contact).is_err());
        assert_eq!(before, format!("{state:?}"));
    }
    fn triangle() -> pair::Input {
        pair::Input {
            master: [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 2., 0.]],
            master_velocity: [[0.; 3]; 4],
            secondary: [0.5, 0.5, 0.8],
            secondary_velocity: [0.4, 0., -0.2],
            secondary_mass: 1.,
            pair_stiffness: 10.,
            gap: 1.5,
            dt: 0.001,
            triangle: true,
        }
    }
    #[test]
    fn flat_triangle_sliding_closes_power_and_uses_positive_dissipation() {
        let input = triangle();
        let r = pair::evaluate_friction_terms(input, 0.1, 1.)
            .unwrap()
            .unwrap()
            .0;
        let w = work::evaluate(input, &r, 0.1, 1.).unwrap();
        assert!(w.normal_damping > 0. && w.friction > 0.);
        assert!(w.power_identity_error.abs() < 1e-13);
        assert_eq!(w.geometric, 0.);
        let mut changed = r;
        changed.secondary_force[0] += 1e-3;
        assert!(work::evaluate(input, &changed, 0.1, 1.).is_err());
    }
    #[test]
    fn common_translation_preserves_constitutive_power() {
        let input = triangle();
        let r = pair::evaluate_friction_terms(input, 0.1, 1.)
            .unwrap()
            .unwrap()
            .0;
        let a = work::evaluate(input, &r, 0.1, 1.).unwrap();
        let mut input = input;
        let common = [2., -3., 4.];
        for d in 0..3 {
            input.secondary_velocity[d] += common[d];
            for v in &mut input.master_velocity {
                v[d] += common[d];
            }
        }
        let r = pair::evaluate_friction_terms(input, 0.1, 1.)
            .unwrap()
            .unwrap()
            .0;
        let b = work::evaluate(input, &r, 0.1, 1.).unwrap();
        for (a, b) in [
            (a.potential_rate, b.potential_rate),
            (a.normal_damping, b.normal_damping),
            (a.friction, b.friction),
            (a.nodal_power, b.nodal_power),
        ] {
            assert!((a - b).abs() < 1e-13);
        }
    }
}
