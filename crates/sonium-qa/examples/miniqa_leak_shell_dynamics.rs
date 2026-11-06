//! Compiled nodal controls and full original LAW19 shell mechanics diagnostic.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell diagnostics share a stateless viscosity helper."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "The shared shell kernels expose additional independently validated fields."
)]
#[path = "../bin/support/leak_shell_dynamics.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    position: [f64; 3],
    displacement: [f64; 3],
    velocity: [f64; 3],
    angular: [f64; 3],
    force: [f64; 3],
    moment: [f64; 3],
    mass: f64,
    inertia: f64,
    previous_dt: f64,
    dt: f64,
    fixed: bool,
    response: [f64; 24],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn controls() -> Result<f64, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_motion_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.controls.len() != 4896
    {
        return Err("nodal fixture provenance/scope".into());
    }
    let mut worst: f64 = 0.;
    for (id, c) in fixture.controls.iter().enumerate() {
        let s = native::nodal::State {
            position: c.position,
            displacement: c.displacement,
            velocity: c.velocity,
            angular: c.angular,
        };
        let r = s.advance(
            native::nodal::Parameters {
                mass: c.mass,
                inertia: c.inertia,
                translation_fixed: c.fixed,
            },
            native::nodal::Step {
                force: std::array::from_fn(|i| if i < 3 { c.force[i] } else { c.moment[i - 3] }),
                previous_dt: c.previous_dt,
                dt: c.dt,
            },
        )?;
        let mut actual = Vec::from(r.acceleration);
        actual.extend(r.state.velocity);
        actual.extend(r.state.angular);
        actual.extend(r.state.position);
        actual.extend(r.state.displacement);
        actual.extend([0.; 6]);
        for (a, b) in actual.iter().zip(c.response) {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("nodal control{id}: {a} != {b}"));
            }
            worst = worst.max(error);
        }
        assert_eq!(
            &r.reaction[..3],
            &c.force.map(|f| if c.fixed { -f } else { 0. })
        );
        assert_eq!(
            r.velocity_projection_impulse,
            c.velocity.map(|v| if c.fixed { -c.mass * v } else { 0. })
        );
    }
    Ok(worst)
}
fn mesh() -> Result<native::assembly::initial::InitialState, String> {
    native::assembly::initial::initialize(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
    )
}
fn load(state: &native::Dynamics, acceleration: [f64; 3]) -> BTreeMap<i64, [f64; 6]> {
    state
        .nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                std::array::from_fn(|i| {
                    if i < 3 {
                        n.parameters.mass * acceleration[i]
                    } else {
                        0.
                    }
                }),
            )
        })
        .collect()
}
fn transient() -> Result<serde_json::Value, String> {
    let initial = mesh()?;
    let mut state = native::Dynamics::new(&initial)?;
    let external = load(&state, [0.001, -0.002, -0.01]);
    let mut worst: f64 = 0.;
    let mut previous_momentum = [0.; 3];
    let mut impulse = [0.; 3];
    for step in 0..80 {
        // Vary the interval to exercise the actual staggered velocity epoch.
        let dt = if step % 3 == 0 { 0.0001 } else { 0.00005 };
        let response = state.advance(&external, dt)?;
        for (id, r) in &response.nodes {
            for (axis, total) in impulse.iter_mut().enumerate() {
                *total += response.velocity_dt * (external[id][axis] + r.reaction[axis]);
            }
        }
        let momentum: [f64; 3] = std::array::from_fn(|axis| {
            state
                .nodes
                .values()
                .map(|n| n.parameters.mass * n.state.velocity[axis])
                .sum()
        });
        for i in 0..3 {
            worst = worst.max((momentum[i] - impulse[i]).abs());
        }
        if !worst.is_finite() || worst > 1e-12 {
            return Err("original shell dynamics momentum mismatch".into());
        }
        for (&id, n) in &state.nodes {
            if n.parameters.translation_fixed
                && (n.state.position != initial.nodes[&id].folded || n.state.velocity != [0.; 3])
            {
                return Err("original support drift".into());
            }
        }
        previous_momentum = momentum;
    }
    if previous_momentum.iter().all(|v| v.abs() < 1e-12) {
        return Err("no independent nodal motion".into());
    }
    Ok(
        serde_json::json!({"nodes":state.nodes.len(),"shells":state.shell_loads.limits.len(),"steps":80,"end":state.time,"worst_absolute_momentum_defect":worst,"initial_shell_energy":state.initial_shell_energy,"full_case_qualified":false,"physical_work_certified":false,"scope":"Full602-node612-shell independently integrated mechanics under diagnostic body loads;original pressure/contact/gas still missing"}),
    )
}
fn main() -> Result<(), String> {
    let worst = controls()?;
    println!("worst scaled nodal source error: {worst}");
    println!(
        "{}",
        serde_json::to_string_pretty(&transient()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: 4896 compiled nodal controls and original fullmesh shell mechanics;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_compiled_nodal_motion_controls_match() {
        controls().unwrap();
    }
    #[test]
    fn original_mesh_independent_dynamics_preserves_supports_and_momentum() {
        transient().unwrap();
    }
    #[test]
    fn shell_failure_after_drift_rolls_back_the_entire_mechanical_state() {
        let initial = mesh().unwrap();
        let mut state = native::Dynamics::new(&initial).unwrap();
        let external = load(&state, [0., 0., -0.01]);
        state.advance(&external, 0.0001).unwrap();
        let mut clean = state.clone();
        let before = format!("{state:?}");
        let mut bad = external.clone();
        bad.last_entry().unwrap().get_mut()[0] = 1e200;
        assert!(state.advance(&bad, 0.0001).is_err());
        assert_eq!(format!("{state:?}"), before);
        state.advance(&external, 0.0001).unwrap();
        clean.advance(&external, 0.0001).unwrap();
        assert_eq!(format!("{state:?}"), format!("{clean:?}"));
    }
    #[test]
    fn invalid_mass_timestep_and_incomplete_or_nonfinite_loads_are_rejected() {
        let initial = mesh().unwrap();
        let mut state = native::Dynamics::new(&initial).unwrap();
        let good = load(&state, [0.; 3]);
        let before = format!("{state:?}");
        let mut bad = good.clone();
        bad.pop_last();
        assert!(state.advance(&bad, 0.0001).is_err());
        let mut bad = good.clone();
        bad.last_entry().unwrap().get_mut()[0] = f64::NAN;
        assert!(state.advance(&bad, 0.0001).is_err());
        assert!(
            state
                .advance(&good, 2. * state.shell_loads.minimum_dt)
                .is_err()
        );
        assert!(state.advance(&good, 0.).is_err());
        assert_eq!(format!("{state:?}"), before);
        let n = state.nodes.first_key_value().unwrap().1;
        for mass in [0., -1., f64::NAN, f64::MIN_POSITIVE * 1e-10] {
            assert!(
                n.state
                    .advance(
                        native::nodal::Parameters {
                            mass,
                            ..n.parameters
                        },
                        native::nodal::Step {
                            force: [1.; 6],
                            previous_dt: 0.,
                            dt: 0.01
                        }
                    )
                    .is_err()
            );
        }
    }
}
