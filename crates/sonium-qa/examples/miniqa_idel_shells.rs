//! Original IDEL full shell assembly diagnostic without contact or rigid-body evolution.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_shells.rs"]
mod native;
use std::collections::BTreeMap;

type Positions = BTreeMap<usize, [f64; 3]>;
type Velocities = BTreeMap<usize, [f64; 6]>;
fn initial(state: &native::State) -> (Positions, Velocities) {
    (
        state
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect(),
        state
            .model
            .nodes
            .iter()
            .map(|(&id, n)| {
                (
                    id,
                    [n.velocity[0], n.velocity[1], n.velocity[2], 0., 0., 0.],
                )
            })
            .collect(),
    )
}
fn validate() -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let (mut position, mut velocity) = initial(&state);
    let initial = state.evaluate(&position, &velocity, 0., 0.9_f32 as f64)?;
    let max_initial_force = initial
        .force
        .values()
        .flatten()
        .map(|v| v.abs())
        .fold(0_f64, f64::max);
    if max_initial_force != 0. || initial.internal_energy != 0. || initial.hourglass_energy != 0. {
        return Err("nonzero original virgin IDEL shell force/work".into());
    }
    // Prescribed physical nodal inputs exercise assembly independently of any
    // reference response. They do not represent the original coupled impact.
    for (&id, n) in &state.model.nodes {
        if !state.model.plate.secondary.contains(&id) && id != state.model.plate.master {
            let [x, y, z] = n.position;
            velocity.insert(
                id,
                [
                    0.02 * (x - 1500.),
                    -0.01 * (y + 350.),
                    0.03 * (z - 600.),
                    0.002 * (y + 350.),
                    -0.001 * (x - 1500.),
                    0.004 * (z - 600.),
                ],
            );
        }
    }
    let mut max_net: f64 = 0.;
    let mut energy = 0.;
    let mut hg = 0.;
    let dt = 2e-7;
    for _ in 0..16 {
        for (&id, p) in &mut position {
            for i in 0..3 {
                p[i] += dt * velocity[&id][i];
            }
        }
        let next = state.evaluate(&position, &velocity, dt, 0.9_f32 as f64)?;
        let total: [f64; 3] = std::array::from_fn(|i| next.force.values().map(|f| f[i]).sum());
        max_net = max_net.max(total.into_iter().map(f64::abs).fold(0_f64, f64::max));
        energy = next.internal_energy;
        hg = next.hourglass_energy;
        state.elements = next.elements;
    }
    let drilling = state
        .model
        .triangles
        .iter()
        .filter(|t| {
            state.elements[&t.id]
                .drilling
                .stress
                .iter()
                .any(|v| v.abs() > 0.)
        })
        .count();
    if drilling != 0 || energy <= 0. || !energy.is_finite() || !hg.is_finite() || max_net > 1e-10 {
        return Err("incomplete or invalid full IDEL shell evolution".into());
    }
    Ok(
        serde_json::json!({"nodes":state.model.nodes.len(),"quads":state.model.quads.len(),"triangles":state.model.triangles.len(),"shells":state.elements.len(),"triangles_with_drilling_stress":drilling,"initial_force":max_initial_force,"maximum_net_internal_force":max_net,"reported_internal_energy":energy,"reported_hourglass_energy":hg,"full_case_qualified":false,"physical_work_certified":false,"scope":"Independent full358-shell assembly with native virgin material/hourglass/drilling state and prescribed motion. No original coupled END0.05 trajectory or qualification."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn all_original_quads_and_triangles_evolve_native_histories() {
        super::validate().unwrap();
    }
    #[test]
    fn common_translation_does_not_generate_shell_force_or_work() {
        let state = super::native::State::original().unwrap();
        let (mut p, mut v) = super::initial(&state);
        for (&id, n) in &mut p {
            for i in 0..3 {
                n[i] += [0.002, -0.003, 0.004][i];
            }
            v.insert(id, [0.2, -0.3, 0.4, 0., 0., 0.]);
        }
        let a = state.evaluate(&p, &v, 0.01, 0.9).unwrap();
        assert!(a.force.values().flatten().all(|v| v.abs() < 1e-12));
        assert!(a.internal_energy.abs() < 1e-20);
    }
    #[test]
    fn incomplete_and_nonfinite_motion_leaves_material_histories_unchanged() {
        let state = super::native::State::original().unwrap();
        let (mut p, v) = super::initial(&state);
        let saved = state
            .elements
            .iter()
            .map(|(&id, e)| (id, e.material.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        p.get_mut(&71).unwrap()[0] = f64::NAN;
        assert!(state.evaluate(&p, &v, 1e-7, 0.9).is_err());
        p.remove(&71);
        assert!(state.evaluate(&p, &v, 1e-7, 0.9).is_err());
        for (&id, e) in &state.elements {
            assert_eq!(e.material, saved[&id]);
        }
    }
}
