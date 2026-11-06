//! Computed-pressure AIRBAGA1/Law19 fullmesh coupling diagnostic.

#![expect(
    clippy::duplicate_mod,
    reason = "The independent shell kernels share a stateless viscosity helper."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared kernels expose additional fields verified by the operator diagnostics."
)]
#[path = "../bin/support/leak_gas_mechanics.rs"]
mod native;
use std::path::Path;

fn model() -> Result<native::Coupled, String> {
    native::Coupled::new(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        0.9_f32 as f64,
    )
}
fn validate() -> Result<serde_json::Value, String> {
    let mut state = model()?;
    let initial_volume = state.pressure_loads()?.volume;
    let initial_mass = state.gas.state.mass;
    let mut impulse = [0.; 3];
    let mut worst: f64 = 0.;
    for _ in 0..200 {
        let current = state.pressure_loads()?;
        // Zero loss isolates sealed gas coupling with the original fixed plane wall.
        let r = state.advance(0.0005, native::LossRates::default())?;
        for (id, n) in &r.nodes {
            for (axis, total) in impulse.iter_mut().enumerate() {
                *total += r.velocity_dt * (current.forces[id][axis] + n.reaction[axis])
                    + n.wall.node_impulse[axis];
            }
        }
        let momentum: [f64; 3] = std::array::from_fn(|axis| {
            state
                .mechanics
                .nodes
                .values()
                .map(|n| n.parameters.mass * n.state.velocity[axis])
                .sum()
        });
        for (a, b) in momentum.into_iter().zip(impulse) {
            worst = worst.max((a - b).abs());
        }
    }
    let final_geometry = state.pressure_loads()?;
    if worst > 1e-12
        || !worst.is_finite()
        || state.gas.state.mass <= initial_mass
        || final_geometry.volume <= initial_volume
        || state.gas.state.injection_enthalpy <= 0.
    {
        return Err("computed-pressure fullmesh coupling diagnostic failed".into());
    }
    Ok(
        serde_json::json!({"nodes":state.mechanics.nodes.len(),"shells":state.mechanics.shell_loads.limits.len(),"steps":200,"end":state.mechanics.time,"initial_gas_mass":initial_mass,"final_gas_mass":state.gas.state.mass,"initial_volume":initial_volume,"final_volume":final_geometry.volume,"final_pressure":state.gas.state.pressure,"final_temperature":state.gas.state.temperature,"surface_density":state.surface_density,"worst_absolute_momentum_defect":worst,"full_case_qualified":false,"physical_work_certified":false,"scope":"Original five-species injection and computed AIRBAGA1 pressure drive independent612-shell mechanics;sealed coupling control with original wall;TYPE7/TYPE11 enabled;full native END40 histories remain unqualified"}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: computed gas pressure coupled to full original LAW19 mechanical mesh;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn computed_pressure_drives_the_original_fullmesh_with_injection() {
        validate().unwrap();
    }
    #[test]
    fn gas_failure_after_mechanical_drift_preserves_both_states() {
        let mut state = model().unwrap();
        state.advance(0.0005, native::LossRates::default()).unwrap();
        let mut clean = state.clone();
        let before = format!("{state:?}");
        assert!(
            state
                .advance(
                    0.0005,
                    native::LossRates {
                        mass: [1e10; 6],
                        energy: [0.; 6]
                    }
                )
                .is_err()
        );
        assert_eq!(format!("{state:?}"), before);
        state.advance(0.0005, native::LossRates::default()).unwrap();
        clean.advance(0.0005, native::LossRates::default()).unwrap();
        assert_eq!(format!("{state:?}"), format!("{clean:?}"));
    }
    #[test]
    fn excessive_timestep_does_not_advance_either_system() {
        let mut state = model().unwrap();
        let before = format!("{state:?}");
        assert!(
            state
                .advance(2. * state.timestep_limit(), native::LossRates::default())
                .is_err()
        );
        assert_eq!(format!("{state:?}"), before);
    }
}
