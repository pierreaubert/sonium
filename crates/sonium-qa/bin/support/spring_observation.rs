//! Converts prescribed axial-motion diagnostics to staggered reference epochs.
//!
//! TH/NODE velocities are stored at t-h/2. Global momentum uses the mean
//! of neighboring half-step velocities, and kinetic energy squares that mean.
//! Constraint work contains the mean of the two kinetic energies instead.
//! Those two energies differ during acceleration; their difference is part of
//! the reported balance residual. This conversion affects observation only:
//! native constitutive evolution and physical energy checks remain unchanged.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::plasticity::funct::Funct1D;

pub(crate) fn observe(
    name: &str,
    time: f64,
    reference_dt: f64,
    moving_mass: f64,
    velocity: &Funct1D,
    physical_value: f64,
) -> f64 {
    if time == 0.0 {
        return physical_value;
    }
    let before = velocity.eval_extrapolated(time - 0.5 * reference_dt);
    let after = velocity.eval_extrapolated(time + 0.5 * reference_dt);
    let at_time = velocity.eval_extrapolated(time);
    let mean = 0.5 * (before + after);
    let physical_ke = 0.5 * moving_mass * at_time.powi(2);
    let global_ke = 0.5 * moving_mass * mean.powi(2);
    let work_ke = 0.25 * moving_mass * (before.powi(2) + after.powi(2));
    physical_value
        + match name {
            "X-MOMENTUM" => moving_mass * (mean - at_time),
            "KINETIC ENERGY" => global_ke - physical_ke,
            "EXTERNAL WORK" => work_ke - physical_ke,
            "NO NAME" => global_ke - work_ke,
            _ => 0.0,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn staggered_energy_difference_is_not_native_energy_drift() {
        let velocity =
            Funct1D::new(vec![0.0, 1.0, 1.001, 2.0], vec![20.0, 20.0, -20.0, -20.0]).unwrap();
        let observe = |name, value| observe(name, 1.0, 0.001, 2.5, &velocity, value);
        assert!((observe("X-MOMENTUM", 50.0) - 25.0).abs() < 1e-8);
        assert!((observe("KINETIC ENERGY", 500.0) - 125.0).abs() < 1e-8);
        assert!((observe("EXTERNAL WORK", 500.0) - 250.0).abs() < 1e-8);
        assert!((observe("NO NAME", 0.0) + 125.0).abs() < 1e-8);
    }
}
