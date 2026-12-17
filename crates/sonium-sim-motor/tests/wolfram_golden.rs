//! Rotor centrifugal scaling check for `sonium-sim-motor`.
//!
//! Verifies that the live `MotorSimulator::mech_check` FEM centrifugal stress
//! solver obeys exact quadratic speed scaling (`u_r ~ omega^2`, `SF ~ 1/omega^2`).

// Rust guideline compliant 2026-10-09

use sonium_sim_motor::{MotorDesign, MotorSimulator, SimOptions};

#[test]
fn rotor_mech_check_scales_quadratically_with_speed() {
    // Doubling rpm at delta_t_k = 0 must scale radial growth by 4x and safety factor by 1/4x.
    let design = MotorDesign::geo30mm().expect("geo30mm loads");
    let sim = MotorSimulator::new(design, SimOptions::default()).expect("mesh builds");
    let m1 = sim.mech_check(10_000.0, 0.0).expect("10k rpm mech check");
    let m2 = sim.mech_check(20_000.0, 0.0).expect("20k rpm mech check");
    let growth_ratio = m2.max_radial_growth_m / m1.max_radial_growth_m;
    let sf_ratio = m1.safety_factor_min / m2.safety_factor_min;
    assert!(
        (growth_ratio - 4.0).abs() < 1e-6,
        "centrifugal growth must scale as omega^2: got {growth_ratio}"
    );
    assert!(
        (sf_ratio - 4.0).abs() < 1e-6,
        "centrifugal SF must scale as 1/omega^2: got {sf_ratio}"
    );
}
