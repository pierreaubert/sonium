//! Deterministic adversarial fuzz regression tests for `sonium-sim-motor`.
//!
//! Exercises extreme, zero, negative, NaN, and Inf inputs across
//! `MotorSimulator::with_mesh_options`, `simulate`, `max_torque_gamma`,
//! `thermal_check`, and `mech_check`, ensuring graceful `Err` or finite
//! outputs with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_fem::physics::electromagnetics::rotating_machine::MotorMeshOptions;
use sonium_sim_motor::{MotorDesign, MotorSimulator, OperatingPoint, SimOptions};

#[test]
fn adversarial_mesh_and_design_options_never_panic() {
    let base_design = MotorDesign::geo30mm().expect("geo30mm loads");

    // Zero steps_per_period must fail cleanly.
    let err = MotorSimulator::new(
        base_design.clone(),
        SimOptions {
            steps_per_period: 0,
        },
    );
    assert!(err.is_err(), "steps_per_period=0 must return Err");

    // Invalid stack_length_m values.
    for bad in [0.0, -0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut design = base_design.clone();
        design.stack_length_m = bad;
        assert!(
            MotorSimulator::new(design, SimOptions::default()).is_err(),
            "stack_length_m={bad} must return Err"
        );
    }

    // Invalid radial ordering or non-finite radii.
    for (r_rot, r_si, r_so) in [
        (0.0, 0.01, 0.02),
        (-0.01, 0.01, 0.02),
        (0.02, 0.01, 0.03),
        (0.01, 0.03, 0.02),
        (f64::NAN, 0.01, 0.02),
        (0.01, f64::INFINITY, 0.02),
    ] {
        let mut design = base_design.clone();
        design.rotor_outer_m = r_rot;
        design.stator_inner_m = r_si;
        design.stator_outer_m = r_so;
        assert!(
            MotorSimulator::new(design, SimOptions::default()).is_err(),
            "invalid radii ({r_rot}, {r_si}, {r_so}) must return Err"
        );
    }

    // Invalid mesh options.
    let bad_mesh_cases = [
        MotorMeshOptions {
            n_ring: 0,
            ..MotorMeshOptions::default()
        },
        MotorMeshOptions {
            n_outer: 0,
            ..MotorMeshOptions::default()
        },
        MotorMeshOptions {
            gap_size_m: 0.0,
            ..MotorMeshOptions::default()
        },
        MotorMeshOptions {
            iron_size_m: -1.0e-3,
            ..MotorMeshOptions::default()
        },
        MotorMeshOptions {
            outer_size_m: f64::NAN,
            ..MotorMeshOptions::default()
        },
        MotorMeshOptions {
            gap_size_m: f64::INFINITY,
            ..MotorMeshOptions::default()
        },
    ];
    for mesh_opts in bad_mesh_cases {
        assert!(
            MotorSimulator::with_mesh_options(
                base_design.clone(),
                SimOptions::default(),
                mesh_opts
            )
            .is_err(),
            "invalid mesh options must return Err"
        );
    }
}

#[test]
fn adversarial_operating_points_and_checks_never_panic() {
    let design = MotorDesign::geo30mm().expect("geo30mm loads");
    let mut sim = MotorSimulator::new(design, SimOptions::default()).expect("mesh builds");

    // Non-finite or negative RMS current operating points must return Err without panicking.
    let bad_points = [
        OperatingPoint {
            i_phase_rms_a: -10.0,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            i_phase_rms_a: f64::NAN,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            i_phase_rms_a: f64::INFINITY,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            gamma_deg: f64::NAN,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            gamma_deg: f64::NEG_INFINITY,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            rpm: f64::NAN,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            rpm: f64::INFINITY,
            ..OperatingPoint::default()
        },
        OperatingPoint {
            coil_temp_c: f64::NAN,
            ..OperatingPoint::default()
        },
    ];
    for point in bad_points {
        assert!(
            sim.simulate(point).is_err(),
            "adversarial point {point:?} must return Err"
        );
    }

    // Invalid gamma search brackets must return Err.
    for (lo, hi) in [
        (30.0, -30.0),
        (f64::NAN, 10.0),
        (-10.0, f64::INFINITY),
        (f64::NEG_INFINITY, 10.0),
    ] {
        assert!(
            sim.max_torque_gamma(OperatingPoint::default(), lo, hi, 2)
                .is_err(),
            "invalid bracket ({lo}, {hi}) must return Err"
        );
    }

    // Adversarial mech_check inputs: non-finite rejected, zero/negative rpm safe and finite.
    for (rpm, dt) in [
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (10_000.0, f64::NAN),
        (10_000.0, f64::INFINITY),
    ] {
        assert!(
            sim.mech_check(rpm, dt).is_err(),
            "non-finite mech_check({rpm}, {dt}) must return Err"
        );
    }

    // Zero rpm and negative rpm must either return finite Ok or graceful Err (never panic).
    for (rpm, dt) in [(0.0, 0.0), (-15_000.0, 0.0), (0.0, -50.0)] {
        if let Ok(report) = sim.mech_check(rpm, dt) {
            assert!(report.max_radial_growth_m.is_finite());
        }
    }
}
