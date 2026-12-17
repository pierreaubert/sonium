//! Metamorphic property tests for `sonium-sim-propellers`.
//!
//! Verifies blade-passing harmonic frequencies, tip Mach number scaling
//! (`M_tip = omega * R / c`), Gutin/compact rotating-dipole polar symmetry &
//! 1/r spherical spreading, and actuator-disk thrust/torque/efficiency bounds.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_fem::physics::acoustics::aeroacoustics::PropellerSource;
use sonium_sim_propellers::{
    EvaluationMode, PropellerDesign, PropellerOperatingCondition, PropellerOperatingEnvelope,
    RotatingDipoleReference,
};
use std::f64::consts::PI;

fn valid_source(n_blades: usize, rpm: f64, tip_radius: f64, thrust: f64) -> PropellerSource {
    let hub_radius = 0.2 * tip_radius;
    let density = 1.225;
    let disk_area = PI * (tip_radius * tip_radius - hub_radius * hub_radius);
    let omega = rpm * std::f64::consts::TAU / 60.0;
    let ideal_hover_power = thrust * (thrust / (2.0 * density * disk_area)).sqrt();
    // Supply 2.5x ideal hover power so forward-flight envelope is well-populated.
    let torque = 2.5 * ideal_hover_power / omega;
    PropellerSource {
        n_blades,
        rpm,
        tip_radius,
        hub_radius,
        thrust,
        torque,
        speed_of_sound: 343.0,
        density,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn bpf_harmonics_and_tip_mach_obey_exact_scaling(
        n_blades in 2_usize..9,
        rpm in 1_000.0_f64..20_000.0,
        tip_radius in 0.04_f64..0.25,
        thrust in 1.0_f64..30.0,
    ) {
        let source = valid_source(n_blades, rpm, tip_radius, thrust);
        let omega = rpm * std::f64::consts::TAU / 60.0;
        let expected_tip_mach = omega * tip_radius / source.speed_of_sound;
        prop_assert!((source.tip_mach() - expected_tip_mach).abs() <= 1e-12 * expected_tip_mach.max(1.0));

        let spectrum = PropellerDesign::conventional(source.clone())
            .spectrum(5, EvaluationMode::FastSurrogate);
        prop_assert_eq!(spectrum.harmonics.len(), 5);

        let bpf = n_blades as f64 * rpm / 60.0;
        for (idx, h) in spectrum.harmonics.iter().enumerate() {
            let k = idx + 1;
            prop_assert_eq!(h.harmonic, k);
            prop_assert!((h.frequency_hz - k as f64 * bpf).abs() <= 1e-10 * (k as f64 * bpf));
            prop_assert!(h.pressure_pa.is_finite() && h.pressure_pa >= 0.0);
        }

        // Toroidal serrated treatment must never amplify pressure above conventional baseline.
        let quiet = PropellerDesign::toroidal_serrated(source)
            .spectrum(5, EvaluationMode::FastSurrogate);
        for (base_h, quiet_h) in spectrum.harmonics.iter().zip(quiet.harmonics.iter()) {
            prop_assert!(quiet_h.pressure_pa <= base_h.pressure_pa + 1e-12);
        }
    }

    #[test]
    fn rotating_dipole_obeys_polar_symmetry_and_inverse_distance_spreading(
        freq in 100.0_f64..5_000.0,
        p_eq in 0.01_f64..20.0,
        theta in 0.05_f64..(PI / 2.0),
        phi in -PI..PI,
        dist_scale in 1.2_f64..5.0,
    ) {
        let dipole = RotatingDipoleReference::try_from_equatorial_amplitude(
            1,
            freq,
            1.0,
            p_eq,
            1.225,
            343.0,
        )
        .expect("valid dipole");

        // Polar symmetry: |p(theta)| == |p(pi - theta)|, and nulls on axis (theta=0, pi).
        let p_north = dipole.peak_pressure_pa(theta).expect("valid theta");
        let p_south = dipole.peak_pressure_pa(PI - theta).expect("valid pi-theta");
        prop_assert!((p_north - p_south).abs() <= 1e-12 * p_eq.max(1.0));
        prop_assert!(dipole.peak_pressure_pa(0.0).unwrap().abs() < 1e-15);
        prop_assert!(dipole.peak_pressure_pa(PI).unwrap().abs() < 1e-14);

        // Far-field 1/r spreading & azimuthal magnitude invariance.
        let r1 = (343.0 / (2.0 * PI * freq)) * 4.0;
        let r2 = r1 * dist_scale;
        let c1 = dipole.complex_pressure_pa(r1, theta, phi).expect("far field r1");
        let c2 = dipole.complex_pressure_pa(r2, theta, phi + 1.0).expect("far field r2");
        let ratio = c1.magnitude_pa() / c2.magnitude_pa();
        prop_assert!((ratio - dist_scale).abs() <= 1e-11 * dist_scale);

        // Sphere-integrated dipole power equals 2/3 of isotropic reference power.
        let power_ratio = dipole.radiated_sound_power_w() / dipole.isotropic_reference_power_w();
        prop_assert!((power_ratio - 2.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn operating_envelope_respects_efficiency_and_rpm_load_scaling(
        n_blades in 2_usize..7,
        rpm in 2_000.0_f64..15_000.0,
        tip_radius in 0.05_f64..0.20,
        thrust in 2.0_f64..25.0,
        speed_frac in 0.0_f64..0.95,
        rpm_scale in 0.5_f64..2.0,
    ) {
        let source = valid_source(n_blades, rpm, tip_radius, thrust);
        let env = PropellerOperatingEnvelope::try_from_source(source.clone())
            .expect("valid operating envelope");

        let v = speed_frac * env.max_freestream_m_s();
        let pt = env.evaluate(v).expect("admitted forward speed");

        // Physical actuator-disk bounds:
        // 0 <= propulsive_efficiency <= ideal_actuator_efficiency < 1
        prop_assert!(pt.induced_velocity_m_s > 0.0);
        prop_assert!(pt.propulsive_efficiency >= 0.0);
        prop_assert!(pt.propulsive_efficiency <= pt.ideal_actuator_efficiency + 1e-12);
        prop_assert!(pt.ideal_actuator_efficiency < 1.0);
        prop_assert!(pt.power_margin_w >= 0.0);
        prop_assert!((pt.useful_power_w - thrust * v).abs() <= 1e-10 * pt.useful_power_w.max(1.0));

        // Constant-load-coefficient scaling: T ~ RPM^2, Q ~ RPM^2, P_shaft ~ RPM^3.
        let cond = PropellerOperatingCondition {
            freestream_m_s: 0.0,
            rpm: rpm * rpm_scale,
            inflow_angle_rad: 0.0,
            density_kg_m3: source.density,
            temperature_k: 288.15,
        };
        let mp = env.evaluate_condition(cond).expect("hover condition admitted");
        prop_assert!((mp.thrust_n / source.thrust - rpm_scale.powi(2)).abs() < 1e-11);
        prop_assert!((mp.torque_nm / source.torque - rpm_scale.powi(2)).abs() < 1e-11);
        prop_assert!((mp.shaft_power_w / env.shaft_power_w() - rpm_scale.powi(3)).abs() < 1e-11);
    }
}
