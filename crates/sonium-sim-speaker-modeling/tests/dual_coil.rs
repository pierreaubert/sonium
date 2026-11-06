//! Public two-coil network checks against independent equations and the existing driver.

// Rust guideline compliant 2026-10-09
use num_complex::Complex64;
use sonium_sim_speaker_modeling::SpeakerDriverStudy;
use sonium_sim_speaker_modeling::dual_coil::{
    Coil, Connection, DualCoilAssembly, DualCoilError, Polarity,
};

fn assembly() -> DualCoilAssembly {
    let study = SpeakerDriverStudy::detailed_frequency_domain_driver();
    let coil = Coil {
        resistance_20c_ohm: study.voice_coil.resistance_ohm / 2.0,
        resistance_temperature_coefficient_per_k: 0.00393,
        temperature_c: 20.0,
        inductance_h: study.voice_coil.inductance_h / 2.0,
        active_wire_length_m: study.voice_coil.bl_tm / 2.0,
        gap_flux_density_t: 1.0,
        winding: Polarity::Forward,
    };
    let mut second = coil.clone();
    second.gap_flux_density_t = -1.0;
    second.winding = Polarity::Reversed;
    DualCoilAssembly {
        coils: [coil, second],
        mutual_inductance_h: 0.0,
        moving_system: study.moving_system,
    }
}

fn close(a: Complex64, b: Complex64) {
    assert!(
        (a - b).norm() <= 1e-11 * a.norm().max(b.norm()).max(1e-14),
        "{a} != {b}"
    );
}

#[test]
fn series_matches_existing_single_coil_driver_and_opposite_gaps_add() {
    let study = SpeakerDriverStudy::detailed_frequency_domain_driver();
    let model = assembly();
    for f in [10.0, 50.0, 300.0, 1100.0, 20_000.0] {
        let load = study.mechanical_radiation_impedance(f).unwrap()
            + study.enclosure_mechanical_impedance(f).unwrap();
        let voltage = Complex64::new(2.3, -0.7);
        let reference = study.try_small_signal_response_at(f, voltage).unwrap();
        let result = model
            .solve(f, voltage, load, Connection::Series(Polarity::Forward))
            .unwrap();
        close(result.terminal_current_a, reference.current);
        close(result.velocity_m_per_s, reference.coil_velocity);
        close(result.displacement_m, reference.diaphragm_displacement);
        close(result.coil_force_n[0], result.coil_force_n[1]);
        assert!(result.power_balance_residual_w.abs() < 1e-11);
    }
}

#[test]
fn wrong_winding_or_wiring_cancels_motion_while_heating_remains() {
    let model = assembly();
    let v = Complex64::new(2.83, 0.0);
    let no_load = Complex64::new(0.0, 0.0);
    for parallel in [false, true] {
        let connection = if parallel {
            Connection::Parallel(Polarity::Reversed)
        } else {
            Connection::Series(Polarity::Reversed)
        };
        let result = model.solve(100.0, v, no_load, connection).unwrap();
        assert_eq!(result.velocity_m_per_s, no_load);
        assert!(result.coil_joule_power_w.iter().all(|p| *p > 0.0));
        close(result.coil_force_n[0], -result.coil_force_n[1]);
        let mut wrong = model.clone();
        wrong.coils[1].winding = Polarity::Forward;
        let reference_connection = if parallel {
            Connection::Parallel(Polarity::Forward)
        } else {
            Connection::Series(Polarity::Forward)
        };
        let wrong = wrong
            .solve(100.0, v, no_load, reference_connection)
            .unwrap();
        close(result.velocity_m_per_s, wrong.velocity_m_per_s);
        close(result.terminal_current_a, wrong.terminal_current_a);
    }
}

#[test]
fn unequal_parallel_coils_close_each_electrical_and_mechanical_equation() {
    let mut model = assembly();
    model.coils[1].temperature_c = 160.0;
    model.coils[1].active_wire_length_m *= 0.8;
    model.coils[1].inductance_h *= 1.3;
    model.mutual_inductance_h = -0.2 * model.coils[0].inductance_h;
    let voltage = Complex64::new(1.1, 0.4);
    for sign in [Polarity::Forward, Polarity::Reversed] {
        let s = if sign == Polarity::Forward { 1.0 } else { -1.0 };
        for f in [20.0, 300.0, 1100.0, 15_000.0] {
            let omega = std::f64::consts::TAU * f;
            let load = Complex64::new(2.0, 0.01 * omega);
            let result = model
                .solve(f, voltage, load, Connection::Parallel(sign))
                .unwrap();
            close(result.coil_voltage_v[0], voltage);
            close(result.coil_voltage_v[1], s * voltage);
            close(
                result.terminal_current_a,
                result.coil_current_a[0] + s * result.coil_current_a[1],
            );
            let mechanical = model.moving_system.try_mechanical_impedance(f).unwrap() + load;
            close(
                mechanical * result.velocity_m_per_s,
                result.coil_force_n[0] + result.coil_force_n[1],
            );
            for k in 0..2 {
                let c = &model.coils[k];
                let z = Complex64::new(c.resistance_ohm().unwrap(), omega * c.inductance_h);
                let expected = z * result.coil_current_a[k]
                    + Complex64::new(0.0, omega * model.mutual_inductance_h)
                        * result.coil_current_a[1 - k]
                    + c.force_factor_tm().unwrap() * result.velocity_m_per_s;
                close(expected, result.coil_voltage_v[k]);
            }
            assert!((result.coil_current_a[0] - s * result.coil_current_a[1]).norm() > 1e-6);
            assert!(result.power_balance_residual_w.abs() < 1e-11);
        }
    }
}

#[test]
fn reference_reversal_preserves_terminal_physics_and_mutual_energy() {
    let mut model = assembly();
    model.coils[1].temperature_c = 120.0;
    model.mutual_inductance_h = model.coils[0].inductance_h * 0.5;
    let mut reversed = model.clone();
    reversed.coils[1].winding = Polarity::Forward;
    reversed.mutual_inductance_h *= -1.0;
    for (a, b) in [
        (
            Connection::Series(Polarity::Forward),
            Connection::Series(Polarity::Reversed),
        ),
        (
            Connection::Parallel(Polarity::Forward),
            Connection::Parallel(Polarity::Reversed),
        ),
    ] {
        let first = model
            .solve(
                300.0,
                Complex64::new(2.83, -0.1),
                Complex64::new(2.0, 3.0),
                a,
            )
            .unwrap();
        let second = reversed
            .solve(
                300.0,
                Complex64::new(2.83, -0.1),
                Complex64::new(2.0, 3.0),
                b,
            )
            .unwrap();
        close(first.velocity_m_per_s, second.velocity_m_per_s);
        close(first.terminal_current_a, second.terminal_current_a);
        close(first.coil_current_a[1], -second.coil_current_a[1]);
        close(first.coil_force_n[1], second.coil_force_n[1]);
        assert_eq!(first.coil_joule_power_w, second.coil_joule_power_w);
    }
}

#[test]
fn voltage_scaling_zero_drive_and_perfect_mutual_coupling_are_supported() {
    let mut model = assembly();
    model.mutual_inductance_h = model.coils[0].inductance_h;
    for connection in [
        Connection::Series(Polarity::Forward),
        Connection::Series(Polarity::Reversed),
        Connection::Parallel(Polarity::Forward),
        Connection::Parallel(Polarity::Reversed),
    ] {
        let load = Complex64::new(1.0, -0.3);
        let zero = model
            .solve(300.0, Complex64::new(0.0, 0.0), load, connection)
            .unwrap();
        assert_eq!(zero.input_real_power_w, 0.0);
        let one = model
            .solve(300.0, Complex64::new(1.0, 0.0), load, connection)
            .unwrap();
        let two = model
            .solve(300.0, Complex64::new(2.0, 0.0), load, connection)
            .unwrap();
        close(two.velocity_m_per_s, 2.0 * one.velocity_m_per_s);
        close(two.terminal_current_a, 2.0 * one.terminal_current_a);
        assert!((two.input_real_power_w - 4.0 * one.input_real_power_w).abs() < 1e-12);
    }
}

#[test]
fn invalid_or_nonpassive_data_and_unrepresentable_solutions_are_rejected() {
    let model = assembly();
    let solve = |m: &DualCoilAssembly, f, v, load| {
        m.solve(f, v, load, Connection::Series(Polarity::Forward))
    };
    let v = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(solve(&model, bad, v, zero).is_err());
    }
    assert_eq!(
        solve(&model, 100.0, v, Complex64::new(-0.1, 0.0)),
        Err(DualCoilError::NonpassiveLoad)
    );
    assert!(solve(&model, 100.0, Complex64::new(f64::MAX, f64::MAX), zero).is_err());
    let mut bad = model.clone();
    bad.mutual_inductance_h = 2.0 * bad.coils[0].inductance_h;
    assert_eq!(bad.validate(), Err(DualCoilError::NonpassiveInductance));
    bad = model.clone();
    bad.coils[0].temperature_c = -274.0;
    assert!(bad.validate().is_err());
    bad = model.clone();
    bad.coils[0].resistance_temperature_coefficient_per_k = 1.0;
    bad.coils[0].temperature_c = 0.0;
    assert!(bad.validate().is_err());
    bad = model.clone();
    bad.coils[0].active_wire_length_m = f64::MAX;
    bad.coils[0].gap_flux_density_t = f64::MAX;
    assert!(bad.validate().is_err());
    let encoded = serde_json::to_value(&model).unwrap();
    assert_eq!(
        serde_json::from_value::<DualCoilAssembly>(encoded).unwrap(),
        model
    );
}
