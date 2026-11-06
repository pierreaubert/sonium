//! Analytic complex-pressure and RMS work checks of the closed radiation trace.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_speaker_modeling::resolved_acoustics::{ACOUSTIC_PML, PHYSICAL_EXTERIOR};
use sonium_sim_speaker_modeling::resolved_radiation::ExteriorRadiationTrace;
use sonium_sim_speaker_modeling::{ResolvedAcousticConfig, ResolvedAcousticModel};

#[test]
fn outgoing_monopole_phase_amplitude_and_work_converge_on_a_closed_surface() {
    check_multipole(false);
}

#[test]
fn outgoing_dipole_phase_amplitude_and_work_converge_on_a_closed_surface() {
    check_multipole(true);
}

fn check_multipole(dipole: bool) {
    let amplitude = Complex64::new(1e-4, -2e-4);
    let frequency = 250.;
    let mut errors = Vec::new();
    for cells in [4, 8, 16] {
        let model = ResolvedAcousticModel::build(ResolvedAcousticConfig {
            cells_per_physical_interval: cells,
            ..Default::default()
        })
        .unwrap();
        let k = std::f64::consts::TAU * frequency / model.config.fluid.speed_of_sound;
        let analytic = |radius: f64, axial: f64| {
            let base = amplitude * Complex64::from_polar(1. / radius, -k * radius);
            if dipole {
                base * Complex64::new(1., -1. / (k * radius)) * axial / radius
            } else {
                base
            }
        };
        let pressure = model
            .mesh
            .nodes
            .iter()
            .map(|node| {
                let radius = node.x.hypot(node.y).max(1e-9);
                analytic(radius, node.y)
            })
            .collect::<Vec<_>>();
        let trace = ExteriorRadiationTrace::build_variational(
            &model.mesh,
            &pressure,
            k,
            PHYSICAL_EXTERIOR,
            ACOUSTIC_PML,
        )
        .unwrap();
        let mut worst: f64 = 0.;
        for observation in [[0., 0., 1.25], [0., 0., -2.5], [1., 0., 1.]] {
            let radius = f64::hypot(f64::hypot(observation[0], observation[1]), observation[2]);
            let exact = analytic(radius, observation[2]);
            let calculated = trace.pressure_at(k, observation, 48).unwrap();
            worst = worst.max((calculated - exact).norm() / exact.norm());
            let angular_refined = trace.pressure_at(k, observation, 96).unwrap();
            assert!((calculated - angular_refined).norm() / exact.norm() < 1e-8);
        }
        let exact_power = 4. * std::f64::consts::PI * amplitude.norm_sqr()
            / (model.config.fluid.density * model.config.fluid.speed_of_sound)
            / if dipole { 3. } else { 1. };
        let normal_work = trace
            .normal_work_w(
                std::f64::consts::TAU * frequency,
                model.config.fluid.density,
            )
            .unwrap();
        let sphere_power = trace
            .far_field_sphere_power_w(
                k,
                model.config.fluid.density,
                model.config.fluid.speed_of_sound,
                10.,
                64,
                48,
            )
            .unwrap();
        let work_error = (normal_work - exact_power).abs() / exact_power;
        let sphere_error = (sphere_power - exact_power).abs() / exact_power;
        eprintln!(
            "dipole={dipole}, cells={cells}: complex={worst}, work={work_error}, sphere={sphere_error}"
        );
        errors.push((worst, work_error, sphere_error));
        assert!(trace.pressure_at(k, [0., 0., 0.], 48).is_err());
        assert!(trace.pressure_at(k, [0., 0., 1.], 0).is_err());
        assert!(trace.pressure_at(f64::NAN, [0., 0., 1.], 48).is_err());
        assert!(trace.normal_work_w(0., model.config.fluid.density).is_err());
        assert!(
            ExteriorRadiationTrace::build(
                &model.mesh,
                &pressure[..pressure.len() - 1],
                PHYSICAL_EXTERIOR,
                ACOUSTIC_PML
            )
            .is_err()
        );
        assert!(
            ExteriorRadiationTrace::build(&model.mesh, &pressure, PHYSICAL_EXTERIOR, -999).is_err()
        );
    }
    // A 1% complex-amplitude/work criterion catches the legacy phase reversal
    // and open-surface defect. Mesh errors must decrease on both refinements.
    for pair in errors.windows(2) {
        assert!(pair[1].0 < pair[0].0);
        assert!(pair[1].1 < pair[0].1);
        assert!(pair[1].2 < pair[0].2);
    }
    let fine = errors.last().unwrap();
    assert!(fine.0 < 0.01 && fine.1 < 0.01 && fine.2 < 0.01);
}
