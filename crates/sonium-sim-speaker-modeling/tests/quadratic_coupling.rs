//! Verify quadratic original-DOF transfer, consistent forcing and coupled work.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::spaces::{FunctionSpace, H1Space};
use sonium_sim_speaker_modeling::{
    axisymmetric_linear::{
        AxisymmetricLinearConfig, AxisymmetricLinearModel, DIAPHRAGM, RegionModulus,
        RegionModulusSpec, STRUCTURAL_ACOUSTIC_INTERFACE,
    },
    resolved_acoustics::{ResolvedAcousticConfig, ResolvedAcousticModel},
    spatial_coupling::{
        Error, Motion, System,
        source::Source,
        trace::{Mortar, Trace},
    },
};
use std::f64::consts::PI;

fn model(radial: usize) -> AxisymmetricLinearModel {
    AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: radial,
        structural_axial_cells: 2,
        acoustic_axial_cells: 2,
        ..Default::default()
    })
    .unwrap()
}
fn fluid(source: &AxisymmetricLinearModel) -> ResolvedAcousticModel {
    let mut config = ResolvedAcousticConfig {
        diaphragm_radius_m: source.config.diaphragm_radius_m,
        cells_per_physical_interval: 4,
        pml_cells: 12,
        radial_pml_thickness_m: 0.2,
        upper_pml_thickness_m: 0.2,
        lower_pml_thickness_m: 0.2,
        ..Default::default()
    };
    config.fluid.density = source.config.fluid_density_kg_per_m3;
    config.fluid.speed_of_sound = source.config.sound_speed_m_per_s;
    config.configure_pml_for_sweep(100., 1e-6).unwrap();
    ResolvedAcousticModel::build(config).unwrap()
}

#[test]
fn nonmatching_quadratic_trace_integrates_quartic_work_and_preserves_zero_mean_mode() {
    let a = model(7);
    let b = model(11);
    let radius = a.config.diaphragm_radius_m;
    let source = Trace::quadratic(&a.structural_mesh, STRUCTURAL_ACOUSTIC_INTERFACE).unwrap();
    assert_eq!(source.degree(), 2);
    assert!(
        source
            .nodes()
            .iter()
            .any(|&i| i >= a.structural_mesh.num_nodes())
    );
    let coordinates = H1Space::new(PolynomialDegree::P2)
        .dof_coordinates(&a.structural_mesh)
        .unwrap();
    let velocity: Vec<_> = coordinates
        .iter()
        .map(|p| C::new(1., 2.) * ((p[0] / radius).powi(2) - 0.5))
        .collect();
    for quadratic_target in [false, true] {
        let (target, positions) = if quadratic_target {
            (
                Trace::quadratic(&b.structural_mesh, STRUCTURAL_ACOUSTIC_INTERFACE).unwrap(),
                H1Space::new(PolynomialDegree::P2)
                    .dof_coordinates(&b.structural_mesh)
                    .unwrap(),
            )
        } else {
            (
                Trace::from_mesh(&b.structural_mesh, STRUCTURAL_ACOUSTIC_INTERFACE).unwrap(),
                b.structural_mesh
                    .nodes
                    .iter()
                    .map(|p| [p.x, p.y, p.z])
                    .collect(),
            )
        };
        let pressure: Vec<_> = positions
            .iter()
            .map(|p| {
                C::new(3., -1.)
                    * if quadratic_target {
                        (p[0] / radius).powi(2)
                    } else {
                        p[0] / radius
                    }
            })
            .collect();
        let map = Mortar::new(source.clone(), target).unwrap();
        assert!(map.entries().iter().any(|e| e.2 < 0.));
        let q = map.velocity_load(&velocity).unwrap();
        let force = map.opposing_force(&pressure).unwrap();
        let fluid_work: C = pressure.iter().zip(&q).map(|(p, v)| p * v.conj()).sum();
        let solid_work: C = force.iter().zip(&velocity).map(|(f, v)| f * v.conj()).sum();
        let exact =
            C::new(1., -7.) * PI * radius.powi(2) / if quadratic_target { 12. } else { 15. };
        assert!((fluid_work - exact).norm() < 1e-16);
        assert!((solid_work - exact).norm() < 1e-16);
        assert!(q.iter().copied().sum::<C>().norm() < 1e-16);
        assert!(q.iter().map(|v| v.norm()).sum::<f64>() > 1e-4);
        assert!(
            map.face_average()
                .velocity_load(&velocity)
                .unwrap()
                .iter()
                .map(|v| v.norm())
                .sum::<f64>()
                < 1e-16
        );
        assert!(
            map.velocity_load(&vec![C::default(); a.structural_mesh.num_nodes()])
                .is_err()
        );
    }
}

#[test]
fn consistent_source_preserves_mass_force_moment_and_all_edge_constraints() {
    let model = model(6);
    let r = model.config.diaphragm_radius_m;
    let h = model.config.diaphragm_thickness_m;
    let densities = [1150., 8960., 2700., 900., 1150., 1100.];
    let mass: f64 = densities
        .iter()
        .enumerate()
        .map(|(i, rho)| {
            rho * PI * h * r * r * (((i + 1) as f64 / 6.).powi(2) - (i as f64 / 6.).powi(2))
        })
        .sum();
    for degree in [PolynomialDegree::P1, PolynomialDegree::P2] {
        let source = Source::new(&model, degree).unwrap();
        let m = source.mass();
        let actual: f64 = (0..m.nnz())
            .filter(|&i| m.rows[i] % 2 == 1 && m.cols[i] % 2 == 1)
            .map(|i| m.values[i])
            .sum();
        assert!((actual / mass - 1.).abs() < 1e-12);
        let motor = source.motor();
        assert!(motor.cols.iter().all(|&i| i % 2 == 1));
        let total: f64 = motor.values.iter().sum();
        assert!((total / model.magnetic_bias.distributed_bl_tm - 1.).abs() < 1e-12);
        if degree == PolynomialDegree::P2 {
            let moment: f64 = (0..motor.nnz())
                .map(|i| motor.values[i] * (source.coordinates()[motor.cols[i] / 2][0] / r).powi(2))
                .sum();
            assert!((moment / total - 5. / 72.).abs() < 1e-13);
        }
        for (i, p) in source.coordinates().iter().enumerate() {
            for component in 0..2 {
                let fixed =
                    (p[0] - r).abs() < r * 1e-10 || (component == 0 && p[0].abs() < r * 1e-10);
                assert_eq!(source.constraints().contains(&(2 * i + component)), fixed);
            }
        }
    }
}

#[test]
fn quadratic_coupled_original_equations_close_with_complex_voltage_scaling() {
    let model = model(6);
    let fluid = fluid(&model);
    for degree in [PolynomialDegree::P1, PolynomialDegree::P2] {
        let source = Source::new(&model, degree).unwrap();
        let distributed = if degree == PolynomialDegree::P1 {
            Motion::DistributedP1
        } else {
            Motion::DistributedP2
        };
        for motion in [distributed, Motion::FaceAverage] {
            for frequency in [100., 170.3125] {
                let system =
                    System::assemble_source(&source, &fluid, frequency, C::new(1., 0.), motion)
                        .unwrap();
                assert_eq!(system.solid_dofs(), 2 * source.coordinates().len());
                assert_eq!(system.front().source().degree(), degree.degree());
                let solved = system.solve().unwrap();
                let acoustic = system.acoustics(&fluid, &solved).unwrap();
                assert!(
                    solved.residuals.fluid < 1e-10
                        && solved.residuals.solid < 1e-10
                        && solved.residuals.electrical < 1e-10
                );
                assert!(solved.interface_work.complex_difference_w < 1e-12);
                assert!(
                    solved.power_residual_w.abs() < 1e-10 * solved.electrical_input_power_w.abs()
                );
                assert!(
                    (acoustic.weak_input_power_w - solved.acoustic_input_power_w).abs() < 1e-12
                );
                assert!(solved.solid_loss_w >= 0.);
                let gain = C::new(-0.3, 0.7);
                let scaled = System::assemble_source(&source, &fluid, frequency, gain, motion)
                    .unwrap()
                    .solve()
                    .unwrap();
                for (a, b) in solved
                    .displacement_rz_m
                    .iter()
                    .flatten()
                    .zip(scaled.displacement_rz_m.iter().flatten())
                {
                    assert!((*a * gain - *b).norm() < 1e-9 * a.norm().max(1e-12));
                }
                assert!((scaled.current_rms_a - gain * solved.current_rms_a).norm() < 1e-11);
            }
        }
        let wrong = if distributed == Motion::DistributedP1 {
            Motion::DistributedP2
        } else {
            Motion::DistributedP1
        };
        assert!(matches!(
            System::assemble_source(&source, &fluid, 100., C::new(1., 0.), wrong),
            Err(Error::Model)
        ));
    }
    assert!(System::assemble(&model, &fluid, 100., C::new(1., 0.), Motion::DistributedP2).is_err());
    assert!(Source::new(&model, PolynomialDegree::P3).is_err());
}

#[test]
fn quadratic_source_retains_frequency_dependent_moduli_and_refuses_extrapolation() {
    let mut config = AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: 6,
        structural_axial_cells: 2,
        acoustic_axial_cells: 2,
        ..Default::default()
    };
    config.region_moduli.push(RegionModulus {
        marker: DIAPHRAGM,
        spec: RegionModulusSpec::Tabulated {
            points: vec![(100., 2.4e9, 2.4e7), (200., 2.8e9, 3.0e7)],
        },
    });
    let model = AxisymmetricLinearModel::build(config).unwrap();
    let fluid = fluid(&model);
    let source = Source::new(&model, PolynomialDegree::P2).unwrap();
    let system =
        System::assemble_source(&source, &fluid, 150., C::new(1., 0.), Motion::DistributedP2)
            .unwrap();
    let solved = system.solve().unwrap();
    assert!(solved.solid_loss_w > 0.);
    assert!(
        System::assemble_source(&source, &fluid, 250., C::new(1., 0.), Motion::DistributedP2)
            .is_err()
    );
}

#[test]
fn consistent_source_refuses_unknown_materials_and_unsupported_geometry() {
    let mut unknown = model(6);
    unknown.structural_mesh.elements[0].marker = 999;
    assert!(Source::new(&unknown, PolynomialDegree::P2).is_err());
    let mut malformed = model(6);
    let first = malformed.structural_mesh.elements[0].nodes[0];
    malformed.structural_mesh.elements[0].nodes.push(first);
    assert!(Source::new(&malformed, PolynomialDegree::P2).is_err());
}
