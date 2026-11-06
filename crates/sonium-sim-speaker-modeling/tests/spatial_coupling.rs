//! Independent polynomial mortar and original-equation checks of the spatial reference.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use sonium_sim_speaker_modeling::{
    axisymmetric_linear::{
        AxisymmetricLinearConfig, AxisymmetricLinearModel, STRUCTURAL_ACOUSTIC_INTERFACE,
    },
    resolved_acoustics::{ResolvedAcousticConfig, ResolvedAcousticModel},
    spatial_coupling::{
        Error, Motion, System,
        trace::{Mortar, Trace},
    },
};
use std::f64::consts::PI;

fn solid(cells: usize) -> AxisymmetricLinearModel {
    AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: cells,
        structural_axial_cells: 2,
        acoustic_axial_cells: 2,
        ..Default::default()
    })
    .unwrap()
}
fn trace(model: &AxisymmetricLinearModel) -> Trace {
    Trace::from_mesh(&model.structural_mesh, STRUCTURAL_ACOUSTIC_INTERFACE).unwrap()
}

#[test]
fn nonmatching_interface_retains_zero_volume_mode_and_exact_complex_work() {
    let source = solid(7);
    let target = solid(11);
    let map = Mortar::new(trace(&source), trace(&target)).unwrap();
    let r = source.config.diaphragm_radius_m;
    assert!((map.mapped_area_m2() - PI * r * r).abs() < 1e-16);
    let v = source
        .structural_mesh
        .nodes
        .iter()
        .map(|p| C::new(1., 2.) * (p.x / r - 2. / 3.))
        .collect::<Vec<_>>();
    let p = target
        .structural_mesh
        .nodes
        .iter()
        .map(|p| C::new(3., -1.) * p.x / r)
        .collect::<Vec<_>>();
    let q = map.velocity_load(&v).unwrap();
    let f = map.opposing_force(&p).unwrap();
    let acoustic: C = p.iter().zip(&q).map(|(p, q)| p * q.conj()).sum();
    let structural: C = f.iter().zip(&v).map(|(f, v)| f * v.conj()).sum();
    let analytic = C::new(1., -7.) * PI * r * r / 18.;
    assert!((acoustic - analytic).norm() < 1e-16);
    assert!((structural - analytic).norm() < 1e-16);
    assert!(q.iter().copied().sum::<C>().norm() < 1e-16);
    assert!(q.iter().map(|z| z.norm()).sum::<f64>() > 1e-4);
    let mean = map.face_average().velocity_load(&v).unwrap();
    assert!(mean.iter().map(|z| z.norm()).sum::<f64>() < 1e-16);
    assert!(map.velocity_load(&[]).is_err());
    assert!(
        map.opposing_force(&vec![C::new(f64::NAN, 0.); p.len()])
            .is_err()
    );
}

#[test]
fn geometry_refuses_gaps_curvature_duplicates_and_mismatched_extents() {
    let source = solid(7);
    let mut mesh = source.structural_mesh.clone();
    let selected = mesh
        .boundaries
        .iter()
        .position(|b| b.marker == STRUCTURAL_ACOUSTIC_INTERFACE)
        .unwrap();
    mesh.boundaries.push(mesh.boundaries[selected].clone());
    assert!(Trace::from_mesh(&mesh, STRUCTURAL_ACOUSTIC_INTERFACE).is_err());
    let mut mesh = source.structural_mesh.clone();
    let node = trace(&source).nodes()[2];
    mesh.nodes[node].y += 1e-5;
    assert!(Trace::from_mesh(&mesh, STRUCTURAL_ACOUSTIC_INTERFACE).is_err());
    let mut mesh = source.structural_mesh.clone();
    let interior = mesh
        .boundaries
        .iter()
        .enumerate()
        .filter(|(_, b)| b.marker == STRUCTURAL_ACOUSTIC_INTERFACE)
        .nth(1)
        .unwrap()
        .0;
    mesh.boundaries.remove(interior);
    assert!(Trace::from_mesh(&mesh, STRUCTURAL_ACOUSTIC_INTERFACE).is_err());
    let mut mesh = source.structural_mesh.clone();
    for node in &mut mesh.nodes {
        node.x *= 1.01;
    }
    assert!(
        Mortar::new(
            trace(&source),
            Trace::from_mesh(&mesh, STRUCTURAL_ACOUSTIC_INTERFACE).unwrap()
        )
        .is_err()
    );
}

#[test]
fn monolithic_original_blocks_close_and_complex_voltage_scales() {
    let source = solid(7);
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
    let fluid = ResolvedAcousticModel::build(config).unwrap();
    for motion in [Motion::DistributedP1, Motion::FaceAverage] {
        for frequency in [100., 250.] {
            let system =
                System::assemble(&source, &fluid, frequency, C::new(1., 0.), motion).unwrap();
            let solution = system.solve().unwrap();
            let acoustic = system.acoustics(&fluid, &solution).unwrap();
            assert!(solution.residuals.fluid < 1e-10);
            assert!(solution.residuals.solid < 1e-10);
            assert!(solution.residuals.electrical < 1e-10);
            assert!(solution.interface_work.complex_difference_w < 1e-13);
            assert!(
                solution.power_residual_w.abs() < 1e-10 * solution.electrical_input_power_w.abs()
            );
            assert!((acoustic.weak_input_power_w - solution.acoustic_input_power_w).abs() < 1e-12);
            let gain = C::new(-0.3, 0.7);
            let scaled = System::assemble(&source, &fluid, frequency, gain, motion)
                .unwrap()
                .solve()
                .unwrap();
            for (a, b) in solution.pressure_rms_pa.iter().zip(&scaled.pressure_rms_pa) {
                assert!((*a * gain - *b).norm() < 1e-9 * a.norm().max(1e-10));
            }
            assert!((scaled.current_rms_a - gain * solution.current_rms_a).norm() < 1e-12);
            assert!(
                (scaled.electrical_input_power_w
                    - gain.norm_sqr() * solution.electrical_input_power_w)
                    .abs()
                    < 1e-12
            );
            let mut changed_config = fluid.config.clone();
            changed_config.fluid.density *= 1.01;
            let changed = ResolvedAcousticModel::build(changed_config).unwrap();
            assert!(matches!(
                system.acoustics(&changed, &solution),
                Err(Error::Model)
            ));
        }
    }
    let zero = System::assemble(&source, &fluid, 100., C::default(), Motion::DistributedP1)
        .unwrap()
        .solve()
        .unwrap();
    assert!(zero.pressure_rms_pa.iter().all(|p| *p == C::default()));
    assert_eq!(zero.current_rms_a, C::default());
    assert_eq!(zero.power_residual_w, 0.);
}

#[test]
fn near_resonance_power_closes_on_the_native_quick_companion() {
    // The nested frequency campaign exposed a power-balance failure at this
    // inserted sample despite a sub-1e-15 original backward error.
    let source = AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 8,
        magnetic_axial_cells: 8,
        structural_radial_cells: 6,
        structural_axial_cells: 1,
        acoustic_axial_cells: 3,
        ..Default::default()
    })
    .unwrap();
    let mut config = ResolvedAcousticConfig {
        diaphragm_radius_m: source.config.diaphragm_radius_m,
        cells_per_physical_interval: 10,
        pml_cells: 36,
        radial_pml_thickness_m: 0.2,
        upper_pml_thickness_m: 0.2,
        lower_pml_thickness_m: 0.2,
        ..Default::default()
    };
    config.configure_pml_for_sweep(100., 1e-2).unwrap();
    let fluid = ResolvedAcousticModel::build(config).unwrap();
    for motion in [Motion::DistributedP1, Motion::FaceAverage] {
        let system = System::assemble(&source, &fluid, 175., C::new(1., 0.), motion).unwrap();
        let solution = system.solve().unwrap();
        assert!(solution.refinement_steps > 0 && solution.refinement_steps <= 4);
        assert!(solution.residuals.fluid < 1e-10);
        assert!(solution.residuals.solid < 1e-10);
        assert!(solution.residuals.electrical < 1e-10);
        assert!(
            solution.power_residual_w.abs()
                <= 1e-13 + 1e-10 * solution.electrical_input_power_w.abs()
        );
    }
}
