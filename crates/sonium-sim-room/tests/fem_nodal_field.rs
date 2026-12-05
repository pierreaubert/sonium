//! Focused regression tests for retained physical-domain FEM nodal fields.

use sonium_sim_room::{
    fem_runner, scenarios, source_calibration::SOURCE_VOLUME_VELOCITY_REFERENCE,
    spatial_field::SpatialFieldReference,
};
use sonium_xem::{
    BoundaryConfig, Point3D, RectangularRoom, RoomGeometry, RoomSimulation, Source, SurfaceConfig,
};

#[test]
fn fem_nodal_field_matches_listener_interpolation() {
    let scenario = scenarios::scenario_by_name("small_stereo_2_0").unwrap();
    let mut simulation = scenario.simulation.clone();
    simulation.sources.truncate(1);
    simulation.listening_positions.truncate(1);
    simulation.frequencies.truncate(1);

    let (output, field, diagnostics) = fem_runner::run_fem_with_mesh_field_report(
        &simulation,
        &fem_runner::FemMeshConfig::default(),
    )
    .unwrap();
    output.validate_layout().unwrap();
    field.validate().unwrap();
    assert_eq!(field.source_names.len(), 1);
    assert_eq!(field.frequencies, simulation.frequencies);
    assert!(field.mesh.nodes.len() >= 4);
    assert!(diagnostics.max_residual.is_finite());

    let sampled = field
        .sample_p1(0, 0, &simulation.listening_positions)
        .unwrap();
    let listener_pressure = output.pressures[0][0][0];
    assert!((sampled[0] - listener_pressure).norm() <= 1.0e-10);
}

#[test]
fn fem_nodal_field_matches_free_field_reference_at_off_node_probes() {
    let source_position = Point3D::new(0.4, 0.35, 0.35);
    let probes = vec![
        Point3D::new(1.2, 1.1, 1.0),
        Point3D::new(1.0, 0.95, 0.9),
        Point3D::new(1.25, 0.6, 0.85),
    ];
    let mut simulation = RoomSimulation::new(
        RoomGeometry::Rectangular(RectangularRoom::new(1.6, 1.5, 1.4)),
        vec![Source::omnidirectional(source_position, 1.0)],
        probes.clone(),
    );
    let matched_wall = SurfaceConfig::Admittance {
        real: 1.0,
        imag: 0.0,
    };
    simulation.boundaries = BoundaryConfig {
        floor: matched_wall.clone(),
        ceiling: matched_wall.clone(),
        walls: matched_wall,
        front_wall: None,
        back_wall: None,
        left_wall: None,
        right_wall: None,
    };
    simulation.frequencies = vec![400.0];

    let (_, field, diagnostics) = fem_runner::run_fem_with_mesh_field_report(
        &simulation,
        &fem_runner::FemMeshConfig {
            elements_per_wavelength: 12.0,
            grading_factor: 1.0,
            fine_radius: 0.4,
            modal_damping_ratio: 0.0,
            source_model: fem_runner::FemSourceModel::PointLoad,
            ..fem_runner::FemMeshConfig::default()
        },
    )
    .unwrap();
    field.validate().unwrap();
    assert!(diagnostics.max_residual.is_finite());

    let sampled = field.sample_p1(0, 0, &probes).unwrap();
    let reference = SpatialFieldReference::monopole(
        source_position,
        probes,
        simulation.frequencies.clone(),
        simulation.speed_of_sound,
        SOURCE_VOLUME_VELOCITY_REFERENCE,
    )
    .unwrap();
    reference.validate_layout().unwrap();

    for (probe_index, (actual, expected_row)) in
        sampled.iter().zip(&reference.pressures).enumerate()
    {
        // The public spatial reference uses exp(+iωt) and stores the
        // propagation phase without the iω source factor.
        let expected_pressure = num_complex::Complex64::new(0.0, -1.0) * expected_row[0].conj();
        let expected = expected_pressure.norm();
        let ratio = actual.norm() / expected;
        let phase_error = (*actual / expected_pressure).arg().abs();
        assert!(
            phase_error < 0.5,
            "off-node probe {probe_index} phase error {phase_error:.4} rad"
        );
        assert!(
            (0.6..=1.7).contains(&ratio),
            "off-node FEM field must track the free-field reference: probe={probe_index}, ratio={ratio:.3}, actual={:.4e}, reference={expected:.4e}",
            actual.norm()
        );
    }
}

#[test]
fn raw_complex_pressure_resolves_a_near_floor_image() {
    use num_complex::Complex64;

    let source = Point3D::new(0.42, 0.52, 0.26);
    let image = Point3D::new(source.x, source.y, -source.z);
    let probes = vec![
        Point3D::new(0.67, 0.62, 0.074),
        Point3D::new(0.66, 0.62, 0.231),
        Point3D::new(0.85, 0.57, 0.139),
    ];
    let mut simulation = RoomSimulation::new(
        RoomGeometry::Rectangular(RectangularRoom::new(1.8, 1.65, 1.5)),
        vec![Source::omnidirectional(source, 1.0)],
        probes.clone(),
    );
    let matched = SurfaceConfig::Admittance {
        real: 1.0,
        imag: 0.0,
    };
    simulation.boundaries = BoundaryConfig {
        floor: SurfaceConfig::Rigid,
        ceiling: matched.clone(),
        walls: matched,
        front_wall: None,
        back_wall: None,
        left_wall: None,
        right_wall: None,
    };
    simulation.frequencies = vec![350.0, 430.0];
    let (output, field, diagnostics) = fem_runner::run_fem_with_mesh_field_report(
        &simulation,
        &fem_runner::FemMeshConfig {
            elements_per_wavelength: 10.0,
            modal_damping_ratio: 0.0,
            source_model: fem_runner::FemSourceModel::PointLoad,
            ..fem_runner::FemMeshConfig::default()
        },
    )
    .unwrap();
    output
        .require_solved("rigid-floor image reference")
        .unwrap();
    assert!(diagnostics.max_residual < 1e-5);
    for (freq_index, frequency) in simulation.frequencies.iter().copied().enumerate() {
        // exp(-iωt) convention and the point source -iωρQ δ. The rigid
        // floor gives an equal-sign image; other walls are approximately
        // matched at normal incidence and leave oblique reflections.
        let omega = 2.0 * std::f64::consts::PI * frequency;
        let green = |distance: f64| {
            Complex64::from_polar(
                1.0 / (4.0 * std::f64::consts::PI * distance),
                omega * distance / simulation.speed_of_sound,
            )
        };
        let strength = Complex64::new(
            0.0,
            -omega * sonium_xem::constants::AIR_DENSITY_20C * SOURCE_VOLUME_VELOCITY_REFERENCE,
        );
        let nodal_probes = field.sample_p1(0, freq_index, &probes).unwrap();
        for (probe_index, (&probe, actual)) in probes.iter().zip(nodal_probes).enumerate() {
            let direct = strength * green(source.distance_to(&probe));
            let expected = direct + strength * green(image.distance_to(&probe));
            assert_eq!(actual, output.pressures[0][probe_index][freq_index]);
            let image_error = (actual - expected).norm() / expected.norm();
            let direct_error = (actual - direct).norm() / expected.norm();
            let phase_error = (actual / expected).arg().abs();
            eprintln!(
                "{frequency} Hz probe={probe_index} image_error={image_error:.4} direct_error={direct_error:.4} phase_error_rad={phase_error:.4}"
            );
            assert!(image_error < 0.20);
            assert!(phase_error < 0.10);
            if probe_index == 0 {
                assert!(image_error < direct_error);
            }
        }
    }
}
