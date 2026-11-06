//! Original quadratic topology and field association survive checked VTU export.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use sonium_fem::mesh::{ElementType, Mesh, Point};
use sonium_sim_speaker_modeling::{
    conventions::StudyMetadata,
    field_export::{SpeakerFieldBundle, SpeakerFieldExporter},
};
use sonium_speaker_contract::studio_field::{CoordinateSystem, Frame, FrameRef, Mode};

fn mesh() -> Mesh {
    let mut m = Mesh::new(2);
    for p in [[0., 0.], [1., 0.], [0., 1.]] {
        m.add_node(Point::new_2d(p[0], p[1]));
    }
    m.add_element_with_marker(ElementType::Triangle, vec![0, 1, 2], 20);
    m.register_physical_group(2, 20, "analytical field fixture")
        .unwrap();
    m
}
fn coordinates() -> Vec<[f64; 3]> {
    vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0.5, 0., 0.],
        [0.5, 0.5, 0.],
        [0., 0.5, 0.],
    ]
}

#[test]
fn original_p2_nodes_fields_and_interior_peak_survive_vtu_writer_reader() {
    let mesh = mesh();
    let coordinates = coordinates();
    let cells = vec![vec![0, 1, 2, 3, 4, 5]];
    let mut fields = SpeakerFieldBundle::new();
    fields
        .add_point_complex_scalar(
            "acoustic_pressure",
            vec![
                C::new(0.875, 0.),
                C::new(0.375, 0.),
                C::new(0.375, 0.),
                C::new(0.875, 0.),
                C::new(0.875, 0.),
                C::new(0.875, 0.),
            ],
        )
        .unwrap();
    let mut metadata = StudyMetadata::new("analytical P2 field; no solve");
    metadata.frequency_hz = Some(100.);
    let directory = tempfile::tempdir().unwrap();
    let exporter = SpeakerFieldExporter::new(&mesh, metadata, &fields)
        .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
        .with_quadratic_interpolation(&coordinates, &cells);
    let snapshot = exporter
        .write_snapshot(directory.path().join("p2.vtu"))
        .unwrap();
    let frame = Frame::decode(
        FrameRef {
            name: "p2.vtu".into(),
            frequency_hz: Some(100.),
        },
        &std::fs::read(snapshot.vtu_path).unwrap(),
        &std::fs::read(snapshot.metadata_path).unwrap(),
    )
    .unwrap();
    assert_eq!(frame.positions, coordinates);
    assert_eq!(frame.cells, vec![vec![0, 1, 2, 3, 4, 5]]);
    assert_eq!(frame.regions, [20]);
    let field = frame
        .fields
        .iter()
        .position(|f| f.name == "acoustic_pressure")
        .unwrap();
    assert_eq!(frame.storage(field), "Float64");
    assert!(
        (frame
            .triangle_value(field, Mode::Real, None, 0., 0, [0.5, 0.25, 0.25])
            .unwrap()
            - 1.)
            .abs()
            < 1e-14
    );
    let manifest = exporter.manifest().interpolation.unwrap();
    assert_eq!(manifest.degree, 2);
    assert_eq!(manifest.geometry_nodes, 3);
    assert_eq!(manifest.interpolation_nodes, 6);
}

#[test]
fn quadratic_export_refuses_ownership_curved_geometry_and_corner_only_fields() {
    let mesh = mesh();
    let coordinates = coordinates();
    let fields = SpeakerFieldBundle::new();
    for cells in [
        vec![vec![0, 1, 2, 4, 3, 5]],
        vec![vec![1, 0, 2, 3, 4, 5]],
        vec![vec![0, 1, 2]],
    ] {
        assert!(
            SpeakerFieldExporter::new(&mesh, StudyMetadata::new("invalid"), &fields)
                .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
                .with_quadratic_interpolation(&coordinates, &cells)
                .validate()
                .is_err()
        );
    }
    let mut curved = coordinates.clone();
    curved[3][1] = 0.1;
    let cells = vec![vec![0, 1, 2, 3, 4, 5]];
    assert!(
        SpeakerFieldExporter::new(&mesh, StudyMetadata::new("curved"), &fields)
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
            .with_quadratic_interpolation(&curved, &cells)
            .validate()
            .is_err()
    );
    let mut corners = SpeakerFieldBundle::new();
    corners
        .add_point_real_scalar("partial", vec![0.; 3])
        .unwrap();
    assert!(
        SpeakerFieldExporter::new(&mesh, StudyMetadata::new("partial"), &corners)
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
            .with_quadratic_interpolation(&coordinates, &cells)
            .validate()
            .is_err()
    );
    assert!(
        SpeakerFieldExporter::new(&mesh, StudyMetadata::new("undeclared axis"), &fields)
            .with_quadratic_interpolation(&coordinates, &cells)
            .validate()
            .is_err()
    );
}

#[test]
fn legacy_linear_sidecars_keep_their_omitted_interpolation_semantics() {
    let mesh = mesh();
    let fields = SpeakerFieldBundle::new();
    let manifest =
        SpeakerFieldExporter::new(&mesh, StudyMetadata::new("legacy"), &fields).manifest();
    assert!(
        serde_json::to_value(manifest)
            .unwrap()
            .get("interpolation")
            .is_none()
    );
}
