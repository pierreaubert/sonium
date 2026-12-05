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

#[test]
fn archived_displacement_witness_matches_visualizer_after_refinement() {
    use sonium_speaker_contract::field_peak::{Policy, Verdict};
    use sonium_speaker_contract::field_peak_archive::{Archive, Case, Origin};
    use std::collections::BTreeMap;
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("mode.vtu");
    for refined in [false, true] {
        let corners = coordinates();
        let (faces, node_count) = if refined {
            (vec![[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]], 6)
        } else {
            (vec![[0, 1, 2]], 3)
        };
        let mut positions = corners[..node_count].to_vec();
        let mut mesh = Mesh::new(2);
        for p in &positions {
            mesh.add_node(Point::new_2d(p[0], p[1]));
        }
        mesh.register_physical_group(2, 20, "analytical mode")
            .unwrap();
        let mut mids = BTreeMap::new();
        let mut cells = Vec::new();
        for face in faces {
            mesh.add_element_with_marker(ElementType::Triangle, face.to_vec(), 20);
            let mut cell = face.to_vec();
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (face[i], face[j]);
                let id = *mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let midpoint =
                        std::array::from_fn(|d| (positions[a][d] + positions[b][d]) / 2.);
                    positions.push(midpoint);
                    positions.len() - 1
                });
                cell.push(id);
            }
            cells.push(cell);
        }
        // Shift and rescale the second field so serving a cached first witness fails.
        let (r, z, amplitude) = if refined {
            (0.125, 0.25, 0.002)
        } else {
            (0.25, 0.125, 0.001)
        };
        let axial: Vec<_> = positions
            .iter()
            .map(|p| {
                [
                    amplitude * (1. - (p[0] - r).powi(2) - (p[1] - z).powi(2)),
                    0.,
                ]
            })
            .collect();
        let mut fields = SpeakerFieldBundle::new();
        fields
            .add_point_complex_vector(
                "displacement",
                axial
                    .iter()
                    .map(|a| [C::default(), C::new(a[0], a[1]), C::default()])
                    .collect(),
            )
            .unwrap();
        let mut meta = StudyMetadata::new("analytical quadratic displacement");
        meta.frequency_hz = Some(100.);
        let snap = SpeakerFieldExporter::new(&mesh, meta, &fields)
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
            .with_quadratic_interpolation(&positions, &cells)
            .write_snapshot(&destination)
            .unwrap();
        let bytes = std::fs::read(snap.vtu_path).unwrap();
        let sidecar = std::fs::read(snap.metadata_path).unwrap();
        let reference = FrameRef {
            name: "mode.vtu".into(),
            frequency_hz: Some(100.),
        };
        let frame = Frame::decode(reference.clone(), &bytes, &sidecar).unwrap();
        let mut legacy: serde_json::Value = serde_json::from_slice(&sidecar).unwrap();
        legacy.as_object_mut().unwrap().remove("interpolation");
        assert!(Frame::decode(reference, &bytes, &serde_json::to_vec(&legacy).unwrap()).is_err());
        let archive = Archive {
            schema_version: 1,
            cases: vec![Case {
                label: "mode".into(),
                policy: Policy::default(),
                limit_m: amplitude,
                origin: Origin::Analytical {
                    description: "quadratic displacement in metres".into(),
                    degree: 2,
                    coordinates: positions,
                    cells,
                    axial_rms_m: axial,
                },
            }],
        };
        let report = Archive::decode(&serde_json::to_string(&archive).unwrap())
            .unwrap()
            .report()
            .unwrap();
        let analysis = &report[0];
        assert!(analysis.origin_label.contains("Analytical"));
        assert_eq!(analysis.verdict, Verdict::Exceeded);
        let expected = amplitude * std::f64::consts::SQRT_2;
        assert!(
            analysis.bounds.lower_peak_m <= expected + 1e-15
                && analysis.bounds.upper_peak_m >= expected - 1e-15
        );
        let witness = &analysis.bounds.witness;
        assert!(
            (witness.coordinates_m[0] - r).abs() < 1e-4
                && (witness.coordinates_m[1] - z).abs() < 1e-4
        );
        let field = frame
            .fields
            .iter()
            .position(|f| f.name == "displacement")
            .unwrap();
        assert_eq!(frame.fields[field].unit(), "m");
        let peak = frame
            .triangle_value(
                field,
                Mode::Phase,
                Some(1),
                0.,
                witness.cell,
                witness.barycentric,
            )
            .unwrap();
        assert!((peak - expected).abs() < 1e-12);
    }
}
