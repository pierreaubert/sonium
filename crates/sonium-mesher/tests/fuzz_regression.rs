//! Deterministic adversarial / fuzz-regression suite for `sonium-mesher`.
//!
//! Feeds degenerate, extreme, and malformed inputs (zero/negative extents,
//! tiny/huge scales, collinear/coplanar/duplicate point clouds, NaN/Inf
//! vertices, out-of-range indices, hostile partition options) to ensure
//! graceful typed errors or clean handling with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_mesher::convexhull::{ConvexHull3D, Vertex};
use sonium_mesher::mesh::quality::{
    aspect_quality, edge_length_histogram, element_measure_histogram, max_dihedral_angle,
    mean_ratio, mesh_quality_report, min_dihedral_angle, per_element_quality,
};
use sonium_mesher::mesh::tetrahedralize::{TetrahedralizeConfig, tetrahedralize_points_checked};
use sonium_mesher::mesh::validate::{
    try_check_orientation, try_find_duplicate_nodes, try_merge_duplicate_nodes,
};
use sonium_mesher::mesh::{
    Element, ElementType, Mesh, Point, StructuredGridError, try_annular_mesh_triangles,
    try_backward_facing_step_triangles, try_binary_mask_mesh_triangles, try_box_mesh_hexahedra,
    try_box_mesh_tetrahedra, try_box_mesh_tetrahedra_symmetric, try_circular_mesh_triangles,
    try_implicit_region_mesh_triangles, try_layered_spherical_shell_mesh_tetrahedra,
    try_rectangular_mesh_quads, try_rectangular_mesh_triangles,
    try_spherical_shell_mesh_tetrahedra,
};
use sonium_mesher::partition::{PartitionOptions, try_build_element_graph, try_partition_mesh};

const BAD_SCALARS: &[f64] = &[
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    0.0,
    -0.0,
    -1.0,
    -1e100,
    1e-300,
    1e300,
];

#[test]
fn fuzz_structured_generators_degenerate_and_reversed_extents() {
    // Zero-width and reversed extents must return DegenerateExtent, never emit
    // zero-measure or inverted meshes.
    for &(lo, hi) in &[(0.0, 0.0), (1.0, 1.0), (2.0, 1.0), (-1.0, -2.0)] {
        assert!(matches!(
            try_rectangular_mesh_triangles(lo, hi, 0.0, 1.0, 2, 2),
            Err(StructuredGridError::DegenerateExtent { axis: "x", .. })
        ));
        assert!(matches!(
            try_rectangular_mesh_triangles(0.0, 1.0, lo, hi, 2, 2),
            Err(StructuredGridError::DegenerateExtent { axis: "y", .. })
        ));
        assert!(matches!(
            try_rectangular_mesh_quads(lo, hi, 0.0, 1.0, 2, 2),
            Err(StructuredGridError::DegenerateExtent { axis: "x", .. })
        ));
        assert!(matches!(
            try_box_mesh_tetrahedra(lo, hi, 0.0, 1.0, 0.0, 1.0, 1, 1, 1),
            Err(StructuredGridError::DegenerateExtent { axis: "x", .. })
        ));
        assert!(matches!(
            try_box_mesh_tetrahedra(0.0, 1.0, 0.0, 1.0, lo, hi, 1, 1, 1),
            Err(StructuredGridError::DegenerateExtent { axis: "z", .. })
        ));
        assert!(matches!(
            try_box_mesh_tetrahedra_symmetric(lo, hi, 0.0, 1.0, 0.0, 1.0, 1, 1, 1),
            Err(StructuredGridError::DegenerateExtent { axis: "x", .. })
        ));
        assert!(matches!(
            try_box_mesh_hexahedra(0.0, 1.0, lo, hi, 0.0, 1.0, 1, 1, 1),
            Err(StructuredGridError::DegenerateExtent { axis: "y", .. })
        ));
    }

    // Hostile counts (0, usize::MAX) and non-finite extents must fail cleanly.
    for &bad in BAD_SCALARS {
        let _ = try_rectangular_mesh_triangles(bad, 1.0, 0.0, 1.0, 2, 2);
        let _ = try_rectangular_mesh_quads(0.0, bad, 0.0, 1.0, 2, 2);
        let _ = try_box_mesh_tetrahedra(0.0, 1.0, 0.0, 1.0, bad, 1.0, 1, 1, 1);
        let _ = try_box_mesh_hexahedra(0.0, 1.0, 0.0, 1.0, 0.0, bad, 1, 1, 1);
        let _ = try_circular_mesh_triangles(0.0, 0.0, bad, 8, 2);
        let _ = try_annular_mesh_triangles(0.0, 0.0, bad, 1.0, 8, 2);
        let _ = try_spherical_shell_mesh_tetrahedra(0.0, 0.0, 0.0, bad, 1.0, 0, 1);
        let _ = try_layered_spherical_shell_mesh_tetrahedra(0.0, 0.0, 0.0, &[bad, 1.0], 0, &[1]);
        let _ = try_implicit_region_mesh_triangles(bad, 1.0, 0.0, 1.0, 2, 2, 1, |_, _| true);
        let _ = try_backward_facing_step_triangles(bad, 1.0, 1.0, 1.0, 2, 2);
    }

    assert!(try_rectangular_mesh_triangles(0.0, 1.0, 0.0, 1.0, usize::MAX, 2).is_err());
    assert!(try_box_mesh_tetrahedra(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, usize::MAX, 1, 1).is_err());
    assert!(try_binary_mask_mesh_triangles(&[], 0.0, 1.0, 0.0, 1.0, 1).is_err());
    assert!(try_binary_mask_mesh_triangles(&[vec![true], vec![]], 0.0, 1.0, 0.0, 1.0, 1).is_err());
}

#[test]
fn fuzz_convex_hull_adversarial_clouds() {
    // Empty and < 4 points
    assert!(ConvexHull3D::build(&[]).is_err());
    assert!(ConvexHull3D::build(&[Vertex::new(0.0, 0.0, 0.0)]).is_err());
    assert!(
        ConvexHull3D::build(&[
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
        ])
        .is_err()
    );

    // Non-finite coordinates (NaN, +Inf, -Inf) must return Err, never panic or corrupt.
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cloud = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
            Vertex::new(0.0, 0.0, 1.0),
            Vertex::new(bad, 0.5, 0.5),
        ];
        assert!(
            ConvexHull3D::build(&cloud).is_err(),
            "ConvexHull3D must reject non-finite coordinate {bad}"
        );
    }

    // All identical / duplicate points
    let dup = vec![Vertex::new(3.0, -2.0, 7.0); 50];
    assert!(ConvexHull3D::build(&dup).is_err());

    // Collinear points
    let collinear: Vec<Vertex> = (0..30)
        .map(|i| {
            let t = i as f64 * 0.25;
            Vertex::new(t, 2.0 * t - 1.0, -0.5 * t + 3.0)
        })
        .collect();
    assert!(ConvexHull3D::build(&collinear).is_err());

    // Coplanar points
    let coplanar: Vec<Vertex> = (0..25)
        .map(|i| {
            let u = (i % 5) as f64;
            let v = (i / 5) as f64;
            Vertex::new(u, v, 0.3 * u - 0.7 * v + 1.0)
        })
        .collect();
    assert!(ConvexHull3D::build(&coplanar).is_err());

    // Tiny and huge valid scales must succeed with finite positive volume.
    for &s in &[1e-7, 1e-4, 1.0, 1e4, 1e7] {
        let tet = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(s, 0.0, 0.0),
            Vertex::new(0.0, s, 0.0),
            Vertex::new(0.0, 0.0, s),
        ];
        let hull = ConvexHull3D::build(&tet).unwrap_or_else(|e| panic!("scale {s} failed: {e}"));
        let expected_vol = s.powi(3) / 6.0;
        assert!(
            (hull.volume() - expected_vol).abs() < 1e-6 * expected_vol,
            "scale {s} volume mismatch: got {} expected {expected_vol}",
            hull.volume()
        );
    }
}

#[test]
fn fuzz_tetrahedralize_and_malformed_meshes() {
    let config = TetrahedralizeConfig::default();

    // Non-finite, collinear, coplanar, duplicate clouds
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let pts = vec![
            Point::new_3d(0.0, 0.0, 0.0),
            Point::new_3d(1.0, 0.0, 0.0),
            Point::new_3d(0.0, 1.0, 0.0),
            Point::new_3d(0.0, 0.0, bad),
        ];
        assert!(tetrahedralize_points_checked(&pts, &config).is_err());
    }

    let collinear: Vec<Point> = (0..12)
        .map(|i| Point::new_3d(i as f64, i as f64, i as f64))
        .collect();
    assert!(tetrahedralize_points_checked(&collinear, &config).is_err());

    // Malformed mesh with NaN nodes, out-of-range element indices, and zero-area elements:
    // quality functions must not panic, and checked APIs must return Err.
    let mut bad_mesh = Mesh::new(3);
    bad_mesh.add_node(Point::new_3d(f64::NAN, 0.0, 0.0));
    bad_mesh.add_node(Point::new_3d(f64::INFINITY, 0.0, 0.0));
    bad_mesh.add_node(Point::new_3d(0.0, 0.0, 0.0));
    bad_mesh.add_node(Point::new_3d(0.0, 0.0, 0.0));
    bad_mesh.elements.push(Element::new(
        ElementType::Tetrahedron,
        vec![0, 1, 2, 3],
        0,
    ));
    bad_mesh.elements.push(Element::new(
        ElementType::Tetrahedron,
        vec![0, 1, 2, 999],
        1,
    ));

    assert!(try_check_orientation(&bad_mesh).is_err());
    assert!(try_find_duplicate_nodes(&bad_mesh, 1e-6).is_err());
    assert!(try_merge_duplicate_nodes(&mut bad_mesh.clone(), 1e-6).is_err());
    assert!(try_build_element_graph(&bad_mesh).is_err());
    assert!(try_partition_mesh(&bad_mesh, &PartitionOptions::default()).is_err());

    // Quality helpers must not panic on malformed meshes.
    let _ = per_element_quality(&bad_mesh);
    let _ = mesh_quality_report(&bad_mesh, 0);
    let _ = mesh_quality_report(&bad_mesh, 10);
    let _ = edge_length_histogram(&bad_mesh, 0);
    let _ = element_measure_histogram(&bad_mesh, 0);
    for elem in &bad_mesh.elements {
        let _ = mean_ratio(&bad_mesh, elem);
        let _ = aspect_quality(&bad_mesh, elem);
        let _ = min_dihedral_angle(&bad_mesh, elem);
        let _ = max_dihedral_angle(&bad_mesh, elem);
    }

    // Hostile partition options on valid mesh
    let valid = try_rectangular_mesh_triangles(0.0, 1.0, 0.0, 1.0, 2, 2).expect("valid mesh");
    for &bad_imb in &[f64::NAN, f64::INFINITY, -1.0, 0.0, 0.99] {
        let opts = PartitionOptions {
            num_partitions: 2,
            imbalance: bad_imb,
            ..PartitionOptions::default()
        };
        assert!(try_partition_mesh(&valid, &opts).is_err());
    }
    let zero_part = PartitionOptions {
        num_partitions: 0,
        ..PartitionOptions::default()
    };
    assert!(try_partition_mesh(&valid, &zero_part).is_err());
}
