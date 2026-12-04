use sonium_fem::assembly::assemble_boundary_mass_generic;
use sonium_fem::mesh::unit_cube_hexahedra;

#[test]
fn q1_boundary_face_integrates_all_four_shape_functions() {
    let mut mesh = unit_cube_hexahedra(1);
    mesh.boundaries.truncate(1);
    let face = mesh.boundaries[0].nodes.clone();
    for _ in 0..4 {
        mesh.boundaries[0].nodes.rotate_left(1);
        let mass = assemble_boundary_mass_generic(&mesh, mesh.boundaries[0].marker);
        assert_eq!(mass.nnz(), 16);
        let csr = mass.to_csr();
        for (i, &node) in face.iter().enumerate() {
            let row: Vec<_> = csr.row_entries(node).collect();
            for (j, &other) in face.iter().enumerate() {
                let expected = match i.abs_diff(j) {
                    0 => 4.0,
                    2 => 1.0,
                    _ => 2.0,
                } / 36.0;
                assert!(
                    (row.iter().find(|(col, _)| *col == other).unwrap().1 - expected).abs() < 1e-14
                );
            }
        }
    }
}

#[test]
fn warped_q1_face_uses_local_surface_jacobian() {
    let mut mesh = unit_cube_hexahedra(1);
    mesh.boundaries.truncate(1);
    let face = &mesh.boundaries[0];
    for (&id, [x, y, z]) in face.nodes.iter().zip([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.5],
        [0.0, 1.0, 0.0],
    ]) {
        mesh.nodes[id].x = x;
        mesh.nodes[id].y = y;
        mesh.nodes[id].z = z;
    }
    // Independent midpoint integration of dA for z = xy/2 on the unit square.
    let mut area = 0.0;
    for i in 0..512 {
        for j in 0..512 {
            let x = (i as f64 + 0.5) / 512.0;
            let y = (j as f64 + 0.5) / 512.0;
            area += (1.0 + 0.25 * (x * x + y * y)).sqrt() / 512.0_f64.powi(2);
        }
    }
    let mass = assemble_boundary_mass_generic(&mesh, face.marker);
    assert!((mass.values.iter().sum::<f64>() - area).abs() < 1e-7);
}
