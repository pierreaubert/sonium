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
    let face_nodes = mesh.boundaries[0].nodes.clone();
    let marker = mesh.boundaries[0].marker;
    for (&id, [x, y, z]) in face_nodes.iter().zip([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.5],
        [0.0, 1.0, 0.0],
    ]) {
        mesh.nodes[id].x = x;
        mesh.nodes[id].y = y;
        mesh.nodes[id].z = z;
    }
    // Independent 512x512 midpoint integration of every bilinear face-mass entry
    // M_{ab} = \iint N_a(x,y) N_b(x,y) sqrt(1 + (x^2 + y^2)/4) dx dy on z = xy/2.
    let mut expected = [[0.0_f64; 4]; 4];
    let mut area = 0.0;
    let inv_n2 = 1.0 / 512.0_f64.powi(2);
    for i in 0..512 {
        let x = (i as f64 + 0.5) / 512.0;
        for j in 0..512 {
            let y = (j as f64 + 0.5) / 512.0;
            let jac = (1.0 + 0.25 * (x * x + y * y)).sqrt() * inv_n2;
            area += jac;
            let n = [(1.0 - x) * (1.0 - y), x * (1.0 - y), x * y, (1.0 - x) * y];
            for a in 0..4 {
                for b in 0..4 {
                    expected[a][b] += n[a] * n[b] * jac;
                }
            }
        }
    }
    // Verify all 16 matrix entries AND invariance under cyclic face-vertex rotation.
    for _ in 0..4 {
        let mass = assemble_boundary_mass_generic(&mesh, marker);
        assert_eq!(mass.nnz(), 16);
        assert!((mass.values.iter().sum::<f64>() - area).abs() < 1e-7);
        let csr = mass.to_csr();
        for (a, &na) in face_nodes.iter().enumerate() {
            let row: Vec<_> = csr.row_entries(na).collect();
            for (b, &nb) in face_nodes.iter().enumerate() {
                let got = row
                    .iter()
                    .find(|(col, _)| *col == nb)
                    .expect("warped Q1 face entry present")
                    .1;
                assert!(
                    (got - expected[a][b]).abs() < 1e-6,
                    "warped Q1 entry ({a},{b}): got {got:.10}, expected {:.10}",
                    expected[a][b]
                );
            }
        }
        mesh.boundaries[0].nodes.rotate_left(1);
    }
}

#[test]
fn q1_impedance_tube_receiver_phase_and_complex_reflection_converge() {
    use num_complex::Complex64 as C;
    use sonium_fem::{
        assembly::HelmholtzProblem,
        basis::PolynomialDegree,
        boundary::{DirichletBC, RobinBC, apply_dirichlet, apply_robin},
        mesh::generators::box_mesh_hexahedra,
        solver::{SolverConfig, SolverType, solve},
    };
    let k = 2.0;
    let phase = |x| C::from_polar(1., k * x);
    // exp(-iωt), Z/(ρc) = 2+i, L = 1 m. The section is 0.1 m wide.
    let z = C::new(2., 1.);
    let reflection = (z - 1.) / (z + 1.);
    let mut previous = [f64::INFINITY; 2];
    for n in [8, 16, 32] {
        let mut baseline: Option<(C, C)> = None;
        for rotation in [0, 1] {
            let mut mesh = box_mesh_hexahedra(0., 1., 0., 0.1, 0., 0.1, n, 1, 1);
            for face in &mut mesh.boundaries {
                face.marker = if face.nodes.iter().all(|&i| mesh.nodes[i].x == 0.) {
                    1
                } else if face.nodes.iter().all(|&i| mesh.nodes[i].x == 1.) {
                    2
                } else {
                    3
                };
                face.nodes.rotate_left(rotation);
            }
            let mut system =
                HelmholtzProblem::assemble(&mesh, PolynomialDegree::P1, C::from(k), |_, _, _| {
                    C::default()
                });
            apply_robin(
                &mut system,
                &mesh,
                &[RobinBC::new(
                    2,
                    move |_, _, _| -C::i() * k / z,
                    |_, _, _| C::default(),
                )],
                4,
            );
            apply_dirichlet(
                &mut system,
                &mesh,
                &[DirichletBC::new(1, |_, _, _| C::from(1.))],
            );
            let solution = solve(
                &system,
                &SolverConfig {
                    solver_type: SolverType::Direct,
                    ..Default::default()
                },
            )
            .unwrap();
            let at = |x| {
                solution.values[mesh
                    .nodes
                    .iter()
                    .position(|p| p.x == x && p.y == 0. && p.z == 0.)
                    .unwrap()]
            };
            let x1 = 0.25;
            let x2 = 0.75;
            let (p1, p2) = (at(x1), at(x2));
            let (e1, e2) = (phase(x1), phase(x2));
            let at_end = (p2 * e1 - p1 * e2) / (p1 / e2 - p2 / e1) / phase(2.);
            let expected_p2 = (e2 + reflection * phase(2. - x2)) / (1. + reflection * phase(2.));
            let errors = [(at_end - reflection).norm(), (p2 / expected_p2).arg().abs()];
            if let Some((r, p)) = baseline {
                assert!((at_end - r).norm() < 1e-10 && (p2 - p).norm() < 1e-10);
            } else {
                assert!(
                    errors
                        .iter()
                        .zip(previous)
                        .all(|(&current, old)| current < old * 0.31),
                    "{n}: {errors:?}, previous {previous:?}"
                );
                if n == 32 {
                    assert!(errors[0] < 0.002 && errors[1] < 0.001);
                }
                previous = errors;
                baseline = Some((at_end, p2));
            }
        }
    }
}

#[test]
fn variable_robin_load_on_a_q1_square_is_transactional() {
    use num_complex::Complex64 as C;
    use sonium_fem::{
        assembly::TripletMatrix,
        boundary::{BoundaryConditionError, FemSystem, try_apply_robin_complex},
    };
    let mut mesh = unit_cube_hexahedra(1);
    mesh.boundaries.truncate(1);
    let face = &mesh.boundaries[0];
    for (&id, [x, y]) in face
        .nodes
        .iter()
        .zip([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    {
        mesh.nodes[id].x = x;
        mesh.nodes[id].y = y;
        mesh.nodes[id].z = 0.;
    }
    let n = mesh.nodes.len();
    let mut system = FemSystem::new(TripletMatrix::new(n, n), vec![C::default(); n]);
    let source = |x, y, _| C::new(x, y);
    try_apply_robin_complex(
        &mut system,
        &mesh,
        face.marker,
        &|x, _, _| C::from(x),
        &source,
    )
    .unwrap();
    assert_eq!(system.matrix.nnz(), 16);
    for (&id, [x, y]) in face
        .nodes
        .iter()
        .zip([[1., 1.], [2., 1.], [2., 2.], [1., 2.]])
    {
        assert!((system.rhs[id] - C::new(x, y) / 12.).norm() < 1e-14);
    }
    assert!((system.matrix.values.iter().sum::<C>() - 0.5).norm() < 1e-14);
    let original = system.rhs.clone();
    let rejected = try_apply_robin_complex(
        &mut system,
        &mesh,
        face.marker,
        &|x, _, _| C::from(if x > 0.5 { f64::NAN } else { 1.0 }),
        &source,
    );
    assert!(matches!(
        rejected,
        Err(BoundaryConditionError::NonFiniteBoundaryValue { .. })
    ));
    assert_eq!(system.rhs, original);
    assert_eq!(system.matrix.nnz(), 16);
}
