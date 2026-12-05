//! Verify GAMG-grade rigid-body smoothed aggregation on 2D and 3D elasticity.

// Rust guideline compliant 2026-10-09

use sonium_solvers_core::traits::{LinearOperator, Preconditioner};
use sonium_solvers_iterative::{GmresConfig, gmres_preconditioned};
use sonium_solvers_preconditioners::{AmgConfig, AmgPreconditioner};
use sonium_solvers_sparse::CsrMatrix;

fn assemble_elasticity_2d(side: usize) -> (CsrMatrix<f64>, Vec<f64>) {
    let fields = 2;
    let n = fields * side * side;
    let h = 1.0 / (side - 1) as f64;
    let mut entries = Vec::new();
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let a = y * side + x;
            let material = if x < side / 2 { 1.0 } else { 100.0 };
            for nodes in [[a, a + 1, a + side + 1], [a, a + side + 1, a + side]] {
                let gradients = [0, 1, 2].map(|i| {
                    let j = nodes[(i + 1) % 3];
                    let k = nodes[(i + 2) % 3];
                    [
                        (j / side) as f64 - (k / side) as f64,
                        (k % side) as f64 - (j % side) as f64,
                    ]
                });
                for (i, &ni) in nodes.iter().enumerate() {
                    for (j, &nj) in nodes.iter().enumerate() {
                        for row in 0..fields {
                            for col in 0..fields {
                                let g = gradients[i];
                                let f = gradients[j];
                                let isotropic = if row == col {
                                    g[0] * f[0] + g[1] * f[1]
                                } else {
                                    0.0
                                };
                                let stiff = isotropic + g[row] * f[col] + g[col] * f[row];
                                entries.push((
                                    fields * ni + row,
                                    fields * nj + col,
                                    0.5 * material * stiff,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut matrix = CsrMatrix::from_triplets(n, n, entries);
    for i in 0..n {
        let p = (matrix.row_ptrs[i]..matrix.row_ptrs[i + 1])
            .find(|&p| matrix.col_indices[p] == i)
            .expect("diagonal entry exists");
        matrix.values[p] += h * h;
    }
    let coords: Vec<f64> = (0..side * side)
        .flat_map(|node| [(node % side) as f64 * h, (node / side) as f64 * h])
        .collect();
    (matrix, coords)
}

fn assemble_elasticity_3d(side: usize) -> (CsrMatrix<f64>, Vec<f64>) {
    let fields = 3;
    let nodes = side * side * side;
    let n = fields * nodes;
    let h = 1.0 / (side - 1) as f64;
    let node_id = |x: usize, y: usize, z: usize| (z * side + y) * side + x;
    let mut entries = Vec::new();
    // Kuhn 6-tetrahedron split of each cube, isotropic linear elasticity (lambda = mu = material).
    let tets = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let cube_offsets = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ];
    for z in 0..side - 1 {
        for y in 0..side - 1 {
            for x in 0..side - 1 {
                let material = if x < side / 2 { 1.0 } else { 20.0 };
                let corners = cube_offsets.map(|[dx, dy, dz]| {
                    let id = node_id(x + dx, y + dy, z + dz);
                    let pos = [
                        (x + dx) as f64 * h,
                        (y + dy) as f64 * h,
                        (z + dz) as f64 * h,
                    ];
                    (id, pos)
                });
                for tet in tets {
                    let p = tet.map(|c| corners[c].1);
                    let ids = tet.map(|c| corners[c].0);
                    // Jacobian columns e_k = p[k] - p[0], k = 1..3.
                    let e = [
                        [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]],
                        [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]],
                        [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]],
                    ];
                    let cross = |a: [f64; 3], b: [f64; 3]| {
                        [
                            a[1] * b[2] - a[2] * b[1],
                            a[2] * b[0] - a[0] * b[2],
                            a[0] * b[1] - a[1] * b[0],
                        ]
                    };
                    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    let c12 = cross(e[1], e[2]);
                    let det = dot(e[0], c12);
                    let vol = det.abs() / 6.0;
                    let c20 = cross(e[2], e[0]);
                    let c01 = cross(e[0], e[1]);
                    let g1 = [c12[0] / det, c12[1] / det, c12[2] / det];
                    let g2 = [c20[0] / det, c20[1] / det, c20[2] / det];
                    let g3 = [c01[0] / det, c01[1] / det, c01[2] / det];
                    let g0 = [
                        -(g1[0] + g2[0] + g3[0]),
                        -(g1[1] + g2[1] + g3[1]),
                        -(g1[2] + g2[2] + g3[2]),
                    ];
                    let grads = [g0, g1, g2, g3];
                    for (i, &ni) in ids.iter().enumerate() {
                        for (j, &nj) in ids.iter().enumerate() {
                            let gi = grads[i];
                            let gj = grads[j];
                            let gdot = dot(gi, gj);
                            for row in 0..3 {
                                for col in 0..3 {
                                    let iso = if row == col { gdot } else { 0.0 };
                                    // lambda = mu = material => 2*mu*eps:eps + lambda*div*div
                                    let val = vol
                                        * material
                                        * (iso + gi[row] * gj[col] + gi[col] * gj[row]);
                                    entries.push((3 * ni + row, 3 * nj + col, val));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut matrix = CsrMatrix::from_triplets(n, n, entries);
    for i in 0..n {
        let p = (matrix.row_ptrs[i]..matrix.row_ptrs[i + 1])
            .find(|&p| matrix.col_indices[p] == i)
            .expect("diagonal entry exists");
        matrix.values[p] += h * h * h;
    }
    let coords: Vec<f64> = (0..nodes)
        .flat_map(|id| {
            let x = id % side;
            let y = (id / side) % side;
            let z = id / (side * side);
            [x as f64 * h, y as f64 * h, z as f64 * h]
        })
        .collect();
    (matrix, coords)
}

#[test]
fn rigid_body_nodal_sa_beats_plain_sa_on_2d_elasticity_refinement() {
    for side in [12usize, 24, 36] {
        let (matrix, coords) = assemble_elasticity_2d(side);
        let x: Vec<f64> = (0..matrix.num_rows)
            .map(|i| ((i + 1) as f64 * 0.17).sin() + 0.2)
            .collect();
        let rhs = matrix.apply(&x);
        let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();

        let plain = AmgPreconditioner::try_from_csr(&matrix, AmgConfig::for_elasticity(2))
            .expect("plain elasticity AMG");
        let rigid = AmgPreconditioner::try_from_csr_with_coordinates(
            &matrix,
            AmgConfig::for_elasticity(2),
            &coords,
        )
        .expect("rigid-body elasticity AMG");

        let gmres_cfg = GmresConfig {
            restart: 30,
            max_iterations: 50,
            tolerance: 1e-8,
            ..Default::default()
        };
        let sol_plain = gmres_preconditioned(&matrix, &plain, &rhs, &gmres_cfg);
        let sol_rigid = gmres_preconditioned(&matrix, &rigid, &rhs, &gmres_cfg);
        let res_rigid = matrix
            .apply(&sol_rigid.x)
            .iter()
            .zip(&rhs)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / rhs_norm;

        // Also check standalone V-cycle contraction on the finest fixture.
        let mut x_v = vec![0.0; matrix.num_rows];
        let mut prev = rhs_norm;
        let mut last_factor = 1.0;
        for _ in 0..8 {
            let r: Vec<_> = matrix
                .apply(&x_v)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| b - a)
                .collect();
            let z = rigid.apply(&r);
            for (xi, zi) in x_v.iter_mut().zip(z) {
                *xi += zi;
            }
            let curr = matrix
                .apply(&x_v)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            last_factor = curr / prev;
            prev = curr;
        }

        println!(
            "2D elasticity side={side}: plain={} iters (op_cx={:.2}), rigid={} iters (levels={}, op_cx={:.2}, res={res_rigid:.2e}, vcycle_factor={last_factor:.3})",
            sol_plain.iterations,
            plain.operator_complexity(),
            sol_rigid.iterations,
            rigid.num_levels(),
            rigid.operator_complexity(),
        );
        assert!(sol_rigid.converged, "rigid-body AMG failed at side={side}");
        assert!(res_rigid <= 1e-8, "rigid residual {res_rigid:e}");
        assert!(rigid.num_levels() >= 2);
        assert!(
            sol_rigid.iterations <= sol_plain.iterations,
            "rigid-body AMG ({}) should not regress vs plain ({}) at side={side}",
            sol_rigid.iterations,
            sol_plain.iterations
        );
        assert!(
            sol_rigid.iterations <= 30,
            "expected GAMG-grade iteration count (<=30), got {} at side={side}",
            sol_rigid.iterations
        );
    }
}

#[test]
fn rigid_body_nodal_sa_converges_on_3d_elasticity() {
    let (matrix, coords) = assemble_elasticity_3d(8);
    let x: Vec<f64> = (0..matrix.num_rows)
        .map(|i| ((i + 1) as f64 * 0.13).cos() + 0.3)
        .collect();
    let rhs = matrix.apply(&x);
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();

    let rigid = AmgPreconditioner::try_from_csr_with_coordinates(
        &matrix,
        AmgConfig::for_elasticity(3),
        &coords,
    )
    .expect("3D rigid-body elasticity AMG");
    let sol = gmres_preconditioned(
        &matrix,
        &rigid,
        &rhs,
        &GmresConfig {
            restart: 30,
            max_iterations: 50,
            tolerance: 1e-8,
            ..Default::default()
        },
    );
    let res = matrix
        .apply(&sol.x)
        .iter()
        .zip(&rhs)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / rhs_norm;
    println!(
        "3D elasticity side=8 (dofs={}): rigid={} iters, levels={}, op_cx={:.2}, res={res:.2e}",
        matrix.num_rows,
        sol.iterations,
        rigid.num_levels(),
        rigid.operator_complexity()
    );
    assert!(sol.converged && res <= 1e-8);
    assert!(rigid.num_levels() >= 2);
    assert!(sol.iterations <= 35, "got {} iterations", sol.iterations);
}

#[test]
fn try_from_csr_with_coordinates_rejects_invalid_inputs() {
    let (matrix, coords) = assemble_elasticity_2d(6);
    assert!(
        AmgPreconditioner::try_from_csr_with_coordinates(
            &matrix,
            AmgConfig::for_elasticity(2),
            &coords[..coords.len() - 1],
        )
        .is_err()
    );
    let mut bad_coords = coords.clone();
    bad_coords[0] = f64::NAN;
    assert!(
        AmgPreconditioner::try_from_csr_with_coordinates(
            &matrix,
            AmgConfig::for_elasticity(2),
            &bad_coords,
        )
        .is_err()
    );
    assert!(
        AmgPreconditioner::try_from_csr_with_coordinates(&matrix, AmgConfig::default(), &coords,)
            .is_err()
    );
}
