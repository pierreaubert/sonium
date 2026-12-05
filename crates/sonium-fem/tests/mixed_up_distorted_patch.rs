//! Manufactured displacement-pressure solution on distorted triangles.
//! With compliance c, u = (y² + c x², x²) and p = 2x give div u = c p.

use sonium_fem::assembly::assemble_mixed_full_checked;
use sonium_fem::basis::PolynomialDegree::{P1, P2};
use sonium_fem::mesh::unit_square_triangles;
use sonium_fem::physics::solid::mixed_up::{
    DeviatoricElasticityForm, MixedElasticMaterial, PressureComplianceForm, UpCouplingForm,
    UpCouplingTransposeForm,
};
use sonium_fem::quadrature::QuadratureRule;
use sonium_fem::spaces::{FunctionSpace, H1Space, VectorH1Space};
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::direct::lu_solve;

#[test]
fn distorted_mixed_patch_preserves_displacement_pressure_and_cell_balance() {
    let mfem: serde_json::Value = serde_json::from_str(include_str!(
        "../../sonium-qa/mfem/mfem_mixed_up_patch.json"
    ))
    .unwrap();
    assert_eq!(mfem["mfem_version"], "4.5.2");
    let mut reference = mfem["levels"].as_array().unwrap().iter();
    for n in [2, 3, 4] {
        let mut mesh = unit_square_triangles(n);
        for point in &mut mesh.nodes {
            let scale = point.x * (1.0 - point.x) * point.y * (1.0 - point.y);
            point.x += 1.1 * scale;
            point.y -= 0.8 * scale;
        }
        mesh.invalidate_caches();
        let displacement_space = VectorH1Space::new(P2, 2);
        let pressure_space = H1Space::new(P1);
        for poisson in [0.49, 0.499_999, 0.5] {
            let material = MixedElasticMaterial::from_young_poisson(3.0, poisson).unwrap();
            let c = material.compliance;
            let mixed = assemble_mixed_full_checked(
                &DeviatoricElasticityForm::new(material.mu),
                &UpCouplingForm,
                &UpCouplingTransposeForm,
                &PressureComplianceForm::new(c),
                &displacement_space,
                &pressure_space,
                &mesh,
                4,
            )
            .unwrap();
            let stiffness = mixed.to_monolithic().to_csr();
            let n_u = mixed.n_dofs_0;
            let n_total = n_u + mixed.n_dofs_1;
            let displacement_coordinates = displacement_space.dof_coordinates(&mesh).unwrap();
            let pressure_coordinates = pressure_space.dof_coordinates(&mesh).unwrap();
            let displacement = |dof: usize, [x, y, _]: [f64; 3]| {
                if dof.is_multiple_of(2) {
                    y * y + c * x * x
                } else {
                    x * x
                }
            };
            let mut prescribed = vec![None; n_total];
            for (dof, &[x, y, z]) in displacement_coordinates.iter().enumerate() {
                if x == 0.0 || y == 0.0 || x == 1.0 || y == 1.0 {
                    prescribed[dof] = Some(displacement(dof, [x, y, z]));
                }
            }
            if c == 0.0 {
                // The incompressible system has one global pressure gauge.
                let pin = pressure_coordinates
                    .iter()
                    .position(|p| p[0] == 0.0)
                    .unwrap();
                prescribed[n_u + pin] = Some(0.0);
            }
            let free: Vec<_> = (0..n_total)
                .filter(|dof| prescribed[*dof].is_none())
                .collect();
            let mut column_map = vec![None; n_total];
            for (index, &dof) in free.iter().enumerate() {
                column_map[dof] = Some(index);
            }

            // f = -mu*(laplacian(u) + grad(div(u))) - grad(p).
            let force = [-material.mu * (2.0 + 4.0 * c) - 2.0, -2.0 * material.mu];
            let maps = displacement_space.local_to_global_all(&mesh);
            let mut load = vec![0.0; n_total];
            for (element, map) in maps.iter().enumerate() {
                for quad in QuadratureRule::new(mesh.elements[element].element_type, 4).iter() {
                    let basis =
                        displacement_space.tabulate(&mesh, element, quad.xi(), quad.eta(), 0.0);
                    for (local, &dof) in map.iter().enumerate() {
                        load[dof] += quad.weight
                            * basis.det_j
                            * basis.vector_value(local, dof % 2)
                            * force[dof % 2];
                    }
                }
            }

            let mut matrix = DenseMatrix::from_elem(free.len(), free.len(), 0.0);
            let mut rhs = vec![0.0; free.len()];
            for (index, &row) in free.iter().enumerate() {
                rhs[index] = load[row];
                for entry in stiffness.row_ptrs[row]..stiffness.row_ptrs[row + 1] {
                    let column = stiffness.col_indices[entry];
                    let value = stiffness.values[entry];
                    if let Some(fixed) = prescribed[column] {
                        rhs[index] -= value * fixed;
                    } else {
                        matrix[(index, column_map[column].unwrap())] = value;
                    }
                }
            }
            let solved = lu_solve(&matrix, &rhs).expect("gauge-fixed mixed solve");
            let mut solution: Vec<_> = prescribed
                .into_iter()
                .map(|fixed| fixed.unwrap_or(0.0))
                .collect();
            for (&dof, value) in free.iter().zip(solved) {
                solution[dof] = value;
            }
            let displacement_error = displacement_coordinates
                .iter()
                .enumerate()
                .map(|(dof, &point)| (solution[dof] - displacement(dof, point)).abs())
                .fold(0.0, f64::max);
            let pressure_error = pressure_coordinates
                .iter()
                .enumerate()
                .map(|(dof, point)| (solution[n_u + dof] - 2.0 * point[0]).abs())
                .fold(0.0, f64::max);

            // P2 gradients and P1 pressure are linear within each triangle.
            // A reference-centroid evaluation equals their cell mean.
            let pressure_maps = pressure_space.local_to_global_all(&mesh);
            let mut balance_error = 0.0_f64;
            for (element, (velocity_map, pressure_map)) in
                maps.iter().zip(&pressure_maps).enumerate()
            {
                let u = displacement_space.tabulate(&mesh, element, 1.0 / 3.0, 1.0 / 3.0, 0.0);
                let p = pressure_space.tabulate(&mesh, element, 1.0 / 3.0, 1.0 / 3.0, 0.0);
                let divergence: f64 = velocity_map
                    .iter()
                    .enumerate()
                    .map(|(local, &dof)| solution[dof] * u.grad(local, dof % 2))
                    .sum();
                let pressure: f64 = pressure_map
                    .iter()
                    .enumerate()
                    .map(|(local, &dof)| solution[n_u + dof] * p.value(local))
                    .sum();
                balance_error = balance_error.max((divergence - c * pressure).abs());
            }
            println!(
                "mixed u-p n={n} poisson={poisson} displacement={displacement_error:e} pressure={pressure_error:e} cell_balance={balance_error:e}"
            );
            let row = reference.next().expect("one MFEM row per test case");
            assert_eq!(row["cells_per_axis"], n);
            assert_eq!(row["poisson"].as_f64(), Some(poisson));
            let check = |metric: &str, measured: f64, tolerance: f64| {
                let independent = row[metric].as_f64().unwrap();
                assert!(
                    measured < tolerance && independent < tolerance,
                    "n={n}, nu={poisson}: {metric} Sonium={measured:e}, MFEM={independent:e}"
                );
            };
            check("displacement_error", displacement_error, 1e-10);
            check("pressure_error", pressure_error, 1e-8);
            check("max_cell_balance", balance_error, 1e-9);
        }
    }
    assert!(reference.next().is_none());
}
