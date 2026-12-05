//! Manufactured PEC cavity solution for the production H(curl) assembler.
//!
//! E = (0, 0, sin(pi x) sin(pi y)) has zero tangential trace on the
//! unit-cube boundary and satisfies curl curl E - E = (2 pi² - 1) E.

use std::f64::consts::PI;

use num_complex::Complex64;
use sonium_fem::assembly::assemble_bilinear_checked;
use sonium_fem::mesh::topology::MeshTopology;
use sonium_fem::mesh::{Mesh, Point, unit_cube_tetrahedra};
use sonium_fem::physics::electromagnetics::maxwell::MaxwellForm;
use sonium_fem::quadrature::QuadratureRule;
use sonium_fem::spaces::{FunctionSpace, HcurlSpace};

fn exact_field(point: Point) -> [f64; 3] {
    [0.0, 0.0, (PI * point.x).sin() * (PI * point.y).sin()]
}

fn physical_point(mesh: &Mesh, element: usize, xi: f64, eta: f64, zeta: f64) -> Point {
    let nodes = &mesh.elements[element].nodes;
    let vertices = [0, 1, 2, 3].map(|index| mesh.nodes[nodes[index]]);
    let barycentric = [1.0 - xi - eta - zeta, xi, eta, zeta];
    Point::new_3d(
        vertices
            .iter()
            .zip(barycentric)
            .map(|(node, weight)| node.x * weight)
            .sum(),
        vertices
            .iter()
            .zip(barycentric)
            .map(|(node, weight)| node.y * weight)
            .sum(),
        vertices
            .iter()
            .zip(barycentric)
            .map(|(node, weight)| node.z * weight)
            .sum(),
    )
}

fn on_pec_boundary(a: Point, b: Point) -> bool {
    [(a.x, b.x), (a.y, b.y), (a.z, b.z)]
        .into_iter()
        .any(|(first, second)| {
            (first.abs() < 1.0e-12 && second.abs() < 1.0e-12)
                || ((first - 1.0).abs() < 1.0e-12 && (second - 1.0).abs() < 1.0e-12)
        })
}

fn solve_dense(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    for column in 0..rhs.len() {
        let (pivot_row, pivot) = (column..rhs.len())
            .map(|row| (row, matrix[row][column].abs()))
            .max_by(|(_, lhs), (_, rhs)| lhs.total_cmp(rhs))
            .expect("nonempty elimination column");
        assert!(pivot > 1.0e-10, "singular cavity system at {column}");
        matrix.swap(column, pivot_row);
        rhs.swap(column, pivot_row);
        for row in column + 1..rhs.len() {
            let factor = matrix[row][column] / matrix[column][column];
            matrix[row][column] = 0.0;
            for entry in column + 1..rhs.len() {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    for row in (0..rhs.len()).rev() {
        let tail = (row + 1..rhs.len())
            .map(|column| matrix[row][column] * rhs[column])
            .sum::<f64>();
        rhs[row] = (rhs[row] - tail) / matrix[row][row];
    }
    rhs
}

fn cavity_l2_error(cells_per_axis: usize, reverse_half: bool) -> f64 {
    let mut mesh = unit_cube_tetrahedra(cells_per_axis);
    if reverse_half {
        for element in mesh.elements.iter_mut().step_by(2) {
            element.nodes.swap(0, 1);
        }
        // Local boundary-face indices belong to the old numbering. PEC
        // constraints below are recovered from physical edge coordinates.
        mesh.boundaries.clear();
        mesh.invalidate_caches();
    }
    let space = HcurlSpace::new();
    let maps = space.local_to_global_all(&mesh);
    let topology = MeshTopology::build(&mesh);
    let free = topology
        .edges
        .iter()
        .map(|&(a, b)| !on_pec_boundary(mesh.nodes[a], mesh.nodes[b]))
        .collect::<Vec<_>>();
    let mut free_index = vec![None; free.len()];
    let mut count = 0;
    for (index, is_free) in free.iter().enumerate() {
        if *is_free {
            free_index[index] = Some(count);
            count += 1;
        }
    }
    assert!(count > 0);

    let form = MaxwellForm::from_coefficients(1.0, Complex64::new(-1.0, 0.0));
    let assembled = assemble_bilinear_checked(&form, &space, &space, &mesh, 7).unwrap();
    let mut matrix = vec![vec![0.0; count]; count];
    for ((&row, &column), &value) in assembled
        .rows
        .iter()
        .zip(&assembled.cols)
        .zip(&assembled.values)
    {
        if let (Some(row), Some(column)) = (free_index[row], free_index[column]) {
            assert!(value.im.abs() < 1.0e-12);
            matrix[row][column] += value.re;
        }
    }

    let mut rhs = vec![0.0; count];
    for (element, local_map) in maps.iter().enumerate() {
        for quadrature in QuadratureRule::new(mesh.elements[element].element_type, 7).iter() {
            let tabulation = space.tabulate(
                &mesh,
                element,
                quadrature.xi(),
                quadrature.eta(),
                quadrature.zeta(),
            );
            let point = physical_point(
                &mesh,
                element,
                quadrature.xi(),
                quadrature.eta(),
                quadrature.zeta(),
            );
            let source_z = (2.0 * PI * PI - 1.0) * exact_field(point)[2];
            let weight = quadrature.weight * tabulation.det_j;
            for (local, &global) in local_map.iter().enumerate() {
                if let Some(index) = free_index[global] {
                    rhs[index] += weight * source_z * tabulation.vector_value(local, 2);
                }
            }
        }
    }
    let solution = solve_dense(matrix, rhs);

    let mut error_squared = 0.0;
    let mut exact_squared = 0.0;
    for (element, local_map) in maps.iter().enumerate() {
        for quadrature in QuadratureRule::new(mesh.elements[element].element_type, 7).iter() {
            let tabulation = space.tabulate(
                &mesh,
                element,
                quadrature.xi(),
                quadrature.eta(),
                quadrature.zeta(),
            );
            let point = physical_point(
                &mesh,
                element,
                quadrature.xi(),
                quadrature.eta(),
                quadrature.zeta(),
            );
            let exact = exact_field(point);
            let mut numerical = [0.0; 3];
            for (local, &global) in local_map.iter().enumerate() {
                if let Some(index) = free_index[global] {
                    for (component, value) in numerical.iter_mut().enumerate() {
                        *value += solution[index] * tabulation.vector_value(local, component);
                    }
                }
            }
            let weight = quadrature.weight * tabulation.det_j;
            error_squared += weight
                * numerical
                    .iter()
                    .zip(exact)
                    .map(|(actual, target)| (actual - target).powi(2))
                    .sum::<f64>();
            exact_squared += weight * exact.iter().map(|value| value * value).sum::<f64>();
        }
    }
    (error_squared / exact_squared).sqrt()
}

#[test]
fn maxwell_pec_cavity_manufactured_solution_converges_under_refinement() {
    let coarse = cavity_l2_error(2, false);
    let fine = cavity_l2_error(4, false);
    eprintln!("Maxwell cavity MMS relative L2: n=2 {coarse:.15e}, n=4 {fine:.15e}");
    // These values were reproduced by the pre-B1 assembly at 44e1531d,
    // using the per-element map API that existed at that commit. Keep a
    // small tolerance for floating-point order differences across hosts.
    assert!((coarse - 5.922_078_730_571_306e-1).abs() < 1.0e-8);
    assert!((fine - 3.145_088_211_022_908e-1).abs() < 1.0e-8);
    assert!(
        fine < 0.65 * coarse,
        "cavity MMS did not converge: {coarse:.3e} → {fine:.3e}"
    );
    assert!(fine < 0.35, "fine-mesh cavity MMS error {fine:.3e}");
}

#[test]
fn maxwell_cavity_matches_independent_mfem_field_on_three_meshes() {
    let references: serde_json::Value = serde_json::from_str(include_str!(
        "../../sonium-qa/mfem/mfem_maxwell_cavity.json"
    ))
    .unwrap();
    assert_eq!(references["mfem_version"], "4.5.2");
    let levels = references["levels"].as_array().unwrap();
    assert_eq!(levels.len(), 3);
    let mut previous = f64::INFINITY;
    for level in levels {
        let n = level["cells_per_axis"].as_u64().unwrap() as usize;
        let expected = level["relative_l2"].as_f64().unwrap();
        let forward = cavity_l2_error(n, false);
        let reversed = cavity_l2_error(n, true);
        println!(
            "PEC cavity n={n} MFEM={expected:.12e} Sonium={forward:.12e} reversed={reversed:.12e}"
        );
        // The independent load and error quadratures need not coincide.
        assert!((forward - expected).abs() < 2e-6);
        assert!((reversed - forward).abs() < 2e-6);
        assert!(forward < previous);
        previous = forward;
    }
}

#[test]
fn repeated_pec_cavity_modes_have_the_expected_mass_subspace() {
    use sonium_solvers::{CsrMatrix, FeastConfig, eigenvalue_count_in_interval, feast_generalized};

    let mut previous_subspace_error = f64::INFINITY;
    let mut coarsest_subspace_error = 0.0;
    let exact_lambda = 2.0 * PI * PI;
    for n in [2, 3, 4] {
        let mesh = unit_cube_tetrahedra(n);
        let space = HcurlSpace::new();
        let topology = MeshTopology::build(&mesh);
        let mut count = 0;
        let free: Vec<_> = topology
            .edges
            .iter()
            .map(|&(a, b)| {
                (!on_pec_boundary(mesh.nodes[a], mesh.nodes[b])).then(|| {
                    let local = count;
                    count += 1;
                    local
                })
            })
            .collect();
        let reduce = |form: MaxwellForm| {
            let assembled = assemble_bilinear_checked(&form, &space, &space, &mesh, 7).unwrap();
            let entries = assembled
                .rows
                .iter()
                .zip(&assembled.cols)
                .zip(&assembled.values)
                .filter_map(|((&row, &column), value)| Some((free[row]?, free[column]?, value.re)))
                .collect();
            CsrMatrix::from_triplets(count, count, entries)
        };
        let curl = reduce(MaxwellForm::from_coefficients(1.0, Complex64::ZERO));
        let mass = reduce(MaxwellForm::from_coefficients(
            0.0,
            Complex64::new(1.0, 0.0),
        ));
        // The PEC gradient kernel is at zero. The first nonzero cluster is
        // 2*pi^2, with multiplicity three, and the next is 3*pi^2.
        assert_eq!(
            eigenvalue_count_in_interval(&curl, &mass, 1e-6, 13.0).unwrap(),
            0
        );
        let cluster = feast_generalized(&curl, &mass, 13.0, 26.0, &FeastConfig::default())
            .expect("first PEC nonzero spectral cluster");
        assert!(cluster.converged, "{:?}", cluster.residual_norms);
        assert_eq!(cluster.eigenvalues.len(), 3);

        // Integrate the L2 inner products between the numerical modes and
        // the three analytic unit-norm modes. The overlaps are invariant
        // to phase and basis rotations within the repeated eigenspace.
        let mut overlaps = [[0.0; 3]; 3];
        for (element, map) in space.local_to_global_all(&mesh).iter().enumerate() {
            for quad in QuadratureRule::new(mesh.elements[element].element_type, 7).iter() {
                let point = physical_point(&mesh, element, quad.xi(), quad.eta(), quad.zeta());
                let basis = space.tabulate(&mesh, element, quad.xi(), quad.eta(), quad.zeta());
                let sines = [point.x, point.y, point.z].map(|coord| (PI * coord).sin());
                let exact_components = [
                    2.0 * sines[1] * sines[2],
                    2.0 * sines[0] * sines[2],
                    2.0 * sines[0] * sines[1],
                ];
                for (mode, row) in overlaps.iter_mut().enumerate() {
                    for (component, overlap) in row.iter_mut().enumerate() {
                        let numerical: f64 = map
                            .iter()
                            .enumerate()
                            .filter_map(|(local, &global)| {
                                Some(
                                    cluster.eigenvectors[(free[global]?, mode)]
                                        * basis.vector_value(local, component),
                                )
                            })
                            .sum();
                        *overlap +=
                            quad.weight * basis.det_j * exact_components[component] * numerical;
                    }
                }
            }
        }
        let sum_norms: f64 = overlaps.iter().flatten().map(|entry| entry * entry).sum();
        let error = (1.0 - sum_norms / 3.0).max(0.0).sqrt();
        println!(
            "PEC n={n} eigenvalues={:?} mass_subspace_error={error:e}",
            cluster.eigenvalues
        );
        let level_limit = match n {
            2 => 0.65,
            3 => 0.45,
            4 => 0.34,
            _ => unreachable!(),
        };
        assert!(
            error < previous_subspace_error && error < level_limit,
            "PEC n={n} subspace error {error:e} exceeded limit {level_limit} or failed to decrease from {previous_subspace_error:e}"
        );
        if n == 2 {
            coarsest_subspace_error = error;
        }
        if n == 4 {
            assert!(
                error < 0.55 * coarsest_subspace_error,
                "PEC subspace error did not converge at O(h): n=2 {coarsest_subspace_error:e} -> n=4 {error:e}"
            );
            for &lam in &cluster.eigenvalues {
                let rel = (lam - exact_lambda).abs() / exact_lambda;
                assert!(
                    rel < 0.05,
                    "PEC n=4 eigenvalue {lam} relative error {rel:e} exceeded 5%"
                );
            }
        }
        previous_subspace_error = error;
    }
}
