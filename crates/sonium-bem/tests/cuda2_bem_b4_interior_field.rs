//! Interior Cauchy fields retain physical signs, gradients and adjoint maps.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::postprocess::pressure::{
    build_constant_field_operator, build_field_operator_checked, compute_scattered_field_checked,
    compute_scattered_field_gradient_checked, compute_single_layer_field,
    compute_total_field_checked, compute_total_field_gradient_checked,
    eval_constant_field_operator_columns,
};
use sonium_bem::core::types::{BasisOrder, Mesh, PhysicsParams};

struct Fixture {
    mesh: Mesh,
    physics: PhysicsParams,
    pressure: Vec<Complex64>,
    velocity: Vec<Complex64>,
    points: Vec<[f64; 3]>,
}

fn j0(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

fn j0_prime(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        -x / 3.0
    } else {
        (x * x.cos() - x.sin()) / (x * x)
    }
}

fn norm(values: &[Complex64]) -> f64 {
    values.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

fn relative(actual: &[Complex64], reference: &[Complex64]) -> f64 {
    norm(
        &actual
            .iter()
            .zip(reference)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm(reference).max(f64::MIN_POSITIVE)
}

fn fixture() -> Fixture {
    let mut mesh = generate_icosphere_mesh(1.0, 3);
    for (index, element) in mesh.elements.iter_mut().enumerate() {
        element.dof_addresses = vec![index];
    }
    let physics = PhysicsParams::new(343.0 / (4.0 * std::f64::consts::PI), 343.0, 1.21, true);
    let pressure = mesh
        .elements
        .iter()
        .map(|e| {
            let radius = e.center.iter().map(|x| x * x).sum::<f64>().sqrt();
            Complex64::new(j0(physics.wave_number * radius), 0.0)
        })
        .collect();
    let velocity = mesh
        .elements
        .iter()
        .map(|e| {
            let radius = e.center.iter().map(|x| x * x).sum::<f64>().sqrt();
            let projection = e
                .center
                .iter()
                .zip(e.normal)
                .map(|(x, n)| x * n)
                .sum::<f64>()
                / radius;
            Complex64::new(
                physics.wave_number * j0_prime(physics.wave_number * radius) * projection,
                0.0,
            ) / Complex64::new(0.0, physics.pressure_factor)
        })
        .collect();
    Fixture {
        mesh,
        physics,
        pressure,
        velocity,
        points: vec![[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.7]],
    }
}

fn values(f: &Fixture, points: &[[f64; 3]]) -> Vec<Complex64> {
    compute_scattered_field_checked(
        points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &f.pressure,
        Some(&f.velocity),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap()
}

#[test]
fn interior_radial_cauchy_field_and_gradient_match_independent_helmholtz_reference() {
    let f = fixture();
    let actual = values(&f, &f.points);
    let reference: Vec<_> = f
        .points
        .iter()
        .map(|p| {
            Complex64::new(
                j0(f.physics.wave_number * p.iter().map(|x| x * x).sum::<f64>().sqrt()),
                0.0,
            )
        })
        .collect();
    assert!(relative(&actual, &reference) < 1e-2);
    let gradient = compute_scattered_field_gradient_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &f.pressure,
        Some(&f.velocity),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    let reference_gradient: Vec<_> = f
        .points
        .iter()
        .flat_map(|p| {
            let radius = p.iter().map(|x| x * x).sum::<f64>().sqrt();
            p.iter().map(move |x| {
                Complex64::new(
                    if radius == 0.0 {
                        0.0
                    } else {
                        f.physics.wave_number * j0_prime(f.physics.wave_number * radius) * x
                            / radius
                    },
                    0.0,
                )
            })
        })
        .collect();
    let flat: Vec<_> = gradient.iter().flatten().copied().collect();
    let physical_gradient_error = relative(&flat, &reference_gradient);
    assert!(
        physical_gradient_error < 1e-2,
        "physical gradient error={physical_gradient_error}"
    );
    let mut differences = Vec::new();
    let step = 1e-5;
    for point in &f.points {
        for axis in 0..3 {
            let mut plus = *point;
            plus[axis] += step;
            let mut minus = *point;
            minus[axis] -= step;
            let result = values(&f, &[plus, minus]);
            differences.push((result[0] - result[1]) / (2.0 * step));
        }
    }
    let derivative_error = relative(&flat, &differences);
    assert!(
        derivative_error < 1e-6,
        "finite-difference error={derivative_error}"
    );
}

#[test]
fn interior_field_matrices_columns_and_hermitian_map_match_the_checked_action() {
    let mut f = fixture();
    for (index, pressure) in f.pressure.iter_mut().enumerate() {
        *pressure = Complex64::new((index as f64 * 0.37).sin(), (index as f64 * 0.23).cos());
    }
    let (matrix, affine) = build_field_operator_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        Some(&f.velocity),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    let (legacy, legacy_affine) = build_constant_field_operator(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        Some(&f.velocity),
        &f.physics,
    );
    assert!(relative(matrix.as_slice(), legacy.as_slice()) < 1e-12);
    assert!(relative(&affine, &legacy_affine) < 1e-12);
    let direct = values(&f, &f.points);
    let product = matrix.matvec(&f.pressure);
    let represented: Vec<_> = product.iter().zip(&affine).map(|(a, b)| a + b).collect();
    assert!(relative(&represented, &direct) < 1e-11);

    let dual: Vec<_> = (0..f.points.len())
        .map(|i| Complex64::new(0.4 + i as f64 * 0.3, -0.2 + i as f64 * 0.17))
        .collect();
    let adjoint: Vec<Complex64> = (0..f.pressure.len())
        .map(|column| {
            dual.iter()
                .enumerate()
                .map(|(row, u)| matrix[[row, column]].conj() * u)
                .sum()
        })
        .collect();
    let lhs: Complex64 = direct
        .iter()
        .zip(&affine)
        .zip(&dual)
        .map(|((value, q), u)| (value - q).conj() * u)
        .sum();
    let rhs: Complex64 = f
        .pressure
        .iter()
        .zip(&adjoint)
        .map(|(x, u)| x.conj() * u)
        .sum();
    assert!((lhs - rhs).norm() < 1e-11 * lhs.norm().max(rhs.norm()).max(1.0));

    let selected = [f.pressure.len() - 1, 2, 0];
    let (columns, column_affine) = eval_constant_field_operator_columns(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        Some(&f.velocity),
        &f.physics,
        &selected,
    );
    for (position, &column) in selected.iter().enumerate() {
        for row in 0..f.points.len() {
            assert!((columns[position][row] - matrix[[row, column]]).norm() < 1e-12);
        }
    }
    let mut selected_velocity = vec![Complex64::default(); f.velocity.len()];
    for &column in &selected {
        selected_velocity[column] = f.velocity[column];
    }
    let (_, expected_affine) = build_field_operator_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        Some(&selected_velocity),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    assert!(relative(&column_affine, &expected_affine) < 1e-12);
}

#[test]
fn single_layer_potential_and_its_gradient_are_independent_of_domain_normal_sign() {
    let f = fixture();
    let mut exterior = f.physics.clone();
    exterior.tau = 1.0;
    let density: Vec<_> = (0..f.pressure.len())
        .map(|i| Complex64::new(0.2 + (i as f64 * 0.17).sin(), (i as f64 * 0.29).cos()))
        .collect();
    let interior = compute_single_layer_field(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &density,
        &f.physics,
        BasisOrder::Constant,
    );
    let outside = compute_single_layer_field(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &density,
        &exterior,
        BasisOrder::Constant,
    );
    assert!(relative(&interior, &outside) < 1e-12);
    let zero_pressure = vec![Complex64::default(); density.len()];
    let equivalent: Vec<_> = density
        .iter()
        .map(|sigma| -sigma / Complex64::new(0.0, f.physics.pressure_factor * f.physics.tau))
        .collect();
    let gradient = compute_scattered_field_gradient_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &zero_pressure,
        Some(&equivalent),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    let mut differences = Vec::new();
    let step = 1e-5;
    for point in &f.points {
        for axis in 0..3 {
            let mut plus = *point;
            plus[axis] += step;
            let mut minus = *point;
            minus[axis] -= step;
            let result = compute_single_layer_field(
                &[plus, minus],
                &f.mesh.elements,
                &f.mesh.nodes,
                &density,
                &f.physics,
                BasisOrder::Constant,
            );
            differences.push((result[0] - result[1]) / (2.0 * step));
        }
    }
    assert!(
        relative(
            &gradient.iter().flatten().copied().collect::<Vec<_>>(),
            &differences
        ) < 1e-6
    );
}

#[test]
fn checked_domains_reject_invalid_tau_and_total_fields_keep_incident_addition_unscaled() {
    let f = fixture();
    for tau in [0.0, 2.0, f64::NAN] {
        let mut invalid = f.physics.clone();
        invalid.tau = tau;
        assert!(
            compute_scattered_field_checked(
                &f.points,
                &f.mesh.elements,
                &f.mesh.nodes,
                &f.pressure,
                Some(&f.velocity),
                &invalid,
                BasisOrder::Constant
            )
            .is_err()
        );
    }
    let incident = IncidentField::plane_wave([0.0, 0.0, 1.0], 0.3);
    let scattered = values(&f, &f.points);
    let incoming = incident.evaluate_pressure(&f.points, &f.physics);
    let total = compute_total_field_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &f.pressure,
        Some(&f.velocity),
        &incident,
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    for index in 0..f.points.len() {
        assert!((total[index].p_total - incoming[index] - scattered[index]).norm() < 1e-12);
    }
    let scattered_gradient = compute_scattered_field_gradient_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &f.pressure,
        Some(&f.velocity),
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    let incoming_gradient =
        incident.evaluate_pressure_point_position_derivative(&f.points, &f.physics);
    let total_gradient = compute_total_field_gradient_checked(
        &f.points,
        &f.mesh.elements,
        &f.mesh.nodes,
        &f.pressure,
        Some(&f.velocity),
        &incident,
        &f.physics,
        BasisOrder::Constant,
    )
    .unwrap();
    for index in 0..f.points.len() {
        for axis in 0..3 {
            assert!(
                (total_gradient[index][axis]
                    - incoming_gradient[index][axis]
                    - scattered_gradient[index][axis])
                    .norm()
                    < 1e-12
            );
        }
    }
}
