//! Single-layer unknowns retain their representation in checked field APIs.

// Rust guideline compliant 2026-02-21
use super::*;

#[test]
fn checked_indirect_pressure_matches_single_layer_api_and_gradient_differences() {
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21)
        .expect("valid sphere")
        .with_boundary_condition(BoundaryConditionType::Soft);
    problem.mesh = generate_icosphere_mesh(0.2, 1);
    let points = [[0.31, 0.13, 0.27], [-0.21, 0.18, 0.34]];
    for linear in [false, true] {
        let solver = BemSolver::new();
        let solver = if linear {
            solver.with_continuous_linear()
        } else {
            solver
        };
        let solution = solver.solve(&problem).expect("admitted indirect solve");
        assert_eq!(
            solution.representation,
            BemSolutionRepresentation::IndirectSingleLayer
        );
        let checked = solution
            .evaluate_pressure_field_checked(&points)
            .expect("checked field");
        let legacy = solution.evaluate_pressure_field(&points);
        let gradients = solution
            .evaluate_pressure_gradient_field_checked(&points)
            .expect("checked gradient");
        for (i, point) in points.iter().enumerate() {
            assert!((checked[i].p_scattered - legacy[i].p_scattered).norm() < 1e-11);
            assert!((checked[i].p_total - solution.evaluate_pressure(point)).norm() < 1e-11);
            for axis in 0..3 {
                let step = 1e-6;
                let mut plus = *point;
                let mut minus = *point;
                plus[axis] += step;
                minus[axis] -= step;
                let derivative = (solution.evaluate_pressure(&plus)
                    - solution.evaluate_pressure(&minus))
                    / (2.0 * step);
                assert!(
                    (gradients[i][axis] - derivative).norm() < 2e-6 * derivative.norm().max(1.0)
                );
            }
        }
        // A fixed single-layer density defines the same potential regardless
        // of the domain tag; this checks representation, not a second solve.
        let mut interior_density = solution.clone();
        interior_density.physics = PhysicsParams::new(100.0, 343.0, 1.21, true);
        let interior_fields = interior_density
            .evaluate_pressure_field_checked(&points)
            .unwrap();
        let interior_gradients = interior_density
            .evaluate_pressure_gradient_field_checked(&points)
            .unwrap();
        for (i, field) in interior_fields.iter().enumerate() {
            assert!((field.p_total - checked[i].p_total).norm() < 1e-11);
            for axis in 0..3 {
                assert!((interior_gradients[i][axis] - gradients[i][axis]).norm() < 1e-10);
            }
        }
        let mut malformed = solution;
        malformed.surface_pressure[0] = Complex64::new(f64::NAN, 0.0);
        assert!(malformed.evaluate_pressure_field_checked(&points).is_err());
        assert!(
            malformed
                .evaluate_pressure_gradient_field_checked(&points)
                .is_err()
        );
    }
}
