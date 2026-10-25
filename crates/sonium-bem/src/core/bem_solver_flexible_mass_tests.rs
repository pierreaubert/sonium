//! Flexible solver regression with a demonstrably nonlinear inner-CG action.

// Rust guideline compliant 2026-02-21
use super::*;

fn preconditioner() -> BemPrecondImpl {
    let mut mass = DenseMatrix::zeros(3, 3);
    for (i, value) in [1.0, 4.0, 9.0].into_iter().enumerate() {
        mass[(i, i)] = value;
    }
    BemPrecondImpl::DualMass(OwnedDualMass {
        mass: sonium_solvers::CsrMatrix::from_dense(&mass, 0.0),
        centroid_offset: 0,
        n_refined: 3,
        n_primal: 3,
        inner_cg_max_iter: 1,
        inner_cg_tol: 1e-8,
    })
}

#[test]
fn truncated_mass_cg_is_nonlinear_and_does_not_claim_an_exact_adjoint() {
    let precond = preconditioner();
    let c = |value| Complex64::new(value, 0.0);
    let a = precond.apply(&[c(1.0), c(0.0), c(0.0)]);
    let b = precond.apply(&[c(0.0), c(1.0), c(0.0)]);
    let sum = precond.apply(&[c(1.0), c(1.0), c(0.0)]);
    assert!((sum[0] - a[0] - b[0]).norm() > 0.1);
    assert_eq!(
        precond.hermitian_capability(),
        sonium_solvers::traits::AdjointCapability::Unsupported
    );
    assert_eq!(
        precond.transpose_capability(),
        sonium_solvers::traits::AdjointCapability::Unsupported
    );
}

#[test]
fn scalar_and_block_bem_dispatch_certify_with_variable_mass_preconditioning() {
    let precond = preconditioner();
    let c = |value| Complex64::new(value, 0.0);
    let matrix = DenseMatrix::from_fn(3, 3, |row, col| {
        c([[4.0, 2.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]][row][col])
    });
    let operator = DenseMatrixOperator(&matrix);
    let solver = BemSolver::new()
        .with_solver_method(SolverMethod::Gmres)
        .with_preconditioner(BemPreconditioner::SurfaceMassDualBarycentric)
        .with_tolerance(1e-10);
    let rhs = vec![vec![c(1.0), c(2.0), c(3.0)], vec![c(2.0), c(-1.0), c(0.5)]];
    let scalar = solver
        .run_gmres(&operator, &precond, &rhs[0], "variable-mass-test")
        .expect("flexible scalar solve");
    assert!(relative_operator_residual(&operator, &scalar, &rhs[0]).unwrap() < 1e-10);
    let block = solver
        .solve_compressed_many(&operator, &precond, &rhs, "variable-mass-block-test")
        .expect("flexible block solve");
    for (column, rhs) in rhs.iter().enumerate() {
        assert!(
            relative_operator_residual(&operator, &block.column_to_vec(column), rhs).unwrap()
                < 1e-10
        );
    }
}
