//! Direct solves must account for the complete represented SLFMM operator.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::core::assembly::slfmm::{DMatrixEntry, NearFieldBlock};

fn system() -> SlfmmSystem {
    let mut near = DenseMatrix::zeros(1, 1);
    near[(0, 0)] = Complex64::new(2.0, 0.0);
    SlfmmSystem {
        near_matrix: vec![NearFieldBlock {
            source_cluster: 0,
            field_cluster: 0,
            coefficients: near,
        }],
        t_matrices: vec![DenseMatrix::zeros(1, 1)],
        t_vector: vec![Complex64::default()],
        d_matrices: Vec::new(),
        s_matrices: vec![DenseMatrix::zeros(1, 1)],
        rhs: vec![Complex64::new(1.0, 0.0)],
        num_dofs: 1,
        num_sphere_points: 1,
        num_expansion_terms: 1,
        num_clusters: 1,
        cluster_dof_indices: vec![vec![0]],
    }
}

#[test]
fn all_near_direct_solve_remains_available() {
    // Direct is explicit: the Phase B2 default solver pairing is
    // Gmres + Auto, and this file pins the Direct contract.
    let result = BemSolver::new()
        .with_solver_method(SolverMethod::Direct)
        .solve_fmm_system(system(), &[Complex64::new(1.0, 0.0)])
        .expect("complete all-near solve");
    assert_eq!(result, [Complex64::new(0.5, 0.0)]);
}

#[test]
fn direct_solve_rejects_far_actions_instead_of_certifying_the_near_matrix() {
    let mut system = system();
    system.t_matrices[0][(0, 0)] = Complex64::new(3.0, 0.0);
    system.s_matrices[0][(0, 0)] = Complex64::new(4.0, 0.0);
    system.d_matrices.push(DMatrixEntry {
        source_cluster: 0,
        field_cluster: 0,
        diagonal: vec![Complex64::new(5.0, 0.0)],
    });
    let error = BemSolver::new()
        .with_solver_method(SolverMethod::Direct)
        .solve_fmm_system(system, &[Complex64::new(1.0, 0.0)])
        .expect_err("a near-only inverse must not masquerade as a full solve");
    assert!(matches!(error, BemError::NotImplemented(_)));
}
