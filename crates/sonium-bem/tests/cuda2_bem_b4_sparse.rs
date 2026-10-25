//! Sparse near-field extraction preserves assembled and shared-DOF semantics.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::assembly::mlfmm::{
    MlfmmSystem, build_cluster_tree, build_mlfmm_system_stabilized_with_basis_checked,
};
use sonium_bem::core::assembly::nearfield_sparse::{
    prefer_sparse_near_field_csr, try_mlfmm_near_field_csr,
    try_mlfmm_near_field_csr_for_preconditioner, try_slfmm_near_field_csr,
    try_slfmm_near_field_csr_for_preconditioner,
};
use sonium_bem::core::assembly::slfmm::{NearFieldBlock, SlfmmSystem};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::{BasisOrder, BoundaryCondition, PhysicsParams};
use sonium_solvers::CsrMatrix;
use sonium_solvers::dense::DenseMatrix;

fn assert_equal(a: &CsrMatrix<Complex64>, b: &CsrMatrix<Complex64>) {
    assert_eq!(a.row_ptrs, b.row_ptrs);
    assert_eq!(a.col_indices, b.col_indices);
    for (a, b) in a.values.iter().zip(&b.values) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
    assert_eq!(a.values.len(), b.values.len());
}

#[test]
fn mlfmm_constant_and_continuous_linear_match_dense_extraction_bitwise() {
    for basis in [BasisOrder::Constant, BasisOrder::Linear] {
        let mut mesh = generate_icosphere_mesh(1.0, 0);
        for (index, element) in mesh.elements.iter_mut().enumerate() {
            element.dof_addresses = if basis == BasisOrder::Constant {
                vec![index]
            } else {
                element.connectivity.clone()
            };
            element.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::default()]);
        }
        let physics = PhysicsParams::new(343.0 / (4.0 * std::f64::consts::PI), 343.0, 1.21, false);
        let hierarchy = build_cluster_tree(&mesh.elements, 3, &physics);
        let system = build_mlfmm_system_stabilized_with_basis_checked(
            &mesh.elements,
            &mesh.nodes,
            hierarchy,
            &physics,
            basis,
            1.0,
            1.0,
        )
        .unwrap();
        for threshold in [0.0, 1e-15, 0.1] {
            let expected =
                CsrMatrix::from_dense(&system.try_extract_near_field_matrix().unwrap(), threshold);
            let actual = try_mlfmm_near_field_csr(&system, threshold).unwrap();
            assert_equal(&expected, &actual);
            assert_equal(
                &expected,
                &try_mlfmm_near_field_csr_for_preconditioner(&system, threshold).unwrap(),
            );
        }
    }
}

#[test]
fn legacy_block_maps_preserve_overlaps_and_changed_coefficients() {
    let matrix = DenseMatrix::from_row_major_vec(
        2,
        2,
        vec![
            Complex64::new(2.0, 0.1),
            Complex64::new(0.5, -0.3),
            Complex64::new(-0.2, 0.4),
            Complex64::new(3.0, -0.1),
        ],
    );
    let mut single = SlfmmSystem {
        near_matrix: vec![
            NearFieldBlock {
                source_cluster: 0,
                field_cluster: 1,
                coefficients: matrix.clone(),
            },
            NearFieldBlock {
                source_cluster: 0,
                field_cluster: 1,
                coefficients: matrix.clone(),
            },
        ],
        t_matrices: vec![],
        t_vector: vec![],
        d_matrices: vec![],
        s_matrices: vec![],
        rhs: vec![],
        num_dofs: 3,
        num_sphere_points: 0,
        num_expansion_terms: 0,
        num_clusters: 2,
        cluster_dof_indices: vec![vec![2, 0], vec![1, 1]],
    };
    for _ in 0..2 {
        let expected =
            CsrMatrix::from_dense(&single.try_extract_near_field_matrix().unwrap(), 1e-15);
        assert_equal(
            &expected,
            &try_slfmm_near_field_csr(&single, 1e-15).unwrap(),
        );
        single.near_matrix[0].coefficients[[0, 0]] *= Complex64::new(0.7, -0.2);
    }
    assert!(!prefer_sparse_near_field_csr(single.num_dofs, Some(8)));
    assert_equal(
        &CsrMatrix::from_dense(&single.try_extract_near_field_matrix().unwrap(), 1e-15),
        &try_slfmm_near_field_csr_for_preconditioner(&single, 1e-15).unwrap(),
    );
    let mut expanded = single.clone();
    expanded.num_dofs = 1024;
    assert!(prefer_sparse_near_field_csr(expanded.num_dofs, Some(8)));
    assert_equal(
        &CsrMatrix::from_dense(&expanded.try_extract_near_field_matrix().unwrap(), 1e-15),
        &try_slfmm_near_field_csr_for_preconditioner(&expanded, 1e-15).unwrap(),
    );
    let mut multi = MlfmmSystem::new(3, 0, vec![], vec![]);
    multi.leaf_dof_indices = single.cluster_dof_indices.clone();
    multi.near_matrix = single
        .near_matrix
        .into_iter()
        .map(|b| sonium_bem::core::assembly::mlfmm::NearFieldBlock {
            source_cluster: b.source_cluster,
            field_cluster: b.field_cluster,
            coefficients: b.coefficients,
        })
        .collect();
    let expected = CsrMatrix::from_dense(&multi.try_extract_near_field_matrix().unwrap(), 1e-15);
    assert_equal(&expected, &try_mlfmm_near_field_csr(&multi, 1e-15).unwrap());
    multi.near_matrix[0].field_cluster = 7;
    assert!(try_mlfmm_near_field_csr(&multi, 1e-15).is_err());
}
