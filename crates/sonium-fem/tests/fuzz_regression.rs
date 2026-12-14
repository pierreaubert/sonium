//! Deterministic adversarial fuzzing and boundary-hardening regression tests
//! for `sonium-fem`.
//!
//! Exercises degenerate, inverted, zero-volume, NaN, and Inf element
//! Jacobians; invalid quadrature orders; malformed/out-of-range/conflicting
//! boundary conditions; non-finite material parameters; and the `k = 0`
//! Helmholtz limit.

// Rust guideline compliant 2026-10-09

use std::collections::HashMap;

use num_complex::Complex64;
use sonium_fem::assembly::{
    PrebakedAssembler, TripletMatrix, assemble_bilinear, assemble_bilinear_checked,
    assemble_linear_checked,
};
use sonium_fem::basis::{
    Jacobian, PolynomialDegree, ShapeEvaluationError, evaluate_shape, try_evaluate_shape,
};
use sonium_fem::boundary::generic::{
    BoundaryConditionError, FemSystem, FemSystemError, try_apply_dirichlet_values,
    try_apply_dirichlet_values_complex, try_apply_homogeneous_dirichlet,
    try_apply_homogeneous_dirichlet_complex_dofs, try_apply_homogeneous_dirichlet_dofs,
    try_apply_neumann_complex, try_apply_neumann_real, try_apply_robin_complex,
};
use sonium_fem::forms::{LaplacianForm, MassForm, SourceForm};
use sonium_fem::mesh::{
    ElementType, unit_cube_hexahedra, unit_cube_tetrahedra, unit_square_quads,
    unit_square_triangles,
};
use sonium_fem::physics::acoustics::pressure::{
    AcousticsAssemblerExt, HelmholtzForm, build_acoustics_assembler,
};
use sonium_fem::physics::solid::elasticity::{IsotropicMaterial, ViscoelasticMaterial};
use sonium_fem::quadrature::{QuadratureRule, gauss_triangle_checked};
use sonium_fem::spaces::{FunctionSpace, H1Space, PiolaError};

/// Deterministic xorshift64* PRNG for reproducible adversarial fuzzing.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

#[test]
fn fuzz_degenerate_and_nonfinite_jacobians_rejected_cleanly() {
    let shape_tri = evaluate_shape(ElementType::Triangle, PolynomialDegree::P1, 0.25, 0.25, 0.0);
    let shape_tet = evaluate_shape(
        ElementType::Tetrahedron,
        PolynomialDegree::P1,
        0.25,
        0.25,
        0.25,
    );

    // Zero-area collinear triangle
    let collinear_tri = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert_eq!(
        Jacobian::try_from_2d(&shape_tri.gradients, 2, &collinear_tri).unwrap_err(),
        PiolaError::SingularJacobian
    );

    // Coincident vertices triangle
    let zero_tri = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]];
    assert_eq!(
        Jacobian::try_from_2d(&shape_tri.gradients, 2, &zero_tri).unwrap_err(),
        PiolaError::SingularJacobian
    );

    // NaN / Inf triangle coordinates
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_tri = [[0.0, 0.0], [bad, 0.0], [0.0, 1.0]];
        assert_eq!(
            Jacobian::try_from_2d(&shape_tri.gradients, 2, &bad_tri).unwrap_err(),
            PiolaError::NonFiniteJacobian
        );
    }

    // Coplanar tetrahedron (zero volume)
    let flat_tet = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
    ];
    assert_eq!(
        Jacobian::try_from_3d(&shape_tet.gradients, 3, &flat_tet).unwrap_err(),
        PiolaError::SingularJacobian
    );

    // NaN / Inf tetrahedron coordinates
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_tet = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, bad],
        ];
        assert_eq!(
            Jacobian::try_from_3d(&shape_tet.gradients, 3, &bad_tet).unwrap_err(),
            PiolaError::NonFiniteJacobian
        );
    }

    // Inverted (negative det) triangle & tet are supported and produce finite inverses
    let inverted_tri = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    let jac_inv_tri = Jacobian::try_from_2d(&shape_tri.gradients, 2, &inverted_tri)
        .expect("inverted triangle is non-singular");
    assert!(jac_inv_tri.det < 0.0);
    assert!(jac_inv_tri.inverse.iter().all(|v| v.is_finite()));

    let inverted_tet = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let jac_inv_tet = Jacobian::try_from_3d(&shape_tet.gradients, 3, &inverted_tet)
        .expect("inverted tet is non-singular");
    assert!(jac_inv_tet.det < 0.0);
    assert!(jac_inv_tet.inverse.iter().all(|v| v.is_finite()));

    // Fuzz random near-degenerate 2D and 3D simplices: never panic, either Ok(finite) or Err
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0001);
    for _ in 0..200 {
        let eps = 10.0_f64.powf(rng.range_f64(-18.0, -2.0));
        let tri = [
            [rng.range_f64(-1.0, 1.0), rng.range_f64(-1.0, 1.0)],
            [rng.range_f64(-1.0, 1.0), rng.range_f64(-1.0, 1.0)],
            [0.0, eps],
        ];
        if let Ok(j) = Jacobian::try_from_2d(&shape_tri.gradients, 2, &tri) {
            assert!(j.det.is_finite() && j.det != 0.0);
            assert!(j.inverse.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn fuzz_checked_assembly_rejects_collapsed_and_nonfinite_meshes() {
    let space = H1Space::new(PolynomialDegree::P1);
    let source = SourceForm::new(|_, _, _| 1.0);

    // 1. Collapsed triangle
    let mut tri_mesh = unit_square_triangles(1);
    let n0 = tri_mesh.elements[0].nodes[0];
    let n1 = tri_mesh.elements[0].nodes[1];
    let n2 = tri_mesh.elements[0].nodes[2];
    tri_mesh.nodes[n2].x = 0.5 * (tri_mesh.nodes[n0].x + tri_mesh.nodes[n1].x);
    tri_mesh.nodes[n2].y = 0.5 * (tri_mesh.nodes[n0].y + tri_mesh.nodes[n1].y);
    assert!(assemble_bilinear_checked(&LaplacianForm, &space, &space, &tri_mesh, 2).is_err());
    assert!(assemble_linear_checked(&source, &space, &tri_mesh, 2).is_err());

    // 2. NaN node in quad mesh
    let mut quad_mesh = unit_square_quads(1);
    quad_mesh.nodes[0].x = f64::NAN;
    assert!(assemble_bilinear_checked(&MassForm, &space, &space, &quad_mesh, 2).is_err());

    // 3. Inf node in tetrahedron mesh
    let mut tet_mesh = unit_cube_tetrahedra(1);
    tet_mesh.nodes[0].z = f64::INFINITY;
    assert!(assemble_bilinear_checked(&LaplacianForm, &space, &space, &tet_mesh, 2).is_err());

    // 4. Collapsed hexahedron (all z = 0)
    let mut hex_mesh = unit_cube_hexahedra(1);
    for node in &mut hex_mesh.nodes {
        node.z = 0.0;
    }
    assert!(assemble_bilinear_checked(&MassForm, &space, &space, &hex_mesh, 2).is_err());
}

#[test]
fn fuzz_shape_and_quadrature_edge_cases() {
    // Non-finite reference points rejected cleanly by try_evaluate_shape
    for elem in [
        ElementType::Triangle,
        ElementType::Quadrilateral,
        ElementType::Tetrahedron,
        ElementType::Hexahedron,
    ] {
        for deg in [PolynomialDegree::P1, PolynomialDegree::P2, PolynomialDegree::P3] {
            assert_eq!(
                try_evaluate_shape(elem, deg, f64::NAN, 0.0, 0.0).unwrap_err(),
                ShapeEvaluationError::NonFiniteReferencePoint
            );
            assert_eq!(
                try_evaluate_shape(elem, deg, 0.0, f64::INFINITY, 0.0).unwrap_err(),
                ShapeEvaluationError::NonFiniteReferencePoint
            );
            assert_eq!(
                try_evaluate_shape(elem, deg, 0.0, 0.0, f64::NEG_INFINITY).unwrap_err(),
                ShapeEvaluationError::NonFiniteReferencePoint
            );
        }
    }

    // Order 0 rejected cleanly by checked quadrature constructors
    assert!(gauss_triangle_checked(0).is_err());
    for elem in [
        ElementType::Triangle,
        ElementType::Quadrilateral,
        ElementType::Tetrahedron,
        ElementType::Hexahedron,
    ] {
        assert!(QuadratureRule::try_new(elem, 0).is_err());
        // Unchecked order 0 must not panic and must produce finite points/weights
        let fallback = QuadratureRule::new(elem, 0);
        assert!(!fallback.points.is_empty());
        assert!(
            fallback
                .points
                .iter()
                .all(|p| p.weight.is_finite() && p.coords.iter().all(|c| c.is_finite()))
        );
    }
}

#[test]
fn fuzz_boundary_conditions_adversarial_inputs() {
    let mesh = unit_square_triangles(2);
    let space = H1Space::new(PolynomialDegree::P1);
    let k_mat = assemble_bilinear(&LaplacianForm, &space, &space, &mesh, 2);
    let n = space.num_global_dofs(&mesh);

    // 1. Empty / nonexistent marker is a clean no-op
    let mut sys = FemSystem::try_new(k_mat.clone(), vec![0.0; n]).expect("valid system");
    try_apply_homogeneous_dirichlet(&mut sys, &mesh, &space, 9999).expect("empty marker ok");
    assert!(sys.dirichlet_dofs.is_empty());

    // 2. Out-of-range DOF index rejected cleanly without mutating system
    let mut sys_oob = FemSystem::try_new(k_mat.clone(), vec![1.0; n]).expect("valid system");
    let err = try_apply_homogeneous_dirichlet_dofs(&mut sys_oob, &[n, n + 5]).unwrap_err();
    assert!(matches!(err, BoundaryConditionError::DofOutOfBounds { .. }));
    assert!(sys_oob.dirichlet_dofs.is_empty());

    // 3. Duplicate DOFs in Dirichlet list produce single diagonal 1.0 (not 2.0)
    let mut sys_dup = FemSystem::try_new(k_mat.clone(), vec![1.0; n]).expect("valid system");
    try_apply_homogeneous_dirichlet_dofs(&mut sys_dup, &[0, 0, 0, 1, 1])
        .expect("duplicate DOFs coalesced");
    let csr = sys_dup.matrix.to_csr();
    for dof in [0usize, 1] {
        let diag: f64 = csr
            .row_entries(dof)
            .filter(|&(c, _)| c == dof)
            .map(|(_, v)| v)
            .sum();
        assert!((diag - 1.0).abs() < 1e-14, "DOF {dof} diag={diag}, expected 1.0");
    }

    // 4. Non-finite Dirichlet value rejected transactionally
    let mut sys_nan = FemSystem::try_new(k_mat.clone(), vec![0.0; n]).expect("valid system");
    let err = try_apply_dirichlet_values(&mut sys_nan, &mesh, &space, 1, &|_, _, _| f64::NAN, None)
        .unwrap_err();
    assert!(matches!(err, BoundaryConditionError::NonFiniteValue { .. }));
    assert!(sys_nan.dirichlet_dofs.is_empty());

    // 5. Non-finite complex Dirichlet value rejected transactionally
    let h_mat = assemble_bilinear(
        &HelmholtzForm::from_real(1.0),
        &space,
        &space,
        &mesh,
        2,
    );
    let mut csys =
        FemSystem::try_new(h_mat.clone(), vec![Complex64::new(0.0, 0.0); n]).expect("valid");
    let err = try_apply_dirichlet_values_complex(
        &mut csys,
        &mesh,
        &space,
        1,
        &|_, _, _| Complex64::new(0.0, f64::INFINITY),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, BoundaryConditionError::NonFiniteValue { .. }));
    assert!(csys.dirichlet_dofs.is_empty());

    // 6. Non-finite Neumann / Robin callback rejected transactionally
    let mut sys_neu = FemSystem::try_new(k_mat.clone(), vec![0.0; n]).expect("valid");
    assert!(matches!(
        try_apply_neumann_real(&mut sys_neu, &mesh, 1, &|_, _, _| f64::NEG_INFINITY).unwrap_err(),
        BoundaryConditionError::NonFiniteBoundaryValue { .. }
    ));
    assert!(sys_neu.rhs.iter().all(|&v| v == 0.0));

    let mut csys_neu =
        FemSystem::try_new(h_mat.clone(), vec![Complex64::new(0.0, 0.0); n]).expect("valid");
    assert!(matches!(
        try_apply_neumann_complex(&mut csys_neu, &mesh, 1, &|_, _, _| Complex64::new(
            f64::NAN,
            0.0
        ))
        .unwrap_err(),
        BoundaryConditionError::NonFiniteBoundaryValue { .. }
    ));

    let mut csys_rob =
        FemSystem::try_new(h_mat.clone(), vec![Complex64::new(0.0, 0.0); n]).expect("valid");
    assert!(matches!(
        try_apply_robin_complex(
            &mut csys_rob,
            &mesh,
            1,
            &|_, _, _| Complex64::new(f64::NAN, 0.0),
            &|_, _, _| Complex64::new(1.0, 0.0),
        )
        .unwrap_err(),
        BoundaryConditionError::NonFiniteBoundaryValue { .. }
    ));

    // 7. Dimension mismatch & invalid tolerances in FemSystem
    assert!(matches!(
        FemSystem::try_new(k_mat.clone(), vec![0.0; n + 1]),
        Err(FemSystemError::DimensionMismatch { .. })
    ));
    let valid_sys = FemSystem::try_new(k_mat, vec![0.0; n]).expect("valid");
    assert!(matches!(
        valid_sys.residual_report(&vec![0.0; n], -1.0, 1e-6).unwrap_err(),
        FemSystemError::InvalidTolerance
    ));
    assert!(matches!(
        valid_sys
            .residual_report(&vec![f64::NAN; n], 1e-6, 1e-6)
            .unwrap_err(),
        FemSystemError::NonFiniteResidual
    ));

    // 8. Complex homogeneous Dirichlet out-of-bounds rejected cleanly
    let mut csys_oob =
        FemSystem::try_new(h_mat, vec![Complex64::new(0.0, 0.0); n]).expect("valid");
    assert!(matches!(
        try_apply_homogeneous_dirichlet_complex_dofs(&mut csys_oob, &[n + 10]).unwrap_err(),
        BoundaryConditionError::DofOutOfBounds { .. }
    ));
}

#[test]
fn fuzz_prebaked_assembler_rejects_malformed_triplets() {
    let mut good = TripletMatrix::new(3, 3);
    good.push(0, 0, 1.0);
    good.push(1, 1, 1.0);
    good.push(2, 2, 1.0);

    // Non-square
    let non_square = TripletMatrix::<f64>::new(3, 4);
    assert!(PrebakedAssembler::try_from_triplets([good.clone(), non_square], &[]).is_err());

    // Out-of-bounds triplet
    let mut oob = TripletMatrix::new(3, 3);
    oob.push(0, 5, 1.0);
    assert!(PrebakedAssembler::try_from_triplets([good.clone(), oob], &[]).is_err());

    // Non-finite value
    let mut nan_mat = TripletMatrix::new(3, 3);
    nan_mat.push(1, 1, f64::NAN);
    assert!(PrebakedAssembler::try_from_triplets([good.clone(), nan_mat], &[]).is_err());

    // Duplicate boundary tag
    assert!(
        PrebakedAssembler::try_from_triplets(
            [good.clone(), good.clone()],
            &[(1, good.clone()), (1, good)]
        )
        .is_err()
    );
}

#[test]
fn fuzz_helmholtz_k0_limit_and_invalid_elastic_materials() {
    // k = 0 Helmholtz limit: must produce purely real finite Laplacian without NaN/Inf
    let mesh = unit_square_triangles(2);
    let assembler = build_acoustics_assembler(&mesh, PolynomialDegree::P1);
    let csr_k0 = assembler.assemble_helmholtz(Complex64::new(0.0, 0.0), &HashMap::new());
    assert!(csr_k0.values.iter().all(|v| v.re.is_finite() && v.im == 0.0));

    // Invalid material parameters panic cleanly (never silently produce Inf/NaN Lamé constants)
    for (e, nu) in [
        (0.0, 0.3),
        (-100.0, 0.3),
        (f64::NAN, 0.3),
        (f64::INFINITY, 0.3),
        (1e9, -1.0),
        (1e9, 0.5),
        (1e9, f64::NAN),
        (1e9, f64::INFINITY),
    ] {
        let res = std::panic::catch_unwind(|| IsotropicMaterial::new(e, nu));
        assert!(res.is_err(), "expected panic for E={e}, nu={nu}");
    }

    for eta in [-0.1, f64::NAN, f64::INFINITY] {
        let res = std::panic::catch_unwind(|| {
            ViscoelasticMaterial::new(IsotropicMaterial::steel(), eta)
        });
        assert!(res.is_err(), "expected panic for loss_factor={eta}");
    }
}
