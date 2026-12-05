use num_complex::Complex64;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_sparse::spmv_plan::{SpmvPlan, SpmvPlanConfig, SpmvPlanPreference};
use sonium_solvers_sparse::{CsrMatrix, ValidatedCsr};

fn forced_bsr2_config() -> SpmvPlanConfig {
    SpmvPlanConfig {
        preference: SpmvPlanPreference::Bsr2,
        ..SpmvPlanConfig::default()
    }
}

#[test]
fn forced_bsr_preserves_duplicate_csr_entries() {
    // Duplicate CSR columns are valid sparse storage and must be summed.
    let matrix =
        CsrMatrix::from_raw_parts(2, 2, vec![0, 2, 3], vec![0, 0, 1], vec![1.0_f64, 2.0, 3.0]);
    let csr = matrix.try_apply(&[1.0, 1.0]).expect("CSR action");
    assert_eq!(csr, vec![3.0, 3.0]);
    let plan = SpmvPlan::try_from_csr(&matrix, forced_bsr2_config()).expect("BSR plan");
    assert_eq!(
        plan.format(),
        sonium_solvers_sparse::spmv_plan::SpmvPlanFormat::Bsr2
    );
    assert_eq!(plan.try_apply(&[1.0, 1.0]).expect("BSR action"), csr);
}

fn rectangular_complex_matrix() -> CsrMatrix<Complex64> {
    CsrMatrix::from_raw_parts(
        4,
        6,
        vec![0, 3, 5, 8, 10],
        vec![0, 2, 5, 1, 4, 0, 3, 5, 2, 4],
        vec![
            Complex64::new(1.0, 0.5),
            Complex64::new(-2.0, 1.0),
            Complex64::new(0.25, -0.75),
            Complex64::new(3.0, -1.0),
            Complex64::new(-0.5, 2.0),
            Complex64::new(0.75, 0.25),
            Complex64::new(2.0, -0.5),
            Complex64::new(-1.0, 1.5),
            Complex64::new(0.5, 0.0),
            Complex64::new(1.25, -0.25),
        ],
    )
}

#[test]
fn forced_bsr_rectangular_transpose_and_hermitian_have_csr_shapes() {
    let matrix = rectangular_complex_matrix();
    let plan = SpmvPlan::try_from_csr(&matrix, forced_bsr2_config()).expect("BSR plan");
    assert_eq!(plan.num_rows(), 4);
    assert_eq!(plan.num_cols(), 6);

    let rhs = vec![
        Complex64::new(0.5, -1.0),
        Complex64::new(1.0, 0.25),
        Complex64::new(-0.75, 0.5),
        Complex64::new(2.0, -0.5),
    ];
    let csr_transpose = matrix.try_apply_transpose(&rhs).expect("CSR transpose");
    let bsr_transpose = plan.try_apply_transpose(&rhs).expect("BSR transpose");
    assert_eq!(bsr_transpose.len(), 6);
    for (got, expected) in bsr_transpose.iter().zip(csr_transpose) {
        assert!((*got - expected).norm() < 1.0e-12);
    }

    let csr_hermitian = matrix.try_apply_hermitian(&rhs).expect("CSR Hermitian");
    let bsr_hermitian = plan.try_apply_hermitian(&rhs).expect("BSR Hermitian");
    assert_eq!(bsr_hermitian.len(), 6);
    for (got, expected) in bsr_hermitian.iter().zip(csr_hermitian) {
        assert!((*got - expected).norm() < 1.0e-12);
    }
}

#[test]
fn rectangular_complex_plan_matches_impulse_and_adjoint_oracles() {
    let matrix = rectangular_complex_matrix();
    let zero = Complex64::new(0.0, 0.0);
    let impulse = [zero, zero, Complex64::new(1.0, 0.0), zero];
    let expected = [
        Complex64::new(0.75, 0.25),
        zero,
        zero,
        Complex64::new(2.0, -0.5),
        zero,
        Complex64::new(-1.0, 1.5),
    ];
    let x = std::array::from_fn::<_, 6, _>(|i| Complex64::new(i as f64 - 2.0, 0.25));
    let y = std::array::from_fn::<_, 4, _>(|i| Complex64::new(-0.5, i as f64 + 0.75));
    let inner = |a: &[Complex64], b: &[Complex64]| -> Complex64 {
        a.iter().zip(b).map(|(a, b)| a.conj() * b).sum()
    };
    for preference in [
        SpmvPlanPreference::Csr,
        SpmvPlanPreference::CompactCsrU32,
        SpmvPlanPreference::Bsr2,
    ] {
        let plan = matrix.spmv_plan(SpmvPlanConfig {
            preference,
            prebake_transpose: true,
            prebake_hermitian: true,
            ..SpmvPlanConfig::default()
        });
        assert_eq!(
            plan.try_apply_transpose(&impulse).expect("transpose"),
            expected
        );
        assert_eq!(
            plan.try_apply_hermitian(&impulse).expect("adjoint"),
            expected.map(|entry| entry.conj()),
        );
        let ax = plan.try_apply(&x).expect("forward");
        let ahy = plan.try_apply_hermitian(&y).expect("adjoint");
        assert!((inner(&ax, &y) - inner(&x, &ahy)).norm() < 1.0e-12);
    }
}

#[test]
fn rectangular_csr_block_adjoint_agrees_with_individual_actions() {
    let matrix = rectangular_complex_matrix();
    let validated = ValidatedCsr::try_new(&matrix).expect("validated CSR");
    let rhs = DenseMatrix::from_fn(4, 3, |i, j| {
        Complex64::new(i as f64 - j as f64, (i + 3 * j) as f64)
    });
    for operator in [&matrix as &dyn LinearOperator<Complex64>, &validated] {
        let mut block = DenseMatrix::zeros(6, 3);
        operator
            .try_apply_hermitian_block(&rhs, &mut block)
            .expect("block adjoint");
        for j in 0..rhs.ncols() {
            let scalar = operator
                .try_apply_hermitian(&rhs.column_to_vec(j))
                .expect("scalar adjoint");
            for (actual, expected) in block.column_to_vec(j).into_iter().zip(scalar) {
                assert!((actual - expected).norm() < 1.0e-12);
            }
        }
    }
}

#[test]
fn rebuilding_a_plan_refreshes_all_actions_after_numeric_reassembly() {
    let mut matrix = rectangular_complex_matrix();
    let config = SpmvPlanConfig {
        preference: SpmvPlanPreference::CompactCsrU32,
        prebake_transpose: true,
        prebake_hermitian: true,
        ..SpmvPlanConfig::default()
    };
    let before = matrix.spmv_plan(config.clone());
    assert!(before.report().transpose_prebaked && before.report().hermitian_prebaked);
    let x = [Complex64::new(1.0, 0.0); 6];
    let y = [Complex64::new(1.0, 0.0); 4];
    let forward = before.try_apply(&x).expect("original forward");
    let transpose = before.try_apply_transpose(&y).expect("original transpose");
    let adjoint = before.try_apply_hermitian(&y).expect("original adjoint");

    // Change one existing coefficient at row 0, column 2, leaving the pattern intact.
    let delta = Complex64::new(0.5, -2.0);
    matrix.values[1] += delta;
    let after = matrix.spmv_plan(config);
    let mut new_forward = forward.clone();
    let mut new_transpose = transpose.clone();
    let mut new_adjoint = adjoint.clone();
    new_forward[0] += delta;
    new_transpose[2] += delta;
    new_adjoint[2] += delta.conj();
    assert_eq!(after.try_apply(&x).expect("new forward"), new_forward);
    assert_eq!(
        after.try_apply_transpose(&y).expect("new transpose"),
        new_transpose
    );
    assert_eq!(
        after.try_apply_hermitian(&y).expect("new adjoint"),
        new_adjoint
    );
    assert_eq!(before.try_apply(&x).expect("snapshot forward"), forward);
    assert_eq!(
        before.try_apply_transpose(&y).expect("snapshot transpose"),
        transpose
    );
    assert_eq!(
        before.try_apply_hermitian(&y).expect("snapshot adjoint"),
        adjoint
    );
}
