use num_complex::Complex64;
use sonium_solvers::{
    AssumptionProvenance, CsrMatrix, LinearSolveConfig, LinearSolverType, LinearSystemAssumption,
    SolverStatus, solve_complex, solve_real, solve_real_with_assumption,
};

#[test]
fn small_spd_result_records_independent_validation() {
    let matrix = CsrMatrix::identity(2);
    let config = LinearSolveConfig {
        solver: LinearSolverType::Cg,
        max_iterations: 4,
        tolerance: 1e-12,
        ..Default::default()
    };

    let result = solve_real(&matrix, &[1.0, 2.0], &config).expect("identity CG solve");
    assert_eq!(result.assumption, LinearSystemAssumption::General);
    assert_eq!(
        result.assumption_provenance,
        AssumptionProvenance::IndependentlyValidated
    );
}

#[test]
fn complex_general_result_does_not_claim_spd_evidence() {
    let matrix = CsrMatrix::identity(2);
    let config = LinearSolveConfig {
        solver: LinearSolverType::Gmres,
        max_iterations: 4,
        tolerance: 1e-12,
        ..Default::default()
    };
    let rhs = [Complex64::new(1.0, 0.0), Complex64::new(2.0, -1.0)];

    let result = solve_complex(&matrix, &rhs, &config).expect("identity GMRES solve");
    assert_eq!(result.assumption, LinearSystemAssumption::General);
    assert_eq!(
        result.assumption_provenance,
        AssumptionProvenance::NotRequired
    );
}

fn embedded_block(rows: usize, coupling: f64) -> CsrMatrix<f64> {
    let mut entries: Vec<_> = (0..rows).map(|i| (i, i, 1.0)).collect();
    entries.extend([(0, 1, coupling), (1, 0, coupling)]);
    CsrMatrix::from_triplets(rows, rows, entries)
}

#[test]
fn spd_dispatch_cutoff_keeps_assumption_evidence_visible() {
    let config = LinearSolveConfig {
        solver: LinearSolverType::Cg,
        max_iterations: 8,
        tolerance: 1.0e-12,
        ..Default::default()
    };
    for rows in [1024, 1025] {
        let mut rhs = vec![0.0; rows];
        rhs[0] = 1.0;
        rhs[1] = 1.0;
        let declared = LinearSystemAssumption::PositiveDefinite;
        let certified = LinearSystemAssumption::PositiveDefiniteCertified;
        let spd = embedded_block(rows, 0.5);
        let result = solve_real_with_assumption(&spd, &rhs, &config, certified)
            .expect("positive-definite block should be admitted");
        assert_eq!(result.status, SolverStatus::Converged);
        let expected = if rows == 1024 {
            AssumptionProvenance::IndependentlyValidated
        } else {
            AssumptionProvenance::ScalableCertificate
        };
        assert_eq!(result.assumption_provenance, expected);

        for coupling in [1.0, 2.0] {
            let matrix = embedded_block(rows, coupling);
            assert!(solve_real_with_assumption(&matrix, &rhs, &config, certified).is_err());
            let attempted = solve_real_with_assumption(&matrix, &rhs, &config, declared);
            if rows == 1024 {
                assert!(attempted.is_err());
            } else {
                // This compatible RHS lies in a positive eigenspace, so even
                // the nullspace/indefinite matrices admit a CG iterate for it.
                let result = attempted.expect("large declared CG path");
                assert_eq!(
                    result.assumption_provenance,
                    AssumptionProvenance::CallerDeclared
                );
                assert_eq!(result.status, SolverStatus::Converged);
            }
            let fallback = LinearSolveConfig {
                solver: LinearSolverType::Gmres,
                ..config.clone()
            };
            let result = solve_real(&matrix, &rhs, &fallback).expect("general solver fallback");
            assert_eq!(result.status, SolverStatus::Converged);
            assert_eq!(
                result.assumption_provenance,
                AssumptionProvenance::NotRequired
            );
            let (a, b) = (result.x[0], result.x[1]);
            let squared_residual = (a + coupling * b - 1.0).powi(2)
                + (coupling * a + b - 1.0).powi(2)
                + result.x[2..].iter().map(|x| x * x).sum::<f64>();
            let residual = (squared_residual / 2.0).sqrt();
            assert!(residual <= fallback.tolerance);
            assert!((residual - result.residual).abs() <= 1.0e-14);
        }
    }
}
