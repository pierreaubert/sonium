use sonium_solvers::preconditioners::{
    BlockPreconditionerConfig, SaddlePointConfig, SaddlePointPreconditioner, SchurStrategy,
};
use sonium_solvers::{CsrMatrix, Preconditioner};
fn rejects_without_panic_output(operation: impl FnOnce() -> bool) -> bool {
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let rejected = operation();
    std::panic::set_hook(previous_hook);
    rejected
}

pub fn check() -> Result<(f64, f64), String> {
    let matrix = CsrMatrix::identity(4);
    let config = SaddlePointConfig {
        block1_size: 2,
        block1_config: BlockPreconditionerConfig::Diagonal,
        block2_config: BlockPreconditionerConfig::Diagonal,
        schur_strategy: SchurStrategy::Diagonal,
        upper_triangular: false,
    };
    let preconditioner = SaddlePointPreconditioner::try_from_matrix(&matrix, config)
        .map_err(|error| format!("checked saddle-point setup failed: {error}"))?;
    let rhs = [1.0_f64, -2.0, 3.0, -4.0];
    let result = preconditioner
        .try_apply(&rhs)
        .map_err(|error| format!("checked saddle-point application failed: {error}"))?;
    let preconditioner_identity_error = result
        .iter()
        .zip(rhs)
        .map(|(got, expected)| (got - expected).abs())
        .fold(0.0, f64::max);
    if preconditioner_identity_error > 1.0e-12 {
        return Err(format!(
            "saddle-point identity application error is {preconditioner_identity_error}"
        ));
    }

    let mut preconditioner_typed_rejections = 0.0;
    if rejects_without_panic_output(|| preconditioner.try_apply(&[1.0, 2.0]).is_err()) {
        preconditioner_typed_rejections += 1.0;
    }
    if preconditioner
        .try_apply(&[1.0, f64::NAN, 3.0, 4.0])
        .is_err()
    {
        preconditioner_typed_rejections += 1.0;
    }
    let non_square = CsrMatrix::try_from_raw_parts(2, 3, vec![0, 1, 2], vec![0, 1], vec![1.0, 1.0])
        .map_err(|error| format!("non-square fixture construction failed: {error}"))?;
    let invalid_config = SaddlePointConfig {
        block1_size: 1,
        block1_config: BlockPreconditionerConfig::Diagonal,
        block2_config: BlockPreconditionerConfig::Diagonal,
        schur_strategy: SchurStrategy::Diagonal,
        upper_triangular: false,
    };
    if SaddlePointPreconditioner::try_from_matrix(&non_square, invalid_config).is_err() {
        preconditioner_typed_rejections += 1.0;
    }
    if preconditioner_typed_rejections != 3.0 {
        return Err(format!(
            "expected three typed preconditioner rejections, got {preconditioner_typed_rejections}"
        ));
    }

    Ok((
        preconditioner_identity_error,
        preconditioner_typed_rejections,
    ))
}

#[test]
fn saddle_point_preconditioner_admission() -> Result<(), String> {
    let (error, rejected) = check()?;
    assert!(error <= 1e-12);
    assert_eq!(rejected, 3.0);
    Ok(())
}
