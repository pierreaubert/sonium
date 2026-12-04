use num_complex::Complex64;
use sonium_bem::core::coupling::ConservativeTraceTransfer;

pub fn check() -> Result<(f64, f64, usize), String> {
    let transfer = ConservativeTraceTransfer::try_new(
        vec![vec![(0, 0.5), (1, 0.5)]],
        vec![1.0, 1.0],
        vec![2.0],
    )
    .map_err(|error| format!("valid conservative transfer rejected: {error:?}"))?;
    let source = [Complex64::new(2.0, -1.0), Complex64::new(2.0, -1.0)];
    let target = transfer
        .apply(&source)
        .map_err(|error| format!("trace transfer failed: {error:?}"))?;
    let transfer_constant_error = (target[0] - source[0]).norm();
    let weighted_adjoint_error = transfer
        .check_adjoint(
            &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 1.0)],
            &[Complex64::new(2.0, -1.0)],
        )
        .map_err(|error| format!("weighted adjoint check failed: {error:?}"))?;

    let mut typed_rejections = 0;
    if ConservativeTraceTransfer::try_new(vec![vec![(0, 1.0), (0, 0.0)]], vec![1.0], vec![1.0])
        .is_err()
    {
        typed_rejections += 1;
    }
    Ok((
        transfer_constant_error,
        weighted_adjoint_error,
        typed_rejections,
    ))
}

#[test]
fn regression() -> Result<(), String> {
    let (constant, adjoint, rejected) = check()?;
    assert!(constant <= 1e-14 && adjoint <= 1e-14);
    assert_eq!(rejected, 1);
    Ok(())
}
