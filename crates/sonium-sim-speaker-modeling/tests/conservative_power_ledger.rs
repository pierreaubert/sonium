use sonium_sim_speaker_modeling::{PowerLedger, PowerLedgerTolerance};

pub fn check() -> Result<(f64, usize), String> {
    let ledger = PowerLedger::from_components(10.0, 2.0, 1.0, 0.5, 0.2, 0.3, 4.0, 2.0)
        .map_err(|error| format!("valid power ledger rejected: {error:?}"))?;
    let closure = ledger
        .close(PowerLedgerTolerance {
            absolute_w: 1.0e-12,
            relative: 1.0e-12,
        })
        .map_err(|error| format!("power ledger did not close: {error:?}"))?;

    let mut typed_rejections = 0;
    if PowerLedger::from_components(f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_err() {
        typed_rejections += 1;
    }
    Ok((closure.relative_residual, typed_rejections))
}

#[test]
fn regression() -> Result<(), String> {
    let (residual, rejected) = check()?;
    assert!(residual <= 1e-12);
    assert_eq!(rejected, 1);
    Ok(())
}
