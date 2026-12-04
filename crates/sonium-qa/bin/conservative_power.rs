//! Bounded W2-01 FEM/BEM/XEM boundary-contract evidence.
//!
//! The fixture is intentionally small: it exercises the production
//! conservative trace transfer (including its weighted adjoint) and the
//! product power ledger's passive closure/error paths. It is an integration
//! contract, not a claim that every coupled FEM/BEM scheduler or
//! preconditioner is release-complete.

#[path = "../../sonium-sim-speaker-modeling/tests/conservative_power_ledger.rs"]
mod ledger;
#[path = "../../sonium-bem/tests/conservative_power_transfer.rs"]
mod transfer;

use sonium_qa::QaResult;
use std::time::Instant;

const CASE_ID: &str = "coupling.conservative-power-contracts.v1";

#[derive(Debug)]
struct Metrics {
    transfer_constant_error: f64,
    weighted_adjoint_error: f64,
    power_relative_residual: f64,
    typed_rejections: usize,
    elapsed_ms: u64,
}

fn run() -> Result<Metrics, String> {
    let started = Instant::now();
    let (transfer_constant_error, weighted_adjoint_error, transfer_rejections) = transfer::check()?;
    let (power_relative_residual, ledger_rejections) = ledger::check()?;
    let typed_rejections = transfer_rejections + ledger_rejections;
    if typed_rejections != 2 {
        return Err("invalid coupling/power inputs were not rejected".into());
    }
    Ok(Metrics {
        transfer_constant_error,
        weighted_adjoint_error,
        power_relative_residual,
        typed_rejections,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

fn main() {
    match run() {
        Ok(metrics) => {
            let result = QaResult::passed(CASE_ID)
                .requested_backend("cpu")
                .actual_backend("cpu")
                .metric("transfer_constant_error", metrics.transfer_constant_error)
                .metric("weighted_adjoint_error", metrics.weighted_adjoint_error)
                .metric("power_relative_residual", metrics.power_relative_residual)
                .metric("typed_rejections", metrics.typed_rejections as f64)
                .maximum("transfer_constant_error", 1.0e-14)
                .maximum("weighted_adjoint_error", 1.0e-14)
                .maximum("power_relative_residual", 1.0e-12)
                .minimum("typed_rejections", 2.0)
                .input_checksum("analytic/deterministic-fixture:conservative-power-v1")
                .reference("constant preservation, weighted adjoint identity, analytic power accounting, typed invalid-input rejection")
                .reference_checksum("analytic/deterministic-fixture:conservative-power-v1")
                .dimension("two source trace cells to one target trace cell; scalar power ledger")
                .formulation("weighted conservative trace/adjoint and passive power closure contract")
                .tolerance("trace and power residuals <= 1e-12; two invalid inputs rejected")
                .seed("coupling-conservative-power-v1")
                .timing_ms("coupling_contracts", metrics.elapsed_ms)
                .elapsed_ms(metrics.elapsed_ms);
            println!(
                "QA_RESULT: {}",
                result
                    .to_json_line()
                    .expect("coupling result must serialize")
            );
            println!("SUCCESS");
        }
        Err(error) => {
            println!(
                "QA_RESULT: {}",
                QaResult::failed(CASE_ID, error)
                    .requested_backend("cpu")
                    .actual_backend("cpu")
                    .to_json_line()
                    .expect("coupling failure result must serialize")
            );
            println!("FAILED");
            std::process::exit(1);
        }
    }
}
