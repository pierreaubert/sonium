//! Bounded W2-01 scheduler/preconditioner integration evidence.
//!
//! This case proves the checked hand-off between compute admission and a
//! saddle-point preconditioner on deterministic CPU fixtures. It is a bounded
//! contract case, not a claim that every device backend or saddle strategy is
//! release-complete.

#[path = "../../sonium-solvers/tests/saddle_point_admission_contract.rs"]
mod saddle;
#[path = "../../sonium-compute/tests/scheduler_admission_contract.rs"]
mod scheduler;
use sonium_qa::QaResult;
use std::time::Instant;

const CASE_ID: &str = "coupling.scheduler-preconditioner-contracts.v1";

#[derive(Debug)]
struct Metrics {
    scheduler_admission_checks: f64,
    backend_completion_checks: f64,
    scheduler_typed_rejections: f64,
    preconditioner_identity_error: f64,
    preconditioner_typed_rejections: f64,
    elapsed_ms: u64,
}

fn run() -> Result<Metrics, String> {
    let started = Instant::now();
    let scheduler_typed_rejections = scheduler::check()?;
    let (preconditioner_identity_error, preconditioner_typed_rejections) = saddle::check()?;
    Ok(Metrics {
        scheduler_admission_checks: 2.0,
        backend_completion_checks: 1.0,
        scheduler_typed_rejections,
        preconditioner_identity_error,
        preconditioner_typed_rejections,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

fn main() {
    let started = Instant::now();
    match run() {
        Ok(metrics) => {
            let result = QaResult::passed(CASE_ID)
                .requested_backend("cpu")
                .actual_backend("cpu")
                .metric("scheduler_admission_checks", metrics.scheduler_admission_checks)
                .metric("backend_completion_checks", metrics.backend_completion_checks)
                .metric("scheduler_typed_rejections", metrics.scheduler_typed_rejections)
                .metric(
                    "preconditioner_identity_error",
                    metrics.preconditioner_identity_error,
                )
                .metric(
                    "preconditioner_typed_rejections",
                    metrics.preconditioner_typed_rejections,
                )
                .minimum("scheduler_admission_checks", 2.0)
                .minimum("backend_completion_checks", 1.0)
                .minimum("scheduler_typed_rejections", 3.0)
                .maximum("preconditioner_identity_error", 1.0e-12)
                .minimum("preconditioner_typed_rejections", 3.0)
                .input_checksum("analytic/deterministic-fixture:scheduler-preconditioner-v1")
                .reference("scheduler quota/refund counters, CPU completion bridge, saddle-point identity application, typed rejection paths")
                .reference_checksum("analytic/deterministic-fixture:scheduler-preconditioner-v1")
                .dimension("one CPU device with 128-byte/one-slot budget; 4 DOF 2x2 saddle-point identity")
                .formulation("checked DeviceScheduler admission/completion and diagonal saddle-point preconditioner")
                .tolerance("exact counters and rejection counts; identity error <= 1e-12")
                .seed("coupling-scheduler-preconditioner-v1")
                .timing_ms("scheduler_preconditioner_contracts", metrics.elapsed_ms)
                .elapsed_ms(metrics.elapsed_ms);
            println!(
                "QA_RESULT: {}",
                result
                    .to_json_line()
                    .expect("scheduler/preconditioner result must serialize")
            );
            println!("SUCCESS");
        }
        Err(error) => {
            println!(
                "QA_RESULT: {}",
                QaResult::failed(CASE_ID, error)
                    .requested_backend("cpu")
                    .actual_backend("cpu")
                    .elapsed_ms(started.elapsed().as_millis() as u64)
                    .to_json_line()
                    .expect("scheduler/preconditioner failure result must serialize")
            );
            println!("FAILED");
            std::process::exit(1);
        }
    }
}
