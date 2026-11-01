//! Full-history parity gate for the original Python-driven tube.
//!
//! Both ultrafine external refinements and both independent native
//! time steps are required. Missing reference artifacts fail closed;
//! external health alone cannot pass. The `miniqa_python_tube`
//! example remains the admission/diagnostic companion.

// Rust guideline compliant 2026-02-21
#[path = "support/python_tube.rs"]
mod native;
use sonium_qa::{QaResult, QaStatus};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.python-tube.native-parity.v1";

fn main() -> ExitCode {
    let result = native::gate::run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(line) => println!("QA_RESULT: {line}"),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    println!("{}", if passed { "SUCCESS" } else { "FAILED" });
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
