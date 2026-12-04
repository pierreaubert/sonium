#[allow(dead_code)]
#[path = "../../sonium-qa/tests/support/qa_contract.rs"]
mod support;
use std::fs;
use support::*;

#[test]
fn analytical_wave_references_emit_structured_reference_results() {
    for (name, case_id) in [
        ("wave_1d_reference.rs", "wave.1d-reference.v1"),
        (
            "wave_cylinder_2d_reference.rs",
            "wave.cylinder-2d-reference.v1",
        ),
    ] {
        let source = fs::read_to_string(case_source(name)).expect("read analytical wave QA source");
        assert!(
            source.contains("use sonium_qa_support::QaResult;"),
            "{name} must use the shared structured QA result"
        );
        assert!(
            source.contains(case_id),
            "{name} must emit its manifest-backed reference case ID"
        );
        assert!(
            source.contains("reference_only"),
            "{name} must identify its analytical-only scope"
        );
    }
}
