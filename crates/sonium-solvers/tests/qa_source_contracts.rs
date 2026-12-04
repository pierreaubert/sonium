#[allow(dead_code)]
#[path = "../../sonium-qa/tests/support/qa_contract.rs"]
mod support;
use std::fs;
use support::*;

#[test]
fn blr_sphere_validation_retains_complex_phase_and_area_weights() {
    let source = fs::read_to_string(case_source("blr_bem_sphere_scattering.rs"))
        .expect("read BLR BEM sphere validation");

    assert!(
        source.contains("rigid_sphere_surface_relative_l2_error"),
        "BLR sphere accuracy must compare the area-weighted complex surface field"
    );
    assert!(
        !source.contains("p_surface[i].norm() - p_ana"),
        "magnitude-only BLR/Mie comparison hides phase error"
    );
}

#[test]
fn optimization_qas_do_not_substitute_progress_for_convergence() {
    let filename = "solvers_optimization.rs";
    let source = fs::read_to_string(case_source(filename))
        .unwrap_or_else(|error| panic!("read {filename}: {error}"));
    let compact: String = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    assert!(
        !compact.contains("result.converged||"),
        "{filename}: a non-converged optimization cannot pass on a progress surrogate"
    );
}
