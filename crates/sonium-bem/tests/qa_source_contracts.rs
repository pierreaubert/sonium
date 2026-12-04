#[allow(dead_code)]
#[path = "../../sonium-qa/tests/support/qa_contract.rs"]
mod support;
use std::fs;
use support::*;

#[test]
fn bem_sota_gate_checks_compressed_action_against_dense_reference() {
    let source =
        fs::read_to_string(case_source("bem_sota_validation.rs")).expect("read BEM SOTA QA source");
    assert!(
        source.contains("build_hmatrix_stabilized"),
        "BEM SOTA validation must use the stabilized production H-matrix builder"
    );
    assert!(
        source.contains("require_operator_accuracy"),
        "BEM SOTA validation must compare compressed actions with an independent operator"
    );
    assert!(
        source.contains("dense_operator"),
        "BEM SOTA validation must retain a dense reference operator"
    );
    for backend in ["dense", "H-matrix", "SLFMM", "MLFMM"] {
        assert!(
            source.contains(&format!("\"{backend}\"")),
            "BEM SOTA validation must run the independent Mie power gate through {backend}"
        );
    }
    assert!(
        source.contains("all_backend_sphere_max_power_relative_error")
            && source.contains("all_backend_sphere_max_radiation_condition_relative_error")
            && source.contains("all_backend_sphere_max_residual"),
        "the structured release result must expose worst power, radiation-condition, and residual errors across backends"
    );
    for metric in [
        "dense_assembly_ms",
        "hmatrix_assembly_compression_ms",
        "slfmm_setup_ms",
        "mlfmm_setup_ms",
        "all_backend_max_krylov_ms",
        "all_backend_max_residual_check_ms",
        "all_backend_max_field_ms",
        "mlfmm_adjoint_ms",
        "hmatrix_memory_bytes",
    ] {
        assert!(
            source.contains(metric),
            "BEM SOTA validation must report {metric} separately"
        );
    }
}

#[test]
fn bem_convergence_compares_aligned_complex_surface_fields() {
    let source = fs::read_to_string(case_source("bem_convergence_test.rs"))
        .expect("read BEM convergence QA");

    assert!(
        source.contains("weighted_relative_l2_error"),
        "BEM convergence must use triangle-area-weighted complex L2 error"
    );
    assert!(
        source.contains("element.center") && source.contains("element.area"),
        "Mie values and weights must be evaluated at every BEM collocation element"
    );
    assert!(
        !source.contains("mie_avg") && !source.contains("avg_p"),
        "an all-element BEM magnitude average cannot be compared with a few Mie directions"
    );
    assert!(
        source.contains("final_error <= 0.01") && !source.contains("final_error <= 0.05"),
        "a refined low-ka BEM surface field must reach 1% complex error; a 5% endpoint hides formulation-sign regressions"
    );
}

#[test]
fn bem_mesh_refinement_cannot_average_empty_angular_bins() {
    let source = fs::read_to_string(case_source("bem_mesh_refinement.rs"))
        .expect("read BEM mesh-refinement QA");

    assert!(
        source.contains("weighted_relative_l2_error"),
        "mesh refinement must compare aligned complex fields over the whole surface"
    );
    for invalid_bin in ["front_p", "side_p", "back_p"] {
        assert!(
            !source.contains(invalid_bin),
            "angular-bin average `{invalid_bin}` can be empty and produce NaN"
        );
    }
}

#[test]
fn mie_validation_has_strict_weighted_accuracy_gates() {
    let source =
        fs::read_to_string(case_source("bem_mie_validation.rs")).expect("read Mie validation QA");

    assert!(
        source.contains("weighted_relative_l2_error"),
        "surface samples require triangle-area weighting"
    );
    assert!(
        source.contains("SWEEP_ERROR_TOLERANCE"),
        "every frequency in the Mie sweep needs an accuracy bound"
    );
    assert!(
        !source.contains("l2_err < 0.45") && !source.contains("l2_err < 0.90"),
        "45-90% error thresholds cannot certify BEM accuracy"
    );
}

#[test]
fn mie_ci_uses_measured_affine_linear_bounds_and_no_fail_open_heavy_tier() {
    let source = fs::read_to_string(case_source("bem_mie_ci.rs")).expect("read Mie CI QA");

    assert!(
        source.contains("threshold_l2: 0.012") && source.contains("threshold_max: 0.018"),
        "the affine-linear kD=5 gate must remain close to its measured 0.81%/1.24% baseline"
    );
    assert!(
        !source.contains("threshold_l2: 0.09")
            && !source.contains("threshold_max: 0.18")
            && !source.contains("threshold_l2: 0.60")
            && !source.contains("threshold_max: 0.80"),
        "9-80% Mie bounds cannot certify a complex acoustic field"
    );
    assert!(
        !source.contains("MIE_HEAVY_FULL") && !source.contains("linear-curved"),
        "remove the uncertifiable heavy-full path and describe the actual affine-linear geometry"
    );
    assert!(
        source.matches("max_relative.is_finite()").count() >= 2,
        "both constant and affine-linear Mie cases must reject non-finite maximum error"
    );
}

#[test]
fn sphere_surface_qas_compare_aligned_complex_fields() {
    let files = [
        "bem_adaptive_beta.rs",
        "bem_angular_validation.rs",
        "bem_audio_frequency_sweep.rs",
        "bem_beta_comparison.rs",
        "bem_basic.rs",
        "bem_bounded_beta.rs",
        "bem_mesh_comparison.rs",
        "bem_mesh_convergence.rs",
        "bem_mesh_topology.rs",
        "bem_optimal_beta.rs",
        "bem_residual_check.rs",
        "bem_simple_sphere.rs",
        "bem_sphere_integration.rs",
    ];
    let mut violations = Vec::new();

    for filename in files {
        let source = fs::read_to_string(case_source(filename))
            .unwrap_or_else(|error| panic!("read {filename}: {error}"));
        if !source.contains("rigid_sphere_surface_relative_l2_error") {
            violations.push(format!(
                "{filename}: missing triangle-area-weighted complex surface-field error"
            ));
        }
        for forbidden in ["mie_avg", "avg_p -", "bem_avg -"] {
            if source.contains(forbidden) {
                violations.push(format!(
                    "{filename}: `{forbidden}` compares unaligned surface averages"
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Invalid rigid-sphere surface comparisons:\n{}",
        violations.join("\n")
    );
}

#[test]
fn accuracy_parity_compares_aligned_complex_fields_without_skips() {
    let source = fs::read_to_string(case_source("bem_accuracy_parity.rs"))
        .expect("read BEM accuracy-parity QA");

    assert!(
        source.contains("rigid_sphere_surface_relative_l2_error"),
        "surface accuracy must compare every collocation value with the Mie trace at the same angle"
    );
    assert!(
        source.contains("relative_error(&bem_pressure, &analytical.pressure)"),
        "off-surface accuracy must use the complex relative L2 field error"
    );
    assert!(
        !source.contains("analytical_magnitudes") && !source.contains("bem_magnitudes"),
        "magnitude-only comparison hides phase error"
    );
    assert!(
        !source.contains("skipped - small ref value"),
        "accuracy validation cannot silently discard difficult directions"
    );
}

#[test]
fn bem_convergence_study_checks_the_full_complex_field_and_all_solves() {
    let source = fs::read_to_string(case_source("bem_convergence_study.rs"))
        .expect("read BEM convergence-study QA");

    assert!(
        source.contains("relative_error(&bem_pressure, &analytical.pressure)"),
        "convergence must be measured on aligned complex angular samples"
    );
    assert!(
        source.contains("errors.windows(2)"),
        "a convergence study must assert improvement under refinement"
    );
    assert!(
        !source.contains("match solver.solve(&problem)"),
        "a failed refinement cannot be printed and ignored"
    );
}

#[test]
fn fastbem_validation_cannot_substitute_accuracy_for_convergence() {
    let source = fs::read_to_string(case_source("bem_fastbem_validation.rs"))
        .expect("read FastBEM validation QA");

    assert!(
        source.contains("relative_error(&bem_pressure, &analytical.pressure)"),
        "FastBEM comparison must retain complex phase"
    );
    assert!(
        !source.contains("improving ||"),
        "an accurate endpoint cannot certify a non-convergent refinement sequence"
    );
}

#[test]
fn high_order_quadrature_qa_uses_an_independent_reference() {
    let source = fs::read_to_string(case_source("bem_high_order_quad.rs"))
        .expect("read high-order quadrature QA");

    assert!(
        source.contains("gauss_legendre(32)"),
        "high-order triangle rules need an independent tensor-Gauss reference"
    );
    assert!(
        !source.contains("row sum") && !source.contains("K'[1]"),
        "finite-frequency Burton-Miller row sums cannot be checked against the Laplace jump identity"
    );
}

#[test]
fn bem_batch2_checks_radiation_and_burton_miller_against_analytical_fields() {
    let source = fs::read_to_string(case_source("bem_validation_batch2.rs"))
        .expect("read BEM validation batch 2");

    assert!(
        source.contains("sphere_scattering_3d"),
        "the Burton-Miller eigenfrequency case must be checked against the rigid-sphere Mie field"
    );
    assert!(
        source.contains("relative_error(&bem_pressures, &analytical.pressure)"),
        "radiation/scattering accuracy must retain complex phase"
    );
    assert!(
        !source.contains("max_bm < 50.0"),
        "a merely bounded Burton-Miller solution does not establish physical correctness"
    );
}

#[test]
fn bem_analytical_reference_qas_exercise_a_production_operator() {
    let mut violations = Vec::new();
    for source_path in qa_source_files() {
        let Some(filename) = source_path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !filename.starts_with("bem_") {
            continue;
        }

        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        if !source.contains("sonium_bem::analytical") {
            continue;
        }

        let executes_production_bem = [
            "BemSolver",
            "build_tbem_system",
            "build_hmatrix",
            "build_slfmm_system",
            "build_mlfmm_system",
        ]
        .iter()
        .any(|marker| source.contains(marker));
        if !executes_production_bem {
            violations.push(filename.to_owned());
        }
    }

    assert!(
        violations.is_empty(),
        "BEM QA files importing analytical references must also execute a production BEM operator; analytical-only checks belong to the reference-only wave tier:\n{}",
        violations.join("\n")
    );
}

#[test]
fn tbem_qas_do_not_invert_the_canonical_incident_rhs() {
    let mut violations = Vec::new();
    for source_path in qa_source_files() {
        let Some(filename) = source_path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !filename.starts_with("bem_") {
            continue;
        }

        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        let compact: String = source
            .chars()
            .filter(|character| !character.is_whitespace())
            .collect();
        if compact.contains("=p_inc[i]+") {
            violations.push(format!(
                "{filename}: manually assembles a positive incident trace; use IncidentField::compute_rhs_with_beta"
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "TBEM incident-RHS sign violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn batch3_never_warns_and_passes_on_known_accuracy_failures() {
    let source = fs::read_to_string(case_source("bem_validation_batch3.rs"))
        .expect("read BEM validation batch 3");

    assert!(
        !source.contains("known solver accuracy issue") && !source.contains("WARNING: ka="),
        "every frequency in batch 3 must fail closed on an inaccurate complex field"
    );
    assert!(
        source.contains("relative_error"),
        "batch-3 analytical checks must compare complex fields"
    );
}

#[test]
fn eaa_validation_fails_closed_on_non_finite_surface_pressure() {
    let source =
        fs::read_to_string(case_source("bem_eaa_validation.rs")).expect("read EAA validation QA");
    let compact: String = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    assert!(
        !source.contains("Skipping field evaluation assertions"),
        "non-finite EAA surface pressure must fail the QA instead of skipping its field checks"
    );
    assert!(
        !compact.contains("ifhas_nan")
            && compact.contains("assert!(!has_nan")
            && compact.contains("surface_pressure.iter().all("),
        "EAA validation must assert that every solved surface pressure is finite"
    );
}

#[test]
fn eaa_directionality_retains_complex_phase() {
    let source =
        fs::read_to_string(case_source("bem_eaa_validation.rs")).expect("read EAA validation QA");
    assert!(
        source.contains("forward_shadow_complex_difference"),
        "EAA forward/shadow directionality must compare complex scattered pressures"
    );
    assert!(
        !source.contains("(forward_shadow_ratio - 1.0).abs()"),
        "equal forward/shadow magnitudes do not imply equal complex acoustic fields"
    );
}

#[test]
fn eaa_closed_cylinder_uses_complex_refinement_and_symmetry_not_false_duct_radiation() {
    let source =
        fs::read_to_string(case_source("bem_eaa_validation.rs")).expect("read EAA validation QA");

    assert!(
        !source.contains("sound escapes through the duct ends")
            && !source.contains("Expected axial radiation"),
        "a sealed exterior-scattering mesh cannot certify open-duct end radiation"
    );
    assert!(
        source.contains("coarse_scattered")
            && source.contains("medium_scattered")
            && source.contains("fine_scattered")
            && source.contains("relative_error(&medium_scattered, &coarse_scattered)")
            && source.contains("relative_error(&fine_scattered, &medium_scattered)")
            && source.contains("fine_error < coarse_error"),
        "the closed-cylinder case must compare aligned complex scattered fields under refinement"
    );
    assert!(
        source.contains("rotational_symmetry_error"),
        "the axisymmetric cylinder needs a complex rotational-symmetry invariant"
    );
}

#[test]
fn fmm_solver_validation_requires_accuracy_and_convergence() {
    let source = fs::read_to_string(case_source("bem_fmm_solver_validation.rs"))
        .expect("read FMM solver validation");
    let compact: String = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();

    assert!(
        !source.contains("rel_error < 0.5"),
        "50% SLFMM/TBEM matvec error cannot certify the approximation"
    );
    assert!(
        !compact.contains("solution.iterations>0||solution.residual<1.0"),
        "an unconverged iterative solve cannot pass for merely making progress"
    );
}

#[test]
fn mie_convergence_records_and_gates_the_refinement_sequence() {
    let source =
        fs::read_to_string(case_source("bem_mie_convergence.rs")).expect("read Mie convergence QA");

    assert!(
        source.contains("errors.windows(2)"),
        "Mie convergence must gate every adjacent refinement"
    );
    assert!(
        !source.contains("< 10%") && !source.contains("< 0.10"),
        "a 10% endpoint cannot certify the refined BEM field"
    );
}

#[test]
fn fmm_smoke_gates_both_approximations_against_tbem() {
    let source = fs::read_to_string(case_source("bem_fmm_test.rs")).expect("read FMM smoke QA");

    assert!(source.contains("relative_diff_slfmm < 1e-12"));
    assert!(source.contains("relative_diff_mlfmm < 1e-12"));
}

#[test]
fn rigid_sphere_field_pattern_is_manifest_backed_with_aligned_release_contract() {
    let source = fs::read_to_string(case_source("bem_sphere_field_pattern.rs"))
        .expect("read rigid-sphere field-pattern QA");
    let compact: String = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    for marker in [
        "constCASE_ID:&str=\"bem.sphere-field-pattern-mie.v1\"",
        "constARTIFACT_PATH:&str",
        "constMAX_L2_RELATIVE_ERROR:f64=1.5e-1",
        "constMAX_POINTWISE_RELATIVE_ERROR:f64=2.5e-1",
        ".metric(\"l2_relative_error\"",
        ".metric(\"max_pointwise_relative_error\"",
        ".maximum(\"l2_relative_error\",MAX_L2_RELATIVE_ERROR)",
        ".maximum(\"max_pointwise_relative_error\",MAX_POINTWISE_RELATIVE_ERROR)",
        ".reference(REFERENCE)",
        ".reference_checksum(REFERENCE_CHECKSUM)",
        ".dimension(DIMENSION)",
        ".formulation(FORMULATION)",
        ".tolerance(TOLERANCE)",
        ".artifact(ARTIFACT_PATH)",
        "binary_output_dir",
        "sphere_scattering_3d",
        "BemProblem::try_rigid_sphere_scattering",
    ] {
        assert!(
            compact.contains(marker),
            "field-pattern QA is missing {marker}"
        );
    }
    assert!(
        !source.contains("penetrable") && !source.contains("transmission"),
        "rigid-sphere field-pattern QA must not claim transmission physics"
    );
}

#[test]
fn accuracy_parity_and_poiseuille_use_measured_three_percent_or_better_bounds() {
    let bem = fs::read_to_string(case_source("bem_accuracy_parity.rs"))
        .expect("read BEM accuracy-parity QA");
    assert!(
        bem.contains("error < 0.01") && !bem.contains("error < 0.04"),
        "BEM accuracy parity currently resolves every regime below 1%"
    );
}

#[test]
fn acceptance_gates_enforce_their_advertised_tolerances() {
    let galerkin = fs::read_to_string(case_source("bem_galerkin_single_layer.rs"))
        .expect("read Galerkin single-layer QA");
    assert!(
        galerkin.contains("non-finite entries"),
        "Galerkin QA must reject non-finite matrix entries"
    );
    assert!(
        galerkin.contains("&physics, 7)"),
        "Galerkin QA must confirm its bound against an independent order-7 reference"
    );
    assert!(
        galerkin.contains(".maximum(\"maximum_matrix_asymmetry\", ASYMMETRY_TOLERANCE)")
            && galerkin.contains(".maximum(\"reference_matrix_asymmetry\", ASYMMETRY_TOLERANCE)"),
        "Galerkin QA must carry structured asymmetry thresholds"
    );

    let parity = fs::read_to_string(case_source("bem_transmission_kernel_native_parity.rs"))
        .expect("read kernel-native parity QA");
    assert!(
        parity.contains(".maximum(\"forward_action_error\", ACTION_ERROR_TOLERANCE)")
            && parity.contains(".maximum(\"transpose_action_error\", ACTION_ERROR_TOLERANCE)"),
        "kernel-native parity QA must carry structured action-error thresholds"
    );
    assert!(
        parity.contains("forward action error")
            && parity.contains("transpose action error")
            && parity.contains("exceeds"),
        "kernel-native parity QA must fail standalone runs that exceed the bound"
    );

    for filename in [
        "bem_transmission_distributed_rows.rs",
        "bem_transmission_distributed_higher_order_rows.rs",
    ] {
        let source = fs::read_to_string(case_source(filename))
            .unwrap_or_else(|error| panic!("read {filename}: {error}"));
        assert!(
            source.contains(".maximum(\"maximum_local_action_error\", LOCAL_ACTION_TOLERANCE)")
                && source.contains(".maximum(\"coverage_defects\", 0.0)"),
            "{filename}: row QA must carry structured error and coverage thresholds"
        );
        assert!(
            source.contains("binary_search") && source.contains("coverage_defects != 0"),
            "{filename}: row QA must verify exact unique global row coverage"
        );
    }

    let numcalc =
        fs::read_to_string(case_source("bem_numcalc_parity.rs")).expect("read NumCalc parity QA");
    let skip_offset = numcalc
        .find("NumCalc not found")
        .expect("NumCalc QA keeps its missing-executable branch");
    let skip_arm: String = numcalc[skip_offset..].lines().take(20).collect();
    assert!(
        skip_arm.contains("QaResult::skipped"),
        "missing NumCalc must emit a structured skipped record"
    );
    assert!(
        skip_arm.contains("process::exit(1)") && !skip_arm.contains("SUCCESS"),
        "missing NumCalc must fail the required parity gate, not print SUCCESS"
    );
}
