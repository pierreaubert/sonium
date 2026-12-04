#[allow(dead_code)]
#[path = "../../sonium-qa/tests/support/qa_contract.rs"]
mod support;
use std::fs;
use support::*;

#[test]
fn fem_analytical_gate_emits_manifest_backed_convergence_result() {
    let source = fs::read_to_string(case_source("fem_analytical_validation.rs"))
        .expect("read FEM analytical QA source");
    assert!(
        source.contains("fem.helmholtz-mms-convergence.v1"),
        "FEM analytical validation must emit its manifest-backed case ID"
    );
    assert!(
        source.contains("mms_convergence_cases"),
        "FEM analytical validation must report executed MMS coverage"
    );
    assert!(
        source.contains("independent_reference"),
        "FEM analytical validation must identify its independent reference scope"
    );
}

#[test]
fn fem_aeroacoustics_drp_gate_reports_independent_dispersion_reference() {
    let source = fs::read_to_string(case_source("fem_aeroacoustics_drp.rs"))
        .expect("read FEM aeroacoustics DRP QA source");
    assert!(
        source.contains("fem.aeroacoustics-drp-reference.v1"),
        "DRP QA must emit its manifest-backed case ID"
    );
    assert!(
        source.contains("NumericalDispersion") || source.contains("dispersion"),
        "DRP QA must report a dispersion reference"
    );
    assert!(
        source.contains("DrpEuler1d::new") && source.contains("advance"),
        "DRP QA must exercise time-domain propagation"
    );
}

#[test]
fn every_navier_stokes_solve_fails_closed_on_nonconvergence() {
    let mut violations = Vec::new();
    for source_path in qa_source_files() {
        let Some(filename) = source_path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !filename.starts_with("fem_ns_") {
            continue;
        }

        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        let compact: String = source
            .chars()
            .filter(|character| !character.is_whitespace())
            .collect();
        let solve_count = compact.matches("letresult=solve").count();
        let convergence_gate_count = compact.matches("assert!(result.converged").count();
        if convergence_gate_count < solve_count {
            violations.push(format!(
                "{filename}: {solve_count} Navier-Stokes solves but only {convergence_gate_count} fail-closed convergence gates"
            ));
        }
        for forbidden in [
            "WARNING:notconverged",
            "WARNING:didnotconverge",
            "mayormaynotconverge",
        ] {
            if compact.contains(forbidden) {
                violations.push(format!(
                    "{filename}: contains non-failing `{forbidden}` path"
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Navier-Stokes QA convergence violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn lid_cavity_reference_points_are_interpolated_not_nearest_sampled() {
    let source = fs::read_to_string(case_source("fem_ns_lid_driven_cavity.rs"))
        .expect("read lid-driven cavity QA");
    assert!(
        source.contains("interpolate_centerline"),
        "Ghia reference coordinates must be aligned by interpolation"
    );
    assert!(
        !source.contains("Find nearest centerline node"),
        "nearest-node matching aliases the steep moving-lid boundary layer"
    );
}

#[test]
fn lid_cavity_refinement_reaches_three_percent_of_lid_speed() {
    let source = fs::read_to_string(case_source("fem_ns_lid_driven_cavity.rs"))
        .expect("read lid-driven cavity QA");
    let compact: String = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    assert!(
        compact.contains("run_cavity(100.0,40)") && compact.contains("fine_error<0.03"),
        "the aligned Ghia centerline comparison must refine to a 3% endpoint"
    );
}

#[test]
fn mindlin_plate_accuracy_does_not_hide_behind_a_locking_comparison() {
    let source = fs::read_to_string(case_source("fem_mindlin_plate_ss_sinusoidal.rs"))
        .expect("read Mindlin plate QA");
    assert!(
        source.contains("(0.1, 40, 0.02)") && source.contains("err_dsg < 0.02"),
        "the thin-plate DSG result must meet 2% analytical accuracy in both validation paths"
    );
}

#[test]
fn dfg_pressure_probes_are_interpolated_not_nearest_sampled() {
    let source = fs::read_to_string(case_source("fem_ns_flow_past_cylinder.rs"))
        .expect("read DFG cylinder QA");
    assert!(
        source.contains("interpolate_scalar_at_point"),
        "DFG front/back pressure probes must use P1 interpolation at the benchmark coordinates"
    );
    assert!(
        !source.contains("nearest_pressure"),
        "nearest-node DFG pressure probes alias the curved cylinder boundary"
    );
}

#[test]
fn fem_acoustics_report_uses_the_configured_output_directory() {
    let source = fs::read_to_string(case_source("fem_acoustics_integration.rs"))
        .expect("read FEM acoustics integration QA");
    assert!(
        source.contains("let output_path = binary_output_dir"),
        "FEM acoustics JSON reports must honor SONIUM_OUTPUT_DIR"
    );
}

#[test]
fn thermal_qas_use_normalized_accuracy_gates() {
    for filename in ["fem_thermal_1d_transient.rs", "fem_thermal_2d_disk.rs"] {
        let source = fs::read_to_string(case_source(filename))
            .unwrap_or_else(|error| panic!("read {filename}: {error}"));
        assert!(
            source.contains("normalized_error"),
            "{filename}: absolute kelvin tolerances must be normalized by the analytical temperature scale"
        );
    }
}

#[test]
fn external_flow_benchmarks_require_refinement_and_strict_accuracy() {
    let cavity =
        fs::read_to_string(case_source("fem_ns_lid_driven_cavity.rs")).expect("read cavity QA");
    assert!(cavity.contains("coarse_error") && cavity.contains("fine_error"));
    assert!(!cavity.contains("max_err < 0.15"));

    let cylinder = fs::read_to_string(case_source("fem_ns_flow_past_cylinder.rs"))
        .expect("read flow-past-cylinder QA");
    assert!(cylinder.contains("coarse_metrics") && cylinder.contains("fine_metrics"));
    assert!(!cylinder.contains("c_d_error <= 0.10"));
    assert!(!cylinder.contains("delta_p_error <= 0.10"));
}

#[test]
fn potential_flow_gates_velocity_refinement_not_one_coarse_derivative() {
    let source = fs::read_to_string(case_source("fem_potential_flow_cylinder.rs"))
        .expect("read potential-flow QA");
    assert!(
        source.contains("velocity_errors.windows(2)"),
        "potential-flow convergence must include the derived velocity field"
    );
    assert!(!source.contains("max_vel_error < 0.08"));
}

#[test]
fn waveholtz_accuracy_never_uses_a_five_percent_escape_hatch() {
    let source = fs::read_to_string(case_source("fem_waveholtz_validation.rs"))
        .expect("read WaveHoltz validation");
    assert!(!source.contains("error < 0.05"));
    assert!(source.contains("waveholtz_vs_direct_error"));
}

#[test]
fn accuracy_parity_and_poiseuille_use_measured_three_percent_or_better_bounds() {
    let poiseuille = fs::read_to_string(case_source("fem_ns_poiseuille.rs"))
        .expect("read Navier-Stokes Poiseuille QA");
    assert!(
        poiseuille.matches("< 0.03").count() >= 2,
        "Poiseuille L2 and maximum profile errors must both stay below 3%"
    );
}

#[test]
fn optimization_qas_do_not_substitute_progress_for_convergence() {
    let filename = "fem_topology_cantilever.rs";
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

#[test]
fn acceptance_gates_enforce_their_advertised_tolerances() {
    let stokes = fs::read_to_string(case_source("fem_stokes_validation.rs"))
        .expect("read Stokes validation QA");
    assert!(
        !stokes.contains("(0.0, 0.0, true)"),
        "Stokes QA must not fabricate zero error for cases it did not run"
    );
    assert!(
        stokes.contains("unknown SONIUM_STOKES_CASE"),
        "Stokes QA must reject unknown case filters instead of omitting every case"
    );
    assert!(
        stokes.contains("executed_cases") && stokes.contains(".minimum(\"executed_cases\", 1.0)"),
        "Stokes QA must report executed counts with a nonzero threshold"
    );
}

#[test]
fn partial_implementations_solve_or_declare_their_scope() {
    let beam =
        fs::read_to_string(case_source("fem_beam_validation.rs")).expect("read beam validation");
    assert!(
        beam.contains("BETA1L") && beam.contains("EIGEN_RESIDUAL_TOLERANCE"),
        "beam validation must eigen-solve with the corrected beta^2 formula and a residual gate"
    );
    assert!(
        !beam.contains("1.875_f64.powi(2)"),
        "beam validation must not raise the already-squared beta coefficient again"
    );

    let maxwell = fs::read_to_string(case_source("fem_maxwell_validation.rs"))
        .expect("read Maxwell validation");
    assert!(
        maxwell.contains("WAVEGUIDE_KC_TOLERANCE")
            && maxwell.contains("CAVITY_K_TOLERANCE")
            && maxwell.contains("relative_eigen_residual"),
        "Maxwell validation must eigen-solve waveguide and cavity modes with residual gates"
    );

    let magnetostatics = fs::read_to_string(case_source("fem_magnetostatics_validation.rs"))
        .expect("read magnetostatics validation");
    assert!(
        magnetostatics.contains("DIPOLE_FIELD_TOLERANCE")
            && magnetostatics.contains("TRUE_RESIDUAL_TOLERANCE")
            && magnetostatics.contains("SHIELD_CONTRACTION_TOLERANCE"),
        "magnetostatics validation must solve dipole, wire, shielding, and inductance scenarios"
    );

    let wrappers = fs::read_to_string(case_source("fem_eigenphysics_wrappers.rs"))
        .expect("read eigenphysics wrappers");
    assert!(
        wrappers.contains("EM_WAVENUMBER_TOLERANCE")
            && wrappers.contains("EIGEN_RESIDUAL_TOLERANCE"),
        "eigenphysics wrappers must solve the EM leg and gate convergence plus residuals"
    );

    let thermal = fs::read_to_string(case_source("fem_thermal_validation.rs"))
        .expect("read thermal validation");
    assert!(
        thermal.contains("quadrature_l2_error")
            && thermal.contains("L2_RATE_MINIMUM")
            && thermal.contains("FINE_L2_MAX_ERROR"),
        "thermal validation must measure the convergence rate with quadrature L2 error"
    );

    let shell =
        fs::read_to_string(case_source("fem_shell_validation.rs")).expect("read shell validation");
    assert!(
        shell.contains("TOL_DEFLECTION") && shell.contains("TOL_ROTATION"),
        "shell validation must solve deflections and gate them against a reference"
    );

    let plasticity = fs::read_to_string(case_source("fem_plasticity_validation.rs"))
        .expect("read plasticity validation");
    assert!(
        plasticity.contains("return_mapping_3d")
            && plasticity.contains("TOL_PLASTIC_WORK")
            && plasticity.contains("TOL_UNLOAD_SLOPE"),
        "plasticity validation must run yielding load/unload scenarios through production return mapping"
    );

    let biharmonic = fs::read_to_string(case_source("fem_biharmonic_validation.rs"))
        .expect("read biharmonic validation");
    assert!(
        biharmonic.contains("TOL_FINE_U") && biharmonic.contains("TOL_RATE_U"),
        "biharmonic validation must solve a manufactured plate with refinement gates"
    );

    let electroacoustics = fs::read_to_string(case_source("fem_electroacoustics_validation.rs"))
        .expect("read electroacoustics validation");
    assert!(
        electroacoustics.contains("TOL_RECIPROCITY") && electroacoustics.contains("TOL_POWER"),
        "electroacoustics validation must solve the driven coupled response with reciprocity and power gates"
    );

    let nonlinear = fs::read_to_string(case_source("fem_nonlinear_solid_validation.rs"))
        .expect("read nonlinear-solid validation");
    assert!(
        nonlinear.contains("fem_newton_solve_with_bcs") && nonlinear.contains("from u=0"),
        "nonlinear-solid validation must solve loaded problems from a nonequilibrium start"
    );
    assert!(
        nonlinear.contains("nonzero iterations"),
        "nonlinear-solid validation must not pass a zero-iteration equilibrium as a solve"
    );

    let acoustics = fs::read_to_string(case_source("fem_acoustics_integration.rs"))
        .expect("read acoustics integration");
    assert!(
        acoustics.contains("quasi_1d_error") && acoustics.contains("TOL_QUASI_1D_100HZ"),
        "acoustics integration must compare pressure against an independent reference"
    );
    assert!(
        acoustics.contains("cached sweep solve failed")
            && acoustics.contains("fresh sweep solve failed"),
        "acoustics integration must compare cached sweeps against freshly assembled solves"
    );

    let analytical = fs::read_to_string(case_source("fem_analytical_validation.rs"))
        .expect("read analytical validation");
    assert!(
        analytical.contains("assert_nontrivial_solve") && analytical.contains("interior_l2_error"),
        "analytical validation must assert free unknowns and use interior norms"
    );
    assert!(
        analytical.contains("-(kn * x).sin()/denom")
            || analytical.contains("-(kn * x).sin() / denom"),
        "analytical validation must use the FEM-sign Helmholtz exact mode"
    );

    let shoebox = fs::read_to_string(case_source("room_shoebox_fem_benchmark.rs"))
        .expect("read shoebox benchmark");
    assert!(
        shoebox.contains("LOBPCG_TOLERANCE") && shoebox.contains("room.shoebox-fem-benchmark.v1"),
        "shoebox benchmark must solve eigenpairs with residual gates"
    );

    let piston = fs::read_to_string(case_source("speaker_piston_directivity_benchmark.rs"))
        .expect("read piston benchmark");
    assert!(
        piston.contains("RAYLEIGH_OVERKILL_GRID")
            && piston.contains("validate_numerical_rayleigh_radiation"),
        "piston benchmark must converge numerical radiation against an overkill grid"
    );

    for filename in [
        "fem_biharmonic_3d.rs",
        "fem_fsi_mortar_3d.rs",
        "fem_compressible_ns_3d.rs",
    ] {
        let source = fs::read_to_string(case_source(filename))
            .unwrap_or_else(|error| panic!("read {filename}: {error}"));
        assert!(
            source.contains("deliberately limited") && source.contains("cite this binary as"),
            "{filename}: thin 3D wrapper must declare its limited contract scope"
        );
    }

    let rupture = fs::read_to_string(case_source("fem_rupture.rs")).expect("read rupture QA");
    assert!(
        rupture.contains("criterion-replay"),
        "rupture QA must declare its criterion-replay scope"
    );
}
