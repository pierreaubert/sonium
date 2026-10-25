//! Bounded physical high-frequency refinement and fixed-panel-kh diagnosis.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use sonium_bem::core::PhysicsParams;
    use sonium_bem::core::assembly::tbem::eval_tbem_rows_stabilized;
    use sonium_bem::core::bem_solver::{
        AssemblyMethod, BemProblem, BemSolver, CudaHMatrixPreconditioner, SolverMethod,
    };
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    use std::time::Instant;

    let args: Vec<_> = std::env::args().collect();
    let subdivision: usize = args.get(1).ok_or("subdivision required")?.parse()?;
    let kd: f64 = args.get(2).ok_or("kD required")?.parse()?;
    if subdivision > 5 || !kd.is_finite() || kd <= 0.0 || kd > 50.0 {
        return Err("bounded study requires subdivision<=5 and 0<kD<=50".into());
    }
    let radius = 0.2;
    let ka = kd / 2.0;
    let frequency = ka * 343.0 / (2.0 * std::f64::consts::PI * radius);
    let mut problem = BemProblem::try_rigid_sphere_scattering(radius, frequency, 343.0, 1.21)?;
    problem.mesh = generate_icosphere_mesh(radius, subdivision);
    let n = problem.mesh.elements.len();
    let mut hash = Sha256::new();
    for point in &problem.mesh.nodes {
        for coordinate in point {
            hash.update(coordinate.to_le_bytes());
        }
    }
    for element in &problem.mesh.elements {
        for &node in &element.connectivity {
            hash.update((node as u64).to_le_bytes());
        }
    }
    let geometry_hash = format!("{:x}", hash.finalize());
    let mut kh: Vec<_> = problem
        .mesh
        .elements
        .iter()
        .map(|e| problem.physics.wave_number * e.area.sqrt())
        .collect();
    kh.sort_by(f64::total_cmp);
    let angles: Vec<_> = (0..37)
        .map(|i| 0.03 + i as f64 * (std::f64::consts::PI - 0.06) / 36.0)
        .collect();
    let points: Vec<_> = angles
        .iter()
        .map(|t| [2.4 * t.sin(), 0.0, 2.4 * t.cos()])
        .collect();
    #[derive(serde::Deserialize)]
    struct Reference {
        ka: f64,
        radius: f64,
        receiver_radius: f64,
        angles: Vec<f64>,
        scattered: Vec<[f64; 2]>,
        terms_relative_change: f64,
        precision_relative_change: f64,
        coefficient_unitarity_error: f64,
        boundary_relative_residual: f64,
    }
    let reference_bytes = std::fs::read(
        args.get(3)
            .ok_or("independent Mie reference path required")?,
    )?;
    let reference: Reference = serde_json::from_slice(&reference_bytes)?;
    let reference_change = reference.terms_relative_change;
    if reference.radius != radius
        || reference.receiver_radius != 2.4
        || (reference.ka - ka).abs() > 1e-12 * ka
        || reference.angles.len() != angles.len()
        || reference.scattered.len() != angles.len()
        || reference
            .angles
            .iter()
            .zip(&angles)
            .any(|(a, b)| (a - b).abs() > 1e-14)
        || reference.scattered.iter().flatten().any(|x| !x.is_finite())
        || [
            reference_change,
            reference.precision_relative_change,
            reference.coefficient_unitarity_error,
            reference.boundary_relative_residual,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0 || *x > 1e-11)
    {
        return Err("independent scattered Mie reference is unresolved or mismatched".into());
    }
    let expected: Vec<_> = reference
        .scattered
        .iter()
        .map(|z| Complex64::new(z[0], z[1]))
        .collect();
    let norm = |v: &[Complex64]| v.iter().fold(0.0_f64, |a, z| a.hypot(z.norm()));
    let initialization = Instant::now();
    let pool = MemoryPool::new(
        CudaBackend::new(0)?,
        MemoryPoolConfig::with_cap(16usize << 30),
    )?;
    let initialization_ms = initialization.elapsed().as_secs_f64() * 1e3;
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_gmres_restart(80)
        .with_max_iterations(1000)
        .with_tolerance(1e-8)
        .with_compressed_exact_residual_certification(1280, 1e-3);
    let mut output = json!({"schema":"sonium.cuda2-bem.high-frequency/v1","task":"B7","N":n,"kD":kd,"ka":ka,
        "geometry_hash":geometry_hash,"geometry":"radius0.2icosphere","basis":"constant discontinuous Tri3","geometry_order":1,
        "kh_summary":{"min":kh[0],"p50":kh[n/2],"max":kh[n-1]},"mesh_six_points_per_wavelength_heuristic":kh[n-1]<=std::f64::consts::PI/3.0,
        "formulation":"production rigid exterior Burton-Miller","preconditioner":"cluster block Jacobi","method":"explicit packed Hmatrix",
        "backend":"native CUDA","dtype":"c64","field_target":1e-2,"operator_residual_target":1e-3,"solver_tolerance":1e-8,
        "reference_terms_relative_change":reference_change,"reference_precision_relative_change":reference.precision_relative_change,
        "reference_artifact_sha256":format!("{:x}",Sha256::digest(&reference_bytes)),
        "reference_scope":"independent 80-digit scattered-only Mie, terms60/80, precision50/80, Neumann boundary and unitarity checks","receiver_count":points.len(),"initial_guess":"zero",
        "device_pool_cap_bytes":16usize<<30,"backend_initialization_ms":initialization_ms,
        "timing_scope":"one diagnostic cold workflow; no speedup or performance promotion",
        "physical_accuracy_pass":false,"decision":"no-go until both numerical and physical gates pass"});
    let total = Instant::now();
    let setup = Instant::now();
    match solver.prepare_cuda_hmatrix_batched(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::ClusterBlockJacobi,
    ) {
        Err(error) => {
            output["setup_ms"] = json!(setup.elapsed().as_secs_f64() * 1e3);
            output["preparation_error"] = json!(format!("{error:?}"));
        }
        Ok(mut session) => {
            output["setup_ms"] = json!(setup.elapsed().as_secs_f64() * 1e3);
            output["low_rank_blocks"] = json!(session.low_rank_blocks());
            output["compression_ratio"] = json!(session.compression_ratio());
            output["prepared_pool_bytes"] = json!(pool.bytes_in_use());
            let solve = Instant::now();
            match session.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero) {
                Err(error) => {
                    output["solve_ms"] = json!(solve.elapsed().as_secs_f64() * 1e3);
                    output["solve_error"] = json!(format!("{error:?}"));
                }
                Ok(report) => {
                    output["solve_including_optional_full_certification_ms"] =
                        json!(solve.elapsed().as_secs_f64() * 1e3);
                    output["iterations"] = json!(report.iterations);
                    output["represented_residual"] = json!(report.compressed_relative_residual);
                    output["full_independent_residual"] = json!(report.exact_relative_residual);
                    let download = Instant::now();
                    let solution = session.download_solution()?;
                    let mut rhs = vec![Complex64::default(); n];
                    pool.backend().try_copy_d2h(
                        session.rhs_device().ok_or("missing published RHS")?,
                        &mut rhs,
                    )?;
                    output["download_ms"] = json!(download.elapsed().as_secs_f64() * 1e3);
                    let certify = Instant::now();
                    // Deterministic rows include endpoints and uniformly span all panels.
                    // Duplicate diagonal entries are summed, never overwritten.
                    let rows: Vec<_> = (0..32.min(n))
                        .map(|i| i * (n - 1) / (32.min(n) - 1))
                        .collect();
                    let reference = eval_tbem_rows_stabilized(
                        &solution.elements,
                        &solution.nodes,
                        &solution.physics,
                        1.0,
                        PhysicsParams::optimal_beta_scale(problem.ka()),
                        &rows,
                        None,
                    );
                    let residual: Vec<_> = reference
                        .iter()
                        .map(|row| {
                            row.entries
                                .iter()
                                .map(|(j, a)| *a * solution.coefficients()[*j])
                                .sum::<Complex64>()
                                - rhs[row.row_dof]
                        })
                        .collect();
                    let selected_rhs: Vec<_> =
                        reference.iter().map(|row| rhs[row.row_dof]).collect();
                    let sampled_error =
                        norm(&residual) / norm(&selected_rhs).max(f64::MIN_POSITIVE);
                    output["sampled_rows"] = json!(rows);
                    output["sampled_independent_residual"] = json!(sampled_error);
                    output["sampled_certification_ms"] =
                        json!(certify.elapsed().as_secs_f64() * 1e3);
                    output["independent_residual_scope"] = json!(if n <= 1280 {
                        "full matrix-free TBEM residual plus32 sampled rows"
                    } else {
                        "32 complete uncompressed TBEM rows; sampled evidence, not a full residual"
                    });
                    let field = Instant::now();
                    let actual: Vec<_> = solution
                        .evaluate_pressure_field_checked(&points)?
                        .iter()
                        .map(|p| p.p_scattered)
                        .collect();
                    output["field_ms"] = json!(field.elapsed().as_secs_f64() * 1e3);
                    let errors: Vec<_> = actual.iter().zip(&expected).map(|(a, b)| a - b).collect();
                    let error = norm(&errors) / norm(&expected);
                    let floor = expected.iter().map(|z| z.norm()).fold(0.0_f64, f64::max) * 1e-6;
                    output["field_relative_l2_error"] = json!(error);
                    output["field_max_absolute_error_pa"] =
                        json!(errors.iter().map(|z| z.norm()).fold(0.0_f64, f64::max));
                    output["phase_amplitude_floor_pa"] = json!(floor);
                    output["max_phase_error_rad_above_floor"] = json!(
                        actual
                            .iter()
                            .zip(&expected)
                            .filter(|(a, b)| a.norm() > floor && b.norm() > floor)
                            .map(|(a, b)| (*a * b.conj()).arg().abs())
                            .fold(0.0_f64, f64::max)
                    );
                    let pass = error.is_finite()
                        && error <= 1e-2
                        && sampled_error.is_finite()
                        && sampled_error <= 1e-3;
                    output["physical_accuracy_pass"] = json!(pass);
                    output["decision"] = json!(if pass {
                        "single-case physical pass; no performance or automatic-dispatch promotion"
                    } else {
                        "no-go: frozen physical or independent sampled-residual gate failed"
                    });
                }
            }
        }
    }
    output["total_ms"] = json!(total.elapsed().as_secs_f64() * 1e3);
    output["retained_pool_bytes_at_end"] = json!(pool.bytes_in_use());
    output["missing_metrics"] = json!({"peak_host_bytes":"not instrumented","peak_driver_device_bytes":"pool counters exclude driver/module allocations","speedup_uncertainty":"single diagnostic workflow","rank_histogram":"public session reports block count and aggregate compression ratio"});
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("requires --features cuda and native execution");
    std::process::exit(2);
}
