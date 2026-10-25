//! Bounded source/frequency reuse studies with independent current-operator certification.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use sonium_bem::core::assembly::hmatrix::{
    HMatrix, apply_tbem_stabilized_exact, apply_tbem_stabilized_exact_wavenumber_derivative,
    build_hmatrix_stabilized,
};
use sonium_bem::core::assembly::tbem::{build_tbem_rhs_stabilized, build_tbem_system_stabilized};
use sonium_bem::core::bem_solver::AssemblyMethod;
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::{generators::generate_icosphere_mesh, octree::Octree};
use sonium_bem::core::solver::frequency_sweep::{FrequencySweepConfig, frequency_sweep};
use sonium_bem::core::types::{BoundaryCondition, Cluster, Element, Mesh, PhysicsParams};
use sonium_solvers::traits::LinearOperator;
use std::time::Instant;

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}
fn norm(v: &[C]) -> f64 {
    v.iter().fold(0.0_f64, |a, z| a.hypot(z.norm()))
}
fn relative(actual: &[C], expected: &[C]) -> f64 {
    norm(
        &actual
            .iter()
            .zip(expected)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm(expected).max(1e-30)
}
fn fixture(subdivision: usize) -> Mesh {
    let mut mesh = generate_icosphere_mesh(0.2, subdivision);
    for (i, e) in mesh.elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::Velocity(vec![C::default()]);
    }
    mesh
}
fn physics(ka: f64) -> PhysicsParams {
    PhysicsParams::new(
        ka * 343.0 / (2.0 * std::f64::consts::PI * 0.2),
        343.0,
        1.21,
        false,
    )
}
fn clusters(elements: &[Element]) -> Vec<Cluster> {
    let centers: Vec<_> = elements.iter().map(|e| e.center).collect();
    let mut tree = Octree::build(&centers, 32, 8);
    tree.compute_interaction_lists(1.2);
    let leaves = tree.leaves();
    let map: std::collections::HashMap<_, _> =
        leaves.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    leaves
        .iter()
        .map(|i| {
            let n = &tree.nodes[*i];
            let mut c = Cluster::new(n.center);
            c.element_indices = n.element_indices.clone();
            c.num_elements = c.element_indices.len();
            c.radius = n.radius();
            c.near_clusters = n
                .near_clusters
                .iter()
                .filter_map(|n| map.get(n).copied())
                .collect();
            c.far_clusters = n
                .far_clusters
                .iter()
                .filter_map(|n| map.get(n).copied())
                .collect();
            c
        })
        .collect()
}
fn prep(mesh: &Mesh, p: &PhysicsParams, reuse: Option<&[Cluster]>) -> (HMatrix, Vec<C>) {
    let owned;
    let cs = if let Some(cs) = reuse {
        cs
    } else {
        owned = clusters(&mesh.elements);
        &owned
    };
    let h = build_hmatrix_stabilized(
        &mesh.elements,
        &mesh.nodes,
        cs,
        p,
        1e-4,
        mesh.elements.len() / 4 + 1,
        1.0,
        4.0,
    );
    let rhs = if reuse.is_some() {
        build_tbem_rhs_stabilized(&mesh.elements, &mesh.nodes, p, 1.0, 4.0)
    } else {
        build_tbem_system_stabilized(&mesh.elements, &mesh.nodes, p, 1.0, 4.0).rhs
    };
    (h, rhs)
}
fn prep_study(subdivision: usize, ka: f64, smoke: bool) -> Value {
    let mesh = fixture(subdivision);
    let n = mesh.elements.len();
    let start = Instant::now();
    let cs = clusters(&mesh.elements);
    let geometry_setup_ms = ms(start);
    let points = [ka, ka * 1.01, ka * 1.02];
    let reference_start = Instant::now();
    let refs: Vec<_> = points
        .iter()
        .map(|ka| {
            build_tbem_system_stabilized(&mesh.elements, &mesh.nodes, &physics(*ka), 1.0, 4.0)
        })
        .collect();
    let reference_setup_ms = ms(reference_start);
    let x: Vec<_> = (0..n)
        .map(|i| C::new((i as f64 * 0.73).sin(), (i as f64 * 0.91).cos()))
        .collect();
    let mut rows = vec![];
    for round in 0..if smoke { 1 } else { 3 } {
        for sample in 0..if smoke { 1 } else { 10 } {
            for arm in if (round + sample) % 2 == 0 {
                [0, 1]
            } else {
                [1, 0]
            } {
                let started = Instant::now();
                let systems: Vec<_> = points
                    .iter()
                    .map(|ka| {
                        prep(
                            &mesh,
                            &physics(*ka),
                            if arm == 1 { Some(&cs) } else { None },
                        )
                    })
                    .collect();
                let preparation_ms = ms(started);
                let started = Instant::now();
                let mut max_action_error = 0.0_f64;
                let mut max_rhs_error = 0.0_f64;
                let mut low_rank = 0;
                for ((h, rhs), reference) in systems.iter().zip(&refs) {
                    max_action_error =
                        max_action_error.max(relative(&h.apply(&x), &reference.matrix.matvec(&x)));
                    max_rhs_error = max_rhs_error.max(relative(rhs, &reference.rhs));
                    low_rank += h.rank_stats().block_count;
                }
                let certification_ms = ms(started);
                assert!(max_action_error <= 1e-3 && max_rhs_error <= 1e-12);
                rows.push(json!({"round":round,"sample":sample,"arm":if arm==0 {"fresh_dense_rhs"}else{"reused_geometry_rhs_only"},
                "preparation_ms":preparation_ms,"certification_ms":certification_ms,"total_ms":preparation_ms+certification_ms,
                "operator_error":max_action_error,"rhs_error":max_rhs_error,"low_rank_blocks_sum":low_rank}));
            }
        }
    }
    json!({"task":"B5","mode":"preparation","N":n,"ka":ka,"frequency_count":3,"geometry_setup_ms":geometry_setup_ms,
        "independent_reference_setup_ms":reference_setup_ms,"reference_scope":"same-policy independent full TBEM matrix; quadrature validated separately by B1",
        "baseline":"historical Hmatrix sweep: rebuild flat clusters and full discarded dense matrix for RHS at every frequency",
        "candidate":"immutable per-invocation flat geometry; fresh Hmatrix coefficients and RHS-only TBEM at every frequency",
        "target_operator_error":1e-3,"target_rhs_error":1e-12,"rows":rows})
}
fn sweep_study(subdivision: usize, ka: f64, count: usize) -> Value {
    let mesh = fixture(subdivision);
    let first = physics(ka).frequency;
    let frequencies: Vec<_> = (0..count)
        .map(|i| first * (1.0 + 0.06 * i as f64 / count.max(1) as f64))
        .collect();
    let mut rows = vec![];
    let mut reference: Option<Vec<Vec<C>>> = None;
    for (name, warm, k) in [
        ("fresh_zero", false, 0),
        ("warm_start", true, 0),
        ("gcro_dr", false, 6),
        ("warm_gcro_dr", true, 6),
    ] {
        let config = FrequencySweepConfig {
            frequencies: frequencies.clone(),
            tolerance: 1e-8,
            max_iterations: 400,
            gmres_restart: 30,
            recycle_solution: warm,
            recycle_subspace_size: k,
            ..Default::default()
        };
        let started = Instant::now();
        let result = frequency_sweep(
            &mesh.elements,
            &mesh.nodes,
            &IncidentField::plane_wave_z(),
            &config,
            AssemblyMethod::Hmatrix,
            343.0,
            1.21,
        );
        match result {
            Err(error)=>rows.push(json!({"arm":name,"elapsed_ms":ms(started),"error":error.to_string(),"passed":false})),
            Ok(result)=> {
                let errors:Vec<_>=reference.as_ref().map(|reference|result.solutions.iter().zip(reference).map(|(a,b)|relative(a,b)).collect()).unwrap_or_default();
                let passed=result.num_converged()==count && errors.iter().all(|e|*e<=1e-5);
                rows.push(json!({"arm":name,"elapsed_ms":ms(started),"assembly_ms":result.assembly_times.iter().sum::<f64>()*1e3,
                    "solve_certification_ms":result.solve_times.iter().sum::<f64>()*1e3,"iterations":result.iteration_counts,
                    "independent_residuals":result.exact_relative_residuals,"operator_errors":result.operator_accuracy_errors,
                    "fresh_solution_errors":errors,"subspace_frequency_eligibility":result.recycled_subspace_eligible,"passed":passed}));
                if reference.is_none() {reference=Some(result.solutions);}
            }
        }
    }
    json!({"task":"B5","mode":"frequency_sweep","N":mesh.elements.len(),"ka_start":ka,"frequency_count":count,
        "timing_scope":"single diagnostic workflow, not controlled performance promotion","rows":rows})
}
fn derivative_study(subdivision: usize, ka: f64) -> Value {
    let mesh = fixture(subdivision);
    let n = mesh.elements.len();
    let p = physics(ka);
    let xs: Vec<Vec<C>> = (0..4)
        .map(|seed| {
            (0..n)
                .map(|i| {
                    C::new(
                        ((i + seed) as f64 * 0.71).sin(),
                        ((i * 3 + seed) as f64 * 0.13).cos(),
                    )
                })
                .collect()
        })
        .collect();
    let start = Instant::now();
    let values: Vec<_> = xs
        .iter()
        .map(|x| apply_tbem_stabilized_exact(&mesh.elements, &mesh.nodes, &p, 1.0, 4.0, x).unwrap())
        .collect();
    let derivatives: Vec<_> = xs
        .iter()
        .map(|x| {
            apply_tbem_stabilized_exact_wavenumber_derivative(
                &mesh.elements,
                &mesh.nodes,
                &p,
                1.0,
                4.0,
                x,
            )
            .unwrap()
        })
        .collect();
    let setup_ms = ms(start);
    let mut rows = vec![];
    for delta in [1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.2] {
        let next = physics(ka * (1.0 + delta));
        let minus = physics(ka * (1.0 - delta));
        let dk = next.wave_number - p.wave_number;
        let start = Instant::now();
        let mut errors = vec![];
        let mut fd_errors = vec![];
        for ((x, base), derivative) in xs.iter().zip(&values).zip(&derivatives) {
            let actual =
                apply_tbem_stabilized_exact(&mesh.elements, &mesh.nodes, &next, 1.0, 4.0, x)
                    .unwrap();
            let lower =
                apply_tbem_stabilized_exact(&mesh.elements, &mesh.nodes, &minus, 1.0, 4.0, x)
                    .unwrap();
            let approximation: Vec<_> = base
                .iter()
                .zip(derivative)
                .map(|(a, d)| a + dk * d)
                .collect();
            let fd: Vec<_> = actual
                .iter()
                .zip(&lower)
                .map(|(a, b)| (a - b) / (2.0 * dk))
                .collect();
            errors.push(relative(&approximation, &actual));
            fd_errors.push(relative(derivative, &fd));
        }
        rows.push(json!({"relative_k_step":delta,"taylor_action_errors":errors,"central_difference_errors":fd_errors,
            "certification_ms":ms(start),"accepted_at_1e_minus_4":errors.iter().all(|e|*e<=1e-4)}));
    }
    json!({"task":"B5","mode":"derivative_trust_region","N":n,"ka":ka,"setup_ms":setup_ms,
        "reference":"actual newly assembled full TBEM action, not Taylor action",
        "included_dependence":"kernel, hypersingular terms, beta(k), pressure factor; fixed geometry and fixed boundary coefficients",
        "excluded_updates":"no material/admittance derivative inferred; no Taylor coefficients promoted to production; adaptive route/rank changes certified against actual new operator",
        "rows":rows})
}
#[cfg(feature = "cuda")]
fn source_study(
    subdivision: usize,
    ka: f64,
    width: usize,
    smoke: bool,
) -> Result<Value, Box<dyn std::error::Error>> {
    use sonium_bem::core::bem_solver::{
        BemProblem, BemSolver, CudaHMatrixAction, CudaHMatrixPreconditioner, SolverMethod,
    };
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    let mesh = fixture(subdivision);
    let n = mesh.elements.len();
    let p = physics(ka);
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, p.frequency, 343.0, 1.21)?;
    problem.mesh = mesh.clone();
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_tolerance(1e-8)
        .with_gmres_restart(30)
        .with_max_iterations(400);
    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(4 << 30))?;
    let started = Instant::now();
    let mut legacy = solver.prepare_cuda_hmatrix_block(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::Jacobi,
        CudaHMatrixAction::Forward,
    )?;
    let legacy_setup_ms = ms(started);
    let started = Instant::now();
    let mut packed = solver.prepare_cuda_hmatrix_block_batched(
        &problem,
        &pool,
        CudaHMatrixPreconditioner::Jacobi,
        CudaHMatrixAction::Forward,
    )?;
    let packed_setup_ms = ms(started);
    let started = Instant::now();
    let reference = build_tbem_system_stabilized(
        &mesh.elements,
        &mesh.nodes,
        &p,
        1.0,
        PhysicsParams::optimal_beta_scale(problem.ka()),
    );
    let reference_setup_ms = ms(started);
    let centers: Vec<_> = mesh.elements.iter().map(|e| e.center).collect();
    let normals: Vec<_> = mesh.elements.iter().map(|e| e.normal).collect();
    let mut host = vec![];
    for col in 0..width {
        let angle = (col % 4) as f64 * 0.7;
        let incident = IncidentField::PlaneWave {
            direction: [angle.sin(), 0.0, angle.cos()],
            amplitude: C::new(1.0 + (col / 4) as f64 * 0.1, 0.0),
        };
        let mut rhs = incident.compute_rhs_with_beta(
            &centers,
            &normals,
            &p,
            p.burton_miller_beta_scaled(PhysicsParams::optimal_beta_scale(problem.ka())),
        );
        if col % 17 == 16 {
            rhs.fill(C::default());
        }
        host.extend(rhs);
    }
    let mut block = pool.try_alloc::<C>(n * width)?;
    pool.backend().try_copy_h2d(&host, block.raw_mut())?;
    let mut column = pool.try_alloc::<C>(n)?;
    let mut rows = vec![];
    for round in 0..if smoke { 1 } else { 3 } {
        for sample in 0..if smoke { 1 } else { 10 } {
            for arm in if (round + sample) % 2 == 0 {
                [0, 1, 2]
            } else {
                [2, 1, 0]
            } {
                let stats = pool.backend().begin_runtime_stats();
                let started = Instant::now();
                let mut output = vec![C::default(); host.len()];
                let mut iterations = vec![];
                if arm == 2 {
                    let report =
                        packed.solve_block_device(block.raw(), width, DeviceInitialGuess::Zero)?;
                    iterations.push(report.iterations);
                    pool.backend().try_copy_d2h(
                        packed
                            .block_solution_device()
                            .ok_or("missing block output")?,
                        &mut output,
                    )?;
                } else {
                    let session = if arm == 0 { &mut legacy } else { &mut packed };
                    for col in 0..width {
                        pool.backend()
                            .try_copy_h2d(&host[col * n..(col + 1) * n], column.raw_mut())?;
                        let report =
                            session.solve_device(column.raw(), DeviceInitialGuess::Zero)?;
                        iterations.push(report.iterations);
                        pool.backend().try_copy_d2h(
                            session.solution_device().ok_or("missing scalar output")?,
                            &mut output[col * n..(col + 1) * n],
                        )?;
                    }
                }
                pool.backend().try_synchronize()?;
                let solve_download_ms = ms(started);
                let started = Instant::now();
                let residuals: Vec<_> = output
                    .chunks(n)
                    .zip(host.chunks(n))
                    .map(|(x, b)| relative(&reference.matrix.matvec(x), b))
                    .collect();
                let certification_ms = ms(started);
                let after = pool.backend().runtime_stats_since(stats);
                assert!(residuals.iter().all(|r| r.is_finite() && *r <= 1e-3));
                rows.push(json!({"round":round,"sample":sample,"arm":(["legacy_independent","packed_independent","packed_block"][arm]),
                "solve_download_ms":solve_download_ms,"certification_ms":certification_ms,"total_ms":solve_download_ms+certification_ms,
                "iterations":iterations,"independent_residuals":residuals,"launches":after.kernel_launches,"syncs":after.synchronization_calls,
                "h2d_bytes":after.transfer.h2d_bytes,"d2h_bytes":after.transfer.d2h_bytes,"allocations":after.allocation_operations}));
            }
        }
    }
    Ok(
        json!({"task":"B5","mode":"native_sources","N":n,"ka":ka,"nrhs":width,"source_rank_upper_bound":4,
        "source_scope":"physical plane waves in four directions with correlated amplitudes; every seventeenth RHS zero",
        "legacy_setup_ms":legacy_setup_ms,"packed_setup_ms":packed_setup_ms,"independent_reference_setup_ms":reference_setup_ms,
        "low_rank_blocks":packed.low_rank_blocks(),"independent_residual_scope":"full independently assembled CPU TBEM matrix for every RHS; cold reference preparation reported",
        "physical_field_error":null,"physical_field_error_reason":"B5 isolates repeated source solve; B7 and B6 report independently analytic whole-workflow fields",
        "rows":rows}),
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let mode = args.get(1).map_or("prep", String::as_str);
    let subdivision: usize = args.get(2).map_or("1", String::as_str).parse()?;
    let ka: f64 = args.get(3).map_or("0.5", String::as_str).parse()?;
    let count: usize = args.get(4).map_or("10", String::as_str).parse()?;
    let smoke = args.iter().any(|a| a == "smoke");
    if subdivision > 3 || !ka.is_finite() || ka <= 0.0 || count == 0 || count > 100 {
        return Err("bounded study parameter out of range".into());
    }
    let result = match mode {
        "prep" => prep_study(subdivision, ka, smoke),
        "sweep" => sweep_study(subdivision, ka, count),
        "derivative" => derivative_study(subdivision, ka),
        #[cfg(feature = "cuda")]
        "sources" => source_study(subdivision, ka, count, smoke)?,
        _ => return Err("unknown study mode or required CUDA feature missing".into()),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
