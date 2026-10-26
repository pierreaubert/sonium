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
#[cfg(feature = "cuda")]
fn prep(mesh: &Mesh, p: &PhysicsParams, reuse: Option<&[Cluster]>) -> (HMatrix, Vec<C>) {
    prep_with_budget(mesh, p, reuse, 1e-4)
}
fn prep_with_budget(
    mesh: &Mesh,
    p: &PhysicsParams,
    reuse: Option<&[Cluster]>,
    aca_tolerance: f64,
) -> (HMatrix, Vec<C>) {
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
        aca_tolerance,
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
fn prep_study(subdivision: usize, ka: f64, smoke: bool, aca_tolerance: f64) -> Value {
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
    for round in 0..=if smoke { 0 } else { 3 } {
        for sample in 0..if round == 0 { 1 } else { 10 } {
            for arm in if (round + sample) % 2 == 0 {
                [0, 1]
            } else {
                [1, 0]
            } {
                let started = Instant::now();
                let systems: Vec<_> = points
                    .iter()
                    .map(|ka| {
                        prep_with_budget(
                            &mesh,
                            &physics(*ka),
                            if arm == 1 { Some(&cs) } else { None },
                            aca_tolerance,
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
                rows.push(json!({"round":round,"sample":sample,"warmup":round==0,"arm":if arm==0 {"fresh_dense_rhs"}else{"reused_geometry_rhs_only"},
                "preparation_ms":preparation_ms,"certification_ms":certification_ms,"total_ms":preparation_ms+certification_ms,
                "operator_error":max_action_error,"rhs_error":max_rhs_error,"low_rank_blocks_sum":low_rank}));
            }
        }
    }
    json!({"task":"B5","mode":"preparation","N":n,"ka":ka,"frequency_count":3,"aca_tolerance":aca_tolerance,"geometry_setup_ms":geometry_setup_ms,
        "independent_reference_setup_ms":reference_setup_ms,"reference_scope":"same-policy independent full TBEM matrix; quadrature validated separately by B1",
        "baseline":"historical Hmatrix sweep: rebuild flat clusters and full discarded dense matrix for RHS at every frequency",
        "candidate":"immutable per-invocation flat geometry; fresh Hmatrix coefficients and RHS-only TBEM at every frequency",
        "target_operator_error":1e-3,"target_rhs_error":1e-12,"rows":rows})
}
fn sweep_study(
    subdivision: usize,
    ka: f64,
    count: usize,
    beta_scale: f64,
    physical_pair: bool,
) -> Value {
    let mesh = fixture(subdivision);
    let first = physics(ka).frequency;
    let frequencies: Vec<_> = (0..count)
        .map(|i| first * (1.0 + 0.06 * i as f64 / count.max(1) as f64))
        .collect();
    let mut rows = vec![];
    let mut reference: Option<Vec<Vec<C>>> = None;
    let arms = if physical_pair {
        vec![("fresh_zero", false, 0), ("warm_gcro_dr", true, 6)]
    } else {
        vec![
            ("fresh_zero", false, 0),
            ("warm_start", true, 0),
            ("gcro_dr", false, 6),
            ("warm_gcro_dr", true, 6),
        ]
    };
    for (name, warm, k) in arms {
        let config = FrequencySweepConfig {
            frequencies: frequencies.clone(),
            tolerance: 1e-8,
            max_iterations: 400,
            gmres_restart: 30,
            recycle_solution: warm,
            recycle_subspace_size: k,
            beta_scale,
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
                let field_started=Instant::now();
                let theta:Vec<_>=(0..19).map(|i|0.05+i as f64*(std::f64::consts::PI-0.1)/18.0).collect();
                let points:Vec<_>=theta.iter().map(|t|[2.4*t.sin(),0.0,2.4*t.cos()]).collect();
                let mut field_errors=Vec::new();let mut mie_changes=Vec::new();
                for (frequency,solution) in frequencies.iter().zip(&result.solutions) {
                    let p=PhysicsParams::new(*frequency,343.0,1.21,false);
                    let actual=sonium_bem::core::postprocess::pressure::compute_scattered_field_checked(
                        &points,&mesh.elements,&mesh.nodes,solution,None,&p,sonium_bem::core::types::BasisOrder::Constant,
                    ).unwrap();
                    let first=sonium_wave::analytical::try_sphere_scattering_3d(p.wave_number,0.2,40,vec![2.4],theta.clone()).unwrap();
                    let second=sonium_wave::analytical::try_sphere_scattering_3d(p.wave_number,0.2,80,vec![2.4],theta.clone()).unwrap();
                    mie_changes.push(relative(&first.pressure,&second.pressure));
                    let expected:Vec<_>=second.pressure.iter().zip(&points).map(|(value,x)|value-C::from_polar(1.0,x[2]*p.wave_number)).collect();
                    field_errors.push(relative(&actual,&expected));
                }
                let field_reference_ms=ms(field_started);
                rows.push(json!({"arm":name,"elapsed_ms":ms(started),"assembly_ms":result.assembly_times.iter().sum::<f64>()*1e3,
                    "solve_certification_ms":result.solve_times.iter().sum::<f64>()*1e3,"iterations":result.iteration_counts,
                    "independent_residuals":result.exact_relative_residuals,"operator_errors":result.operator_accuracy_errors,
                    "fresh_solution_errors":errors,"subspace_frequency_eligibility":result.recycled_subspace_eligible,"passed":passed,
                    "passed_scope":"numerical/operator/parity only; physical field acceptance is separate",
                    "field_relative_complex_errors":field_errors,"mie_reference_changes":mie_changes,"field_reference_ms":field_reference_ms,
                    "physical_passed":field_errors.iter().all(|e|e.is_finite()&&*e<=1e-2)&&mie_changes.iter().all(|e|e.is_finite()&&*e<=1e-11)}));
                if reference.is_none() {reference=Some(result.solutions);}
            }
        }
    }
    json!({"task":"B5","mode":"frequency_sweep","N":mesh.elements.len(),"ka_start":ka,"frequency_count":count,"beta_scale":beta_scale,
        "timing_scope":"single diagnostic workflow, not controlled performance promotion","rows":rows})
}
fn derivative_study(subdivision: usize, ka: f64, impedance_law: bool) -> Value {
    let mut mesh = fixture(subdivision);
    let admittance = C::new(0.001, 0.002);
    let law_slope = 1.5;
    if impedance_law {
        for e in &mut mesh.elements {
            e.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
                velocity: vec![C::default()],
                admittance,
            };
        }
    }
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
    // For the declared Y(k)=Y0[1+a(k-k0)/k0], the matrix is affine in Y.
    // Its exact partial-Y action is obtained from the difference with Y=0;
    // this supplies the material-law chain term omitted by fixed-Y derivatives.
    let zero_mesh = fixture(subdivision);
    let law_terms: Vec<Vec<C>> = xs
        .iter()
        .zip(&values)
        .map(|(x, value)| {
            let zero =
                apply_tbem_stabilized_exact(&zero_mesh.elements, &zero_mesh.nodes, &p, 1.0, 4.0, x)
                    .unwrap();
            value
                .iter()
                .zip(zero)
                .map(|(a, b)| {
                    if impedance_law {
                        (a - b) * (law_slope / p.wave_number)
                    } else {
                        C::default()
                    }
                })
                .collect()
        })
        .collect();
    let schedule = |p: &PhysicsParams| -> Vec<_> {
        mesh.elements
            .iter()
            .map(|e| {
                let q = sonium_bem::core::integration::singular::QuadratureParams::for_ka(
                    p.wave_number * e.area.sqrt(),
                );
                [
                    q.edge_gauss_order,
                    q.subelement_gauss_order,
                    q.edge_sections,
                    q.subtriangles_per_section,
                ]
            })
            .collect()
    };
    let setup_ms = ms(start);
    let mut rows = vec![];
    for delta in [1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.2] {
        let next = physics(ka * (1.0 + delta));
        let minus = physics(ka * (1.0 - delta));
        let dk = next.wave_number - p.wave_number;
        let start = Instant::now();
        let mut errors = vec![];
        let mut fd_errors = vec![];
        let mut omitted_law_errors = vec![];
        let mut upper_mesh = mesh.clone();
        let mut lower_mesh = mesh.clone();
        if impedance_law {
            for e in &mut upper_mesh.elements {
                e.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
                    velocity: vec![C::default()],
                    admittance: admittance * (1.0 + law_slope * delta),
                };
            }
            for e in &mut lower_mesh.elements {
                e.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
                    velocity: vec![C::default()],
                    admittance: admittance * (1.0 - law_slope * delta),
                };
            }
        }
        for (((x, base), derivative), law) in
            xs.iter().zip(&values).zip(&derivatives).zip(&law_terms)
        {
            let actual =
                apply_tbem_stabilized_exact(&upper_mesh.elements, &mesh.nodes, &next, 1.0, 4.0, x)
                    .unwrap();
            let lower =
                apply_tbem_stabilized_exact(&lower_mesh.elements, &mesh.nodes, &minus, 1.0, 4.0, x)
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
            omitted_law_errors.push(relative(&approximation, &actual));
            let full_derivative: Vec<_> = derivative.iter().zip(law).map(|(d, l)| d + l).collect();
            let full_approximation: Vec<_> = base
                .iter()
                .zip(&full_derivative)
                .map(|(a, d)| a + dk * d)
                .collect();
            errors.push(relative(&full_approximation, &actual));
            fd_errors.push(relative(&full_derivative, &fd));
        }
        rows.push(json!({"relative_k_step":delta,"taylor_action_errors":errors,"central_difference_errors":fd_errors,"omitted_material_law_taylor_errors":omitted_law_errors,
            "upper_schedule_changed":schedule(&next)!=schedule(&p),"lower_schedule_changed":schedule(&minus)!=schedule(&p),
            "certification_ms":ms(start),"accepted_at_1e_minus_4":errors.iter().all(|e|*e<=1e-4)}));
    }
    json!({"task":"B5","mode":"derivative_trust_region","N":n,"ka":ka,"setup_ms":setup_ms,
        "reference":"actual newly assembled full TBEM action, not Taylor action",
        "included_dependence":"kernel, hypersingular terms, beta(k), pressure factor; fixed geometry and fixed boundary coefficients",
        "impedance_law":if impedance_law {"Y(k)=Y0*(1+1.5*(k-k0)/k0),Y0=0.001+0.002i; full affine-Y chain term included"}else{"rigid, no admittance"},
        "excluded_updates":"no arbitrary material law inferred; no Taylor coefficients promoted to production; adaptive route/rank changes certified against actual new operator",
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
    // All arms receive resident RHS data. Retaining one allocation per scalar
    // column avoids charging extra host uploads only to scalar execution.
    let rhs_setup_start = Instant::now();
    let mut columns = (0..width)
        .map(|_| pool.try_alloc::<C>(n))
        .collect::<Result<Vec<_>, _>>()?;
    for (values, column) in host.chunks(n).zip(&mut columns) {
        pool.backend().try_copy_h2d(values, column.raw_mut())?;
    }
    pool.backend().try_synchronize()?;
    let resident_rhs_setup_ms = ms(rhs_setup_start);
    let mut rows = vec![];
    for round in 0..=if smoke { 0 } else { 3 } {
        for sample in 0..if round == 0 { 1 } else { 10 } {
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
                        let report =
                            session.solve_device(columns[col].raw(), DeviceInitialGuess::Zero)?;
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
                rows.push(json!({"round":round,"sample":sample,"warmup":round==0,"arm":(["legacy_independent","packed_independent","packed_block"][arm]),
                "solve_download_ms":solve_download_ms,"certification_ms":certification_ms,"total_ms":solve_download_ms+certification_ms,
                "iterations":iterations,"independent_residuals":residuals,"launches":after.kernel_launches,"syncs":after.synchronization_calls,
                "h2d_bytes":after.transfer.h2d_bytes,"d2h_bytes":after.transfer.d2h_bytes,"allocations":after.allocation_operations}));
            }
        }
    }
    Ok(
        json!({"task":"B5","mode":"native_sources","N":n,"ka":ka,"nrhs":width,"source_rank_upper_bound":4,
        "source_scope":"physical plane waves in four directions with correlated amplitudes; every seventeenth RHS zero",
        "legacy_setup_ms":legacy_setup_ms,"packed_setup_ms":packed_setup_ms,"resident_rhs_setup_ms":resident_rhs_setup_ms,
        "resident_rhs_scope":"identical preuploaded RHS data for every arm; scalar column and block buffers retained outside warm timings",
        "independent_reference_setup_ms":reference_setup_ms,
        "low_rank_blocks":packed.low_rank_blocks(),"peak_device_bytes":pool.high_water_bytes(),
        "peak_device_bytes_scope":"combined retained legacy+packed sessions and all requested block scratch; not isolated per arm","independent_residual_scope":"full independently assembled CPU TBEM matrix for every RHS; cold reference preparation reported",
        "physical_field_error":null,"physical_field_error_reason":"B5 isolates repeated source solve; B7 and B6 report independently analytic whole-workflow fields",
        "rows":rows}),
    )
}
fn reciprocity_study(subdivision: usize, ka: f64) -> Result<Value, Box<dyn std::error::Error>> {
    use sonium_bem::core::bem_solver::{BemProblem, BemSolver, SolverMethod};
    let mesh = fixture(subdivision);
    let p = physics(ka);
    let sources = [[0.7, 0.21, 0.19], [-0.31, 0.83, 0.37]];
    let mut measured = Vec::new();
    let started = Instant::now();
    for index in 0..2 {
        let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, p.frequency, 343.0, 1.21)?;
        problem.mesh = mesh.clone();
        problem.incident_field = IncidentField::PointSource {
            position: sources[index],
            strength: C::new(1.0, 0.0),
        };
        let solution = BemSolver::new()
            .with_assembly_method(AssemblyMethod::Tbem)
            .with_solver_method(SolverMethod::Direct)
            .with_tolerance(1e-9)
            .solve(&problem)?;
        let value = solution.evaluate_pressure_field_checked(&[sources[1 - index]])?[0].p_total;
        measured.push(value);
    }
    let error =
        (measured[0] - measured[1]).norm() / measured[0].norm().max(measured[1].norm()).max(1e-30);
    Ok(
        json!({"task":"B5","mode":"physical_reciprocity","N":mesh.elements.len(),"ka":ka,
        "source_positions":sources,"pressures":measured,"relative_source_receiver_swap_error":error,
        "scope":"equal-strength monopole Green functions in exterior reciprocal homogeneous fluid with rigid stationary sphere; actual total-pressure observations after source/receiver exchange",
        "passed_1e_minus_2":error<=1e-2,"total_ms":ms(started),
        "promotion":"diagnostic reciprocity evidence only; collocation matrix symmetry is not assumed and no physical source-role rewrite enabled"}),
    )
}

#[cfg(feature = "cuda")]
fn pipeline_study(
    subdivision: usize,
    ka: f64,
    count: usize,
) -> Result<Value, Box<dyn std::error::Error>> {
    use sonium_compute::{
        Backend, CudaBackend, CudaBuffer, DevicePreconditioner, MemoryPool, MemoryPoolConfig,
    };
    use sonium_solvers::iterative::{BackendKrylovConfig, DeviceGmresSession, DeviceInitialGuess};
    struct Identity;
    impl DevicePreconditioner<CudaBackend, C> for Identity {
        fn apply(&self, b: &CudaBackend, r: &CudaBuffer<C>, z: &mut CudaBuffer<C>) {
            b.copy_d2d(r, z);
        }
        fn try_apply(
            &self,
            b: &CudaBackend,
            r: &CudaBuffer<C>,
            z: &mut CudaBuffer<C>,
        ) -> sonium_compute::BackendResult<()> {
            b.try_copy_d2d(r, z)
        }
    }
    let mesh = fixture(subdivision);
    let n = mesh.elements.len();
    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(2 << 30))?;
    let mut krylov = DeviceGmresSession::try_new(&pool, n)?;
    krylov.try_reserve_cycle(30)?;
    let mut rhs_device = pool.try_alloc::<C>(n)?;
    let controls = BackendKrylovConfig {
        restart: 30,
        max_iterations: 400,
        tolerance: 1e-8,
        require_native: true,
        ..Default::default()
    };
    let centers: Vec<_> = mesh.elements.iter().map(|e| e.center).collect();
    let normals: Vec<_> = mesh.elements.iter().map(|e| e.normal).collect();
    let prepare = |index: usize, cs: &[Cluster]| {
        let p = physics(ka * (1.0 + 0.06 * index as f64 / count as f64));
        let (h, mut rhs) = prep(&mesh, &p, Some(cs));
        for (value, incident) in
            rhs.iter_mut()
                .zip(IncidentField::plane_wave_z().compute_rhs_with_beta(
                    &centers,
                    &normals,
                    &p,
                    p.burton_miller_beta_scaled(4.0),
                ))
        {
            *value += incident;
        }
        (h, rhs, p)
    };
    let mut rows = Vec::new();
    for pipelined in [false, true] {
        let start = Instant::now();
        let cs = clusters(&mesh.elements);
        let mut residuals = Vec::new();
        let mut device_ms = 0.0;
        let mut certification_ms = 0.0;
        let mut iterations = Vec::new();
        let mut consume = |(h, rhs, p): (HMatrix, Vec<C>, PhysicsParams)| -> Result<(), String> {
            let start = Instant::now();
            let operator = h
                .try_to_cuda_batched(pool.clone())
                .map_err(|e| e.to_string())?;
            pool.backend()
                .try_copy_h2d(&rhs, rhs_device.raw_mut())
                .map_err(|e| e.to_string())?;
            let status = krylov
                .solve(
                    &operator,
                    &Identity,
                    rhs_device.raw(),
                    DeviceInitialGuess::Zero,
                    &controls,
                    None,
                )
                .map_err(|e| e.to_string())?;
            if !status.converged {
                return Err(format!("pipeline GMRES failed: {status:?}"));
            }
            let mut x = vec![C::default(); n];
            pool.backend()
                .try_copy_d2h(krylov.solution().ok_or("missing solution")?, &mut x)
                .map_err(|e| e.to_string())?;
            pool.backend()
                .try_synchronize()
                .map_err(|e| e.to_string())?;
            device_ms += ms(start);
            iterations.push(status.iterations);
            let start = Instant::now();
            let action =
                apply_tbem_stabilized_exact(&mesh.elements, &mesh.nodes, &p, 1.0, 4.0, &x)?;
            residuals.push(relative(&action, &rhs));
            certification_ms += ms(start);
            Ok(())
        };
        if pipelined {
            std::thread::scope(|scope| -> Result<(), String> {
                let (send, receive) = std::sync::mpsc::sync_channel(1);
                let producer = scope.spawn(move || {
                    for index in 0..count {
                        if send.send(prepare(index, &cs)).is_err() {
                            break;
                        }
                    }
                });
                for _ in 0..count {
                    consume(receive.recv().map_err(|e| e.to_string())?)?;
                }
                drop(receive);
                producer
                    .join()
                    .map_err(|_| "preparation worker panicked".to_string())?;
                Ok(())
            })?;
        } else {
            for index in 0..count {
                consume(prepare(index, &cs))?;
            }
        }
        rows.push(json!({"arm":if pipelined {"bounded_cpu_prepare_gpu_solve_pipeline"}else{"sequential_prepare_gpu_solve"},
            "total_ms":ms(start),"device_prepare_solve_download_ms":device_ms,"certification_ms":certification_ms,
            "independent_residuals":residuals,"iterations":iterations,"passed":residuals.iter().all(|r|*r<=1e-3)}));
    }
    Ok(
        json!({"task":"B5","mode":"bounded_frequency_pipeline","N":n,"frequency_count":count,"ka_start":ka,
        "queue_capacity":1,"maximum_live_host_operators":3,"mutable_device_solve_workspaces":1,
        "dependency":"independent future numeric preparation only; no warm-start or recycled-subspace dependency reordered",
        "timing_scope":"single bounded prototype, not controlled promotion; extra thread shares recorded two-core affinity",
        "rows":rows}),
    )
}
pub(crate) fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let mode = args.get(1).map_or("prep", String::as_str);
    let subdivision: usize = args.get(2).map_or("1", String::as_str).parse()?;
    if subdivision > 3 {
        return Err("bounded study requires subdivision<=3".into());
    }
    let ka: f64 = if args.get(3).is_some_and(|a| a == "schedule") {
        0.3 * 0.2 / fixture(subdivision).elements[0].area.sqrt()
    } else {
        args.get(3).map_or("0.5", String::as_str).parse()?
    };
    let count: usize = args.get(4).map_or("10", String::as_str).parse()?;
    let smoke = args.iter().any(|a| a == "smoke");
    if subdivision > 3
        || !ka.is_finite()
        || !(1e-8..=50.0).contains(&ka)
        || count == 0
        || count > 100
    {
        return Err("bounded study parameter out of range".into());
    }
    let mut result = match mode {
        "prep" => prep_study(subdivision, ka, smoke, 1e-4),
        "prep_current" => prep_study(subdivision, ka, smoke, 1e-9),
        "sweep" => sweep_study(subdivision, ka, count, 4.0, false),
        "sweep_physical" => sweep_study(subdivision, ka, count, 0.2, true),
        "derivative" => derivative_study(subdivision, ka, false),
        "derivative_impedance" => derivative_study(subdivision, ka, true),
        "reciprocity" => reciprocity_study(subdivision, ka)?,
        #[cfg(feature = "cuda")]
        "pipeline" => pipeline_study(subdivision, ka, count)?,
        #[cfg(feature = "cuda")]
        "sources" => source_study(subdivision, ka, count, smoke)?,
        _ => return Err("unknown study mode or required CUDA feature missing".into()),
    };
    use sha2::{Digest, Sha256};
    let mesh = fixture(subdivision);
    let mut geometry = Sha256::new();
    for node in &mesh.nodes {
        for x in node {
            geometry.update(x.to_le_bytes());
        }
    }
    for element in &mesh.elements {
        for i in &element.connectivity {
            geometry.update((*i as u64).to_le_bytes());
        }
        for x in element
            .center
            .into_iter()
            .chain(element.normal)
            .chain([element.area])
        {
            geometry.update(x.to_le_bytes());
        }
    }
    let p = physics(ka);
    let mut kh: Vec<_> = mesh
        .elements
        .iter()
        .map(|e| p.wave_number * e.area.sqrt())
        .collect();
    kh.sort_by(f64::total_cmp);
    let mut extent = [0.0_f64; 3];
    for axis in 0..3 {
        extent[axis] = mesh
            .nodes
            .iter()
            .map(|x| x[axis])
            .fold(f64::NEG_INFINITY, f64::max)
            - mesh
                .nodes
                .iter()
                .map(|x| x[axis])
                .fold(f64::INFINITY, f64::min);
    }
    result["kD_bounding_box_upper_bound"] =
        json!(p.wave_number * extent.iter().map(|x| x * x).sum::<f64>().sqrt());
    result["kh_summary"] = json!({"min":kh[0],"median":kh[kh.len()/2],"max":kh[kh.len()-1]});
    result["formulation"] =
        json!("direct Burton-Miller, exp(-i omega t), outgoing exp(i k r)/(4 pi r)");
    result["basis"] = json!("constant discontinuous Tri3");
    result["geometry_order"] = json!(1);
    result["dtype"] = json!("complex64 (two f64 components)");
    result["backend"] = json!(if mode == "sources" || mode == "pipeline" {
        "native CUDA"
    } else {
        "CPU"
    });
    result["peak_host_bytes"] = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<u64>().ok())
                .map(|kb| json!(kb * 1024))
        })
        .unwrap_or(Value::Null);
    result["peak_host_bytes_scope"] = json!(
        "whole process including all arms and independent reference storage; not isolated per arm"
    );
    result["geometry_hash"] = json!(format!("{:x}", geometry.finalize()));
    result["parameter_hash"] = json!(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&args[1..])?)
    ));
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
