//! Matched-policy native CUDA chart-to-system assembly comparison.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use sonium_bem::core::assembly::tbem::{
        CudaTbemAssemblyWorkspace, build_tbem_system_with_beta_parallel,
    };
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use std::time::Instant;

    let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(1 << 30))?;
    let backend = pool.backend();
    let mut rows = Vec::new();
    for subdivision in [1, 2] {
        let mesh = generate_icosphere_mesh(1.0, subdivision);
        let mut elements = mesh.elements.clone();
        for (i, element) in elements.iter_mut().enumerate() {
            element.dof_addresses = vec![i];
            element.boundary_condition = match i % 3 {
                0 => BoundaryCondition::Pressure(vec![Complex64::new(0.2, -0.1)]),
                1 => BoundaryCondition::Velocity(vec![Complex64::new(0.01, 0.02)]),
                _ => BoundaryCondition::VelocityWithAdmittance {
                    velocity: vec![Complex64::new(0.01, -0.01)],
                    admittance: Complex64::new(0.001, 0.002),
                },
            };
        }
        for k in [1.0e-8, 0.05, 0.5, 5.0, 25.0] {
            let physics =
                PhysicsParams::new(k * 343.0 / (2.0 * std::f64::consts::PI), 343.0, 1.21, false);
            let beta = physics.burton_miller_beta();
            let start = Instant::now();
            let mut baseline =
                CudaTbemAssemblyWorkspace::new(&elements, &mesh.nodes, &physics, backend)?;
            backend.try_synchronize()?;
            let baseline_setup_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let mut candidate =
                CudaTbemAssemblyWorkspace::new(&elements, &mesh.nodes, &physics, backend)?;
            candidate.try_enable_fused_assembly(pool.clone())?;
            backend.try_synchronize()?;
            let candidate_setup_ms = start.elapsed().as_secs_f64() * 1e3;
            let n = elements.len();
            let cpu = build_tbem_system_with_beta_parallel(&elements, &mesh.nodes, &physics, beta);
            let mut bm = vec![Complex64::default(); n * n];
            let mut cm = bm.clone();
            let mut br = vec![Complex64::default(); n];
            let mut cr = br.clone();
            for (workspace, matrix, rhs) in [
                (&mut baseline, &mut bm, &mut br),
                (&mut candidate, &mut cm, &mut cr),
            ] {
                let system =
                    workspace.assemble_device(&elements, &mesh.nodes, &physics, beta, backend)?;
                backend.try_copy_d2h(system.matrix(), matrix)?;
                backend.try_copy_d2h(system.rhs(), rhs)?;
            }
            let norm = |x: &[Complex64]| x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            let relative = |x: &[Complex64], y: &[Complex64]| {
                norm(&x.iter().zip(y).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm(y).max(1e-300)
            };
            let matrix_error = relative(&cm, &bm);
            let rhs_error = relative(&cr, &br);
            let cpu_matrix: Vec<_> = (0..n * n).map(|i| cpu.matrix[[i % n, i / n]]).collect();
            let cpu_error = relative(&cm, &cpu_matrix);
            assert!(
                matrix_error < 1e-11 && rhs_error < 1e-11,
                "same-policy parity {matrix_error}/{rhs_error}"
            );
            assert!(cpu_error < 1e-9, "CPU current-policy parity {cpu_error}");
            for _ in 0..3 {
                baseline.assemble_device(&elements, &mesh.nodes, &physics, beta, backend)?;
                candidate.assemble_device(&elements, &mesh.nodes, &physics, beta, backend)?;
            }
            let mut runtime_arms = Vec::new();
            for (arm, workspace) in [("baseline", &mut baseline), ("candidate", &mut candidate)] {
                let before = backend.begin_runtime_stats();
                workspace.assemble_device(&elements, &mesh.nodes, &physics, beta, backend)?;
                backend.try_synchronize()?;
                let stats = backend.runtime_stats_since(before);
                runtime_arms.push(
                    serde_json::json!({"arm":arm,"launches":stats.kernel_launches,
                    "syncs":stats.synchronization_calls,"h2d_bytes":stats.transfer.h2d_bytes,
                    "d2h_bytes":stats.transfer.d2h_bytes,"allocations":stats.allocation_operations,
                    "combined_retained_live_device_bytes":stats.live_allocation_bytes,
                    "combined_retained_peak_device_bytes":stats.allocation_high_water_bytes}),
                );
            }
            let before = backend.begin_runtime_stats();
            let mut samples = Vec::new();
            for round in 0..3 {
                for sample in 0..10 {
                    let mut pair = [0.0; 2];
                    for order in 0..2 {
                        let which = (order + sample + round) % 2;
                        let workspace = if which == 0 {
                            &mut baseline
                        } else {
                            &mut candidate
                        };
                        let start = Instant::now();
                        workspace.assemble_device(
                            &elements,
                            &mesh.nodes,
                            &physics,
                            beta,
                            backend,
                        )?;
                        backend.try_synchronize()?;
                        pair[which] = start.elapsed().as_secs_f64() * 1e3;
                    }
                    samples.push(serde_json::json!({"round":round,"sample":sample,"baseline_ms":pair[0],"candidate_ms":pair[1]}));
                }
            }
            let stats = backend.runtime_stats_since(before);
            assert_eq!(stats.allocation_operations, 0);
            rows.push(serde_json::json!({
                "task":"B1","N":n,"kD":2.0*k,"basis":"constant Tri3","geometry_order":1,
                "geometry":"radius-one icosphere","backend":"cuda native","dtype":"c64",
                "formulation":"production mixed-BC Burton-Miller","baseline_setup_ms":baseline_setup_ms,
                "candidate_setup_ms":candidate_setup_ms,"matrix_error":matrix_error,"rhs_error":rhs_error,
                "current_policy_cpu_matrix_error":cpu_error,"independent_residual_scope":"current-policy matrix parity; no physical-field accuracy claim",
                "quadrature_pairs":candidate.quadrature_pair_count(),"shared_chart_samples":candidate.quadrature_sample_count(),
                "additional_device_bytes":n*n*16,"warm_allocations":stats.allocation_operations,
                "timing_scope":"checked numeric assembly plus stream synchronization; excludes setup/reference/download",
                "runtime_arms":runtime_arms,"samples":samples,"automatic_dispatch":false
            }));
            eprintln!(
                "B1 n={n} kD={} parity={matrix_error:e}/{rhs_error:e} cpu={cpu_error:e}",
                2.0 * k
            );
        }
    }
    let result = serde_json::json!({"schema":"sonium.cuda2-bem.b1/v1","rows":rows});
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    panic!("This benchmark requires --features cuda and native CUDA execution");
}
