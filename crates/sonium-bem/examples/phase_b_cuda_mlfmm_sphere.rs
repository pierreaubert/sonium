//! Compare end-to-end CPU and retained CUDA MLFMM solves on a physical sphere.
//!
//! Set `PHASE_B_MLFMM_THETA=201` and `PHASE_B_MLFMM_PHI=250` for exactly
//! 100,000 Tri3 panels. `PHASE_B_MLFMM_CPU_ONLY=1` records a bounded CPU
//! preflight. Set `PHASE_B_MLFMM_BATCHED=1` to measure packed device actions
//! with shared translation diagonals. Build with `--features cuda`.

// Rust guideline compliant 2026-10-09

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    use sonium_bem::core::bem_solver::{
        AssemblyMethod, BemPreconditioner, BemProblem, BemSolver, CudaMlfmmPreconditioner,
        SolverMethod,
    };
    use sonium_bem::core::mesh::generators::generate_sphere_mesh;
    use sonium_compute::{
        CudaBackend, CudaMlfmmCoefficientPrecision, MemoryPool, MemoryPoolConfig,
    };
    use sonium_solvers::iterative::DeviceInitialGuess;
    use std::time::Instant;

    let theta = std::env::var("PHASE_B_MLFMM_THETA")
        .unwrap_or_else(|_| "21".into())
        .parse::<usize>()?;
    let phi = std::env::var("PHASE_B_MLFMM_PHI")
        .unwrap_or_else(|_| "25".into())
        .parse::<usize>()?;
    // These bounds cover the 100k-panel acceptance case without accidental
    // million-panel allocations in a benchmark command.
    if !(3..=201).contains(&theta) || !(3..=250).contains(&phi) {
        return Err("sphere resolution must satisfy 3<=theta<=201 and 3<=phi<=250".into());
    }
    let frequency_hz = std::env::var("PHASE_B_MLFMM_FREQUENCY_HZ")
        .unwrap_or_else(|_| "200".into())
        .parse::<f64>()?;
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err("frequency must be finite and positive".into());
    }
    let cpu_only = std::env::var("PHASE_B_MLFMM_CPU_ONLY").is_ok_and(|value| value == "1");
    let cpu_mass_preconditioner =
        std::env::var("PHASE_B_MLFMM_CPU_MASS_PRECONDITIONER").is_ok_and(|value| value == "1");
    let batched = std::env::var("PHASE_B_MLFMM_BATCHED").is_ok_and(|value| value == "1");
    let precision = match std::env::var("PHASE_B_MLFMM_COEFFICIENTS").as_deref() {
        Ok("f32") if batched => CudaMlfmmCoefficientPrecision::F32,
        Err(_) | Ok("f64") => CudaMlfmmCoefficientPrecision::F64,
        _ => return Err("coefficient storage must be f64, or f32 with batched execution".into()),
    };
    let tree_only = std::env::var("PHASE_B_MLFMM_TREE_ONLY").is_ok_and(|value| value == "1");
    let output = std::env::var("PHASE_B_MLFMM_OUTPUT")
        .unwrap_or_else(|_| "target/phase-b-cuda-mlfmm-sphere.json".into());

    let mesh_started = Instant::now();
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.5, frequency_hz, 343.0, 1.21)?;
    problem.mesh = generate_sphere_mesh(0.5, theta, phi);
    let mesh_seconds = mesh_started.elapsed().as_secs_f64();
    let panels = problem.mesh.elements.len();
    let solver = BemSolver {
        solver_method: SolverMethod::Gmres,
        assembly_method: AssemblyMethod::Mlfmm,
        tolerance: 1e-6,
        max_iterations: 600,
        gmres_restart: 60,
        compressed_exact_residual_dof_limit: 0,
        preconditioner: if cpu_mass_preconditioner {
            BemPreconditioner::SurfaceMassLumped
        } else {
            BemPreconditioner::None
        },
        ..BemSolver::default()
    };

    if tree_only {
        use sonium_bem::core::assembly::mlfmm::build_cluster_tree;

        let tree_started = Instant::now();
        let levels = build_cluster_tree(&problem.mesh.elements, 32, &problem.physics);
        let tree_seconds = tree_started.elapsed().as_secs_f64();
        let leaf_level = levels.last().ok_or("MLFMM tree has no levels")?;
        let leaves = &leaf_level.clusters;
        let near_entries: u64 = leaves
            .iter()
            .map(|cluster| {
                let rows = cluster.element_indices.len() as u64;
                rows * rows
                    + cluster
                        .near_clusters
                        .iter()
                        .map(|&neighbor| rows * leaves[neighbor].element_indices.len() as u64)
                        .sum::<u64>()
            })
            .sum();
        let far_diagonal_entries: u64 = levels
            .iter()
            .map(|level| {
                let directions = (level.theta_points * level.phi_points) as u64;
                level
                    .clusters
                    .iter()
                    .map(|cluster| cluster.far_clusters.len() as u64 * directions)
                    .sum::<u64>()
            })
            .sum();
        // A fixed displacement at the same level produces an identical M2L
        // diagonal. Other displacements may also round to the same values.
        let mut shared_far_bytes = 0_u64;
        for level in &levels {
            let mut displacements = std::collections::HashSet::new();
            for c in &level.clusters {
                for &neighbor in &c.far_clusters {
                    let other = &level.clusters[neighbor];
                    let delta: [u64; 3] =
                        std::array::from_fn(|axis| (c.center[axis] - other.center[axis]).to_bits());
                    displacements.insert(delta);
                }
            }
            shared_far_bytes +=
                (displacements.len() * level.theta_points * level.phi_points) as u64 * 16;
        }
        let leaf_transfer_bytes =
            2 * panels as u64 * (leaf_level.theta_points * leaf_level.phi_points) as u64 * 16;
        let revision = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()?;
        let clean = std::process::Command::new("git")
            .args(["status", "--porcelain"])
            .output()?;
        let report = json!({
            "schema_version": 1,
            "kind": "phase_b_mlfmm_tree_storage_estimate",
            "diagnostic_only": true,
            "gpu_measurement": false,
            "solver_measurement": false,
            "panels": panels,
            "theta": theta,
            "phi": phi,
            "frequency_hz": frequency_hz,
            "mesh_seconds": mesh_seconds,
            "tree_seconds": tree_seconds,
            "tree_cluster_counts": levels.iter().map(|level| level.clusters.len()).collect::<Vec<_>>(),
            "leaf_near_directed_pairs": leaves.iter().map(|cluster| cluster.near_clusters.len() as u64).sum::<u64>(),
            "far_directed_pairs": levels.iter().flat_map(|level| &level.clusters).map(|cluster| cluster.far_clusters.len() as u64).sum::<u64>(),
            "near_complex_entries": near_entries,
            "near_coefficient_bytes_lower_bound": near_entries * 16,
            "far_diagonal_complex_entries": far_diagonal_entries,
            "far_diagonal_bytes_lower_bound": far_diagonal_entries * 16,
            "far_diagonal_bytes_lower_bound_scope": "unpacked CPU diagonals",
            "batched_far_diagonal_bytes_upper_bound": shared_far_bytes,
            "batched_leaf_transfer_bytes": leaf_transfer_bytes,
            "estimate_excludes": "indices, workspaces, preconditioner, temporary copies, and allocation overhead",
            "revision": String::from_utf8_lossy(&revision.stdout).trim(),
            "worktree_clean": clean.status.success() && clean.stdout.is_empty(),
            "rayon_threads": rayon::current_num_threads(),
        });
        std::fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
        println!("Wrote {output}");
        return Ok(());
    }

    eprintln!("CPU MLFMM solve: {panels} Tri3 panels at {frequency_hz} Hz");
    let cpu_started = Instant::now();
    let cpu_solution = solver.solve(&problem)?;
    let cpu_total_seconds = cpu_started.elapsed().as_secs_f64();
    let cpu_peak_rss_kib = process_peak_rss_kib();
    let revision = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()?;
    let clean = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()?;
    let source_revision = String::from_utf8_lossy(&revision.stdout).trim().to_owned();
    let worktree_clean = clean.status.success() && clean.stdout.is_empty();

    if cpu_only {
        let report = json!({
            "schema_version": 1,
            "kind": "phase_b_cpu_mlfmm_sphere_preflight",
            "diagnostic_only": true,
            "gpu_measurement": false,
            "physical_scope": "rigid-sphere scattering; non-synthetic Tri3 BEM matrix",
            "panels": panels,
            "theta": theta,
            "phi": phi,
            "frequency_hz": frequency_hz,
            "mesh_seconds_outside_timing": mesh_seconds,
            "cpu_total_seconds": cpu_total_seconds,
            "cpu_preconditioner": if cpu_mass_preconditioner { "surface_mass_lumped" } else { "default_nearfield_ilu" },
            "cpu_peak_rss_kib": cpu_peak_rss_kib,
            "revision": source_revision,
            "worktree_clean": worktree_clean,
            "rayon_threads": rayon::current_num_threads(),
        });
        std::fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
        println!("Wrote {output}");
        return Ok(());
    }

    eprintln!("CUDA MLFMM solve: {panels} Tri3 panels at {frequency_hz} Hz");
    let gpu_started = Instant::now();
    let pool_cap = std::env::var("PHASE_B_MLFMM_DEVICE_CAP_BYTES")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        pool_cap.map(MemoryPoolConfig::with_cap).unwrap_or_default(),
    )?;
    let backend_init_seconds = gpu_started.elapsed().as_secs_f64();
    let stats_before = pool.backend().begin_runtime_stats();
    let setup_started = Instant::now();
    let mut session = if batched {
        solver.prepare_cuda_mlfmm_batched_with_precision(
            &problem,
            &pool,
            CudaMlfmmPreconditioner::LeafBlockJacobi,
            32,
            precision,
        )
    } else {
        solver.prepare_cuda_mlfmm(&problem, &pool, CudaMlfmmPreconditioner::LeafBlockJacobi)
    }.inspect_err(|_| {
        let stats = pool.backend().runtime_stats_since(stats_before);
        eprintln!("CPU wall {cpu_total_seconds:.3} s, CUDA preparation {:.3} s, pool high water {} bytes, H2D {} bytes, process VmHWM {:?} KiB",
            setup_started.elapsed().as_secs_f64(), pool.high_water_bytes(), stats.transfer.h2d_bytes, process_peak_rss_kib());
    })?;
    let setup_seconds = setup_started.elapsed().as_secs_f64();
    let solve_started = Instant::now();
    let solve = session.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
    let solve_seconds = solve_started.elapsed().as_secs_f64();
    let download_started = Instant::now();
    let gpu_solution = session.download_solution()?;
    let download_seconds = download_started.elapsed().as_secs_f64();
    let gpu_total_seconds = gpu_started.elapsed().as_secs_f64();
    let relative_l2 = relative_l2(
        &gpu_solution.surface_pressure,
        &cpu_solution.surface_pressure,
    );
    let parity_passed = relative_l2.is_finite()
        && relative_l2 <= 1e-5
        && solve.mlfmm_relative_residual.is_finite()
        && solve.mlfmm_relative_residual <= 1e-6;
    let stats = pool.backend().runtime_stats_since(stats_before);
    let report = json!({
        "schema_version": 1,
        "kind": "phase_b_cuda_mlfmm_rigid_sphere_comparison",
        "diagnostic_only": true,
        "product_speaker_evidence": false,
        "physical_scope": "rigid-sphere scattering; non-synthetic Tri3 BEM matrix",
        "cpu_cuda_surface_parity_passed": parity_passed,
        "panels": panels,
        "theta": theta,
        "phi": phi,
        "frequency_hz": frequency_hz,
        "mesh_seconds_outside_timing": mesh_seconds,
        "cpu_total_seconds": cpu_total_seconds,
        "cpu_preconditioner": if cpu_mass_preconditioner { "surface_mass_lumped" } else { "default_nearfield_ilu" },
        "gpu_preconditioner": "leaf_block_jacobi",
        "gpu_batched_execution": session.batched_execution_enabled(),
        "gpu_coefficient_precision": format!("{precision:?}"),
        "device_pool_cap_bytes": pool_cap,
        "device_pool_high_water_bytes": pool.high_water_bytes(),
        "host_f64_mlfmm_corrections": solve.host_mlfmm_corrections,
        "host_f64_mlfmm_relative_residual": solve.host_mlfmm_relative_residual,
        "gpu_total_seconds_including_backend_init": gpu_total_seconds,
        "gpu_backend_init_seconds": backend_init_seconds,
        "gpu_host_build_and_upload_seconds": setup_seconds,
        "gpu_solve_seconds": solve_seconds,
        "gpu_download_seconds": download_seconds,
        "gpu_iterations": solve.iterations,
        "gpu_mlfmm_relative_residual": solve.mlfmm_relative_residual,
        "cpu_gpu_surface_relative_l2": relative_l2,
        "h2d_bytes": stats.transfer.h2d_bytes,
        "d2h_bytes": stats.transfer.d2h_bytes,
        "device_allocation_operations": stats.allocation_operations,
        "device_live_allocation_bytes": stats.live_allocation_bytes,
        "cpu_peak_rss_kib": cpu_peak_rss_kib,
        "cumulative_process_peak_rss_kib": process_peak_rss_kib(),
        "revision": source_revision,
        "worktree_clean": worktree_clean,
        "rayon_threads": rayon::current_num_threads(),
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
    if !parity_passed {
        return Err(format!(
            "MLFMM parity or residual failed: relative L2 {relative_l2:.3e}, residual {:.3e}",
            solve.mlfmm_relative_residual
        )
        .into());
    }
    println!("Wrote {output}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn relative_l2(a: &[num_complex::Complex64], b: &[num_complex::Complex64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let difference = a
        .iter()
        .zip(b)
        .map(|(actual, expected)| (actual - expected).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let reference = b.iter().map(|value| value.norm_sqr()).sum::<f64>().sqrt();
    difference / reference.max(f64::MIN_POSITIVE)
}

#[cfg(feature = "cuda")]
fn process_peak_rss_kib() -> Option<usize> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("phase_b_cuda_mlfmm_sphere requires --features cuda");
    std::process::exit(2);
}
