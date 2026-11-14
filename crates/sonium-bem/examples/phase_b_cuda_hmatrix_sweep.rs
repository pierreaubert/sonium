//! End-to-end CPU/CUDA compressed BEM sweep on a physical rigid sphere.
//!
//! This size-matched probe does not represent prescribed speaker drivers.
//! Run with `--features cuda`; set `PHASE_B_GPU_SUBDIV=5` for 20,480 panels.
//! Set `PHASE_B_GPU_FACE_RES=130` for a 101,400-panel cubed sphere.
//! Set `PHASE_B_GPU_CPU_ONLY=1` to preflight CPU feasibility without a GPU.
//! Set `PHASE_B_GPU_PACKED=1` for packed device H-matrix execution.

// Rust guideline compliant 2026-10-09

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    use sonium_bem::core::bem_solver::{
        AssemblyMethod, BemProblem, BemSolver, CudaHMatrixBemSession, CudaHMatrixPreconditioner,
        SolverMethod,
    };
    use sonium_bem::core::mesh::generators::{
        generate_cubed_sphere_quad_mesh, generate_icosphere_mesh,
    };
    use sonium_bem::core::types::PhysicsParams;
    use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    use std::time::Instant;

    let subdiv: usize = std::env::var("PHASE_B_GPU_SUBDIV")
        .unwrap_or_else(|_| "4".into())
        .parse()?;
    if !(3..=5).contains(&subdiv) {
        return Err("PHASE_B_GPU_SUBDIV must be 3, 4, or 5".into());
    }
    let face_resolution = std::env::var("PHASE_B_GPU_FACE_RES")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?;
    // Keep this physical size probe bounded; 130 gives 101,400 Quad4 panels.
    if face_resolution.is_some_and(|resolution| !(2..=130).contains(&resolution)) {
        return Err("PHASE_B_GPU_FACE_RES must be between 2 and 130".into());
    }
    let cpu_only = std::env::var("PHASE_B_GPU_CPU_ONLY").is_ok_and(|value| value == "1");
    let packed = std::env::var("PHASE_B_GPU_PACKED").is_ok_and(|value| value == "1");
    let frequencies = std::env::var("PHASE_B_GPU_FREQUENCIES")
        .unwrap_or_else(|_| "200,400".into())
        .split(',')
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    if frequencies.is_empty()
        || frequencies
            .iter()
            .any(|&frequency| !frequency.is_finite() || frequency <= 0.0)
    {
        return Err("PHASE_B_GPU_FREQUENCIES must contain positive frequencies".into());
    }

    let mesh_started = Instant::now();
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.5, frequencies[0], 343.0, 1.21)?;
    problem.mesh = match face_resolution {
        Some(resolution) => generate_cubed_sphere_quad_mesh(0.5, resolution),
        None => generate_icosphere_mesh(0.5, subdiv),
    };
    let mesh_seconds = mesh_started.elapsed().as_secs_f64();
    let panels = problem.mesh.elements.len();
    let solver = BemSolver {
        solver_method: SolverMethod::Gmres,
        assembly_method: AssemblyMethod::Hmatrix,
        tolerance: 1e-6,
        max_iterations: 600,
        gmres_restart: 60,
        hmatrix_aca_tolerance: 1e-6,
        compressed_exact_residual_dof_limit: 0,
        ..BemSolver::default()
    };

    let cpu_started = Instant::now();
    let mut cpu_pressures = Vec::with_capacity(frequencies.len());
    let mut cpu_rows = Vec::with_capacity(frequencies.len());
    for &frequency in &frequencies {
        problem.physics = PhysicsParams::try_new(frequency, 343.0, 1.21, false)?;
        eprintln!("CPU H-matrix solve: {panels} panels, {frequency} Hz");
        let started = Instant::now();
        let result = solver.solve(&problem)?;
        cpu_rows
            .push(json!({"frequency_hz": frequency, "seconds": started.elapsed().as_secs_f64()}));
        cpu_pressures.push(result.surface_pressure);
    }
    let cpu_total_seconds = cpu_started.elapsed().as_secs_f64();
    let cpu_peak_rss_kib = process_peak_rss_kib();
    let output = std::env::var("PHASE_B_GPU_OUTPUT")
        .unwrap_or_else(|_| "target/phase-b-cuda-hmatrix-sphere-sweep.json".into());
    let revision = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()?;
    let clean = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()?;
    let mesh_kind = if face_resolution.is_some() {
        "cubed_sphere_quad"
    } else {
        "icosphere_tri"
    };
    if cpu_only {
        let report = json!({
            "schema_version": 1,
            "kind": "phase_b_cpu_hmatrix_rigid_sphere_preflight",
            "physical_scope": "rigid-sphere scattering; size proxy, not prescribed-driver speaker physics",
            "diagnostic_only": true,
            "gpu_measurement": false,
            "panels": panels,
            "mesh_kind": mesh_kind,
            "face_resolution": face_resolution,
            "mesh_seconds_outside_timing": mesh_seconds,
            "frequencies_hz": frequencies,
            "cpu_total_seconds": cpu_total_seconds,
            "cpu_peak_rss_kib": cpu_peak_rss_kib,
            "cpu_rows": cpu_rows,
            "revision": String::from_utf8_lossy(&revision.stdout).trim(),
            "worktree_clean": clean.status.success() && clean.stdout.is_empty(),
            "rayon_threads": rayon::current_num_threads(),
        });
        std::fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
        println!("Wrote {output}");
        return Ok(());
    }

    problem.physics = PhysicsParams::try_new(frequencies[0], 343.0, 1.21, false)?;
    let gpu_started = Instant::now();
    let pool = MemoryPool::new(CudaBackend::new_default()?, MemoryPoolConfig::default())?;
    let backend_init_seconds = gpu_started.elapsed().as_secs_f64();
    let mut gpu_rows = Vec::with_capacity(frequencies.len());
    let mut session: Option<CudaHMatrixBemSession<'_>> = None;
    let mut maximum_relative_l2 = 0.0_f64;
    for (index, &frequency) in frequencies.iter().enumerate() {
        eprintln!("CUDA H-matrix solve: {panels} panels, {frequency} Hz");
        let stats_before = pool.backend().begin_runtime_stats();
        let setup_started = Instant::now();
        if let Some(prepared) = &mut session {
            prepared.refresh_frequency(frequency)?;
        } else {
            session = Some(if packed {
                solver.prepare_cuda_hmatrix_batched(
                    &problem,
                    &pool,
                    CudaHMatrixPreconditioner::ClusterBlockJacobi,
                )?
            } else {
                solver.prepare_cuda_hmatrix(
                    &problem,
                    &pool,
                    CudaHMatrixPreconditioner::ClusterBlockJacobi,
                )?
            });
        }
        let setup_seconds = setup_started.elapsed().as_secs_f64();
        let prepared = session.as_mut().expect("CUDA session prepared");
        if prepared.low_rank_blocks() == 0 {
            return Err("compressed CUDA probe has no low-rank blocks".into());
        }
        let solve_started = Instant::now();
        let solve = prepared.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
        let solve_seconds = solve_started.elapsed().as_secs_f64();
        let download_started = Instant::now();
        let gpu_solution = prepared.download_solution()?;
        let download_seconds = download_started.elapsed().as_secs_f64();
        let relative_l2 = relative_l2(&gpu_solution.surface_pressure, &cpu_pressures[index]);
        if !relative_l2.is_finite()
            || relative_l2 > 1e-5
            || !solve.compressed_relative_residual.is_finite()
            || solve.compressed_relative_residual > 1e-6
        {
            return Err(format!(
                "CUDA/CPU surface parity or residual failed at {frequency} Hz: relative L2 {relative_l2:.3e}, compressed residual {:.3e}",
                solve.compressed_relative_residual
            )
            .into());
        }
        maximum_relative_l2 = maximum_relative_l2.max(relative_l2);
        let stats = pool.backend().runtime_stats_since(stats_before);
        gpu_rows.push(json!({
            "frequency_hz": frequency,
            "host_build_and_upload_seconds": setup_seconds,
            "solve_seconds": solve_seconds,
            "download_seconds": download_seconds,
            "iterations": solve.iterations,
            "compressed_relative_residual": solve.compressed_relative_residual,
            "cpu_surface_relative_l2": relative_l2,
            "h2d_bytes": stats.transfer.h2d_bytes,
            "d2h_bytes": stats.transfer.d2h_bytes,
            "device_allocation_operations": stats.allocation_operations,
            "device_live_allocation_bytes": stats.live_allocation_bytes,
            "low_rank_blocks": prepared.low_rank_blocks(),
            "compression_ratio": prepared.compression_ratio(),
        }));
    }
    let gpu_total_seconds = gpu_started.elapsed().as_secs_f64();
    let report = json!({
        "schema_version": 1,
        "kind": "phase_b_cuda_hmatrix_rigid_sphere_sweep",
        "physical_scope": "rigid-sphere scattering; size proxy, not prescribed-driver speaker physics",
        "diagnostic_only": true,
        "cpu_cuda_surface_parity_passed": true,
        "product_speaker_evidence": false,
        "panels": panels,
        "mesh_kind": mesh_kind,
        "face_resolution": face_resolution,
        "packed_cuda_hmatrix": packed,
        "mesh_seconds_outside_timing": mesh_seconds,
        "frequencies_hz": frequencies,
        "cpu_total_seconds": cpu_total_seconds,
        "gpu_total_seconds_including_backend_init": gpu_total_seconds,
        "gpu_backend_init_seconds": backend_init_seconds,
        "cpu_peak_rss_kib": cpu_peak_rss_kib,
        "cumulative_process_peak_rss_kib": process_peak_rss_kib(),
        "maximum_cpu_surface_relative_l2": maximum_relative_l2,
        "cpu_rows": cpu_rows,
        "gpu_rows": gpu_rows,
        "revision": String::from_utf8_lossy(&revision.stdout).trim(),
        "worktree_clean": clean.status.success() && clean.stdout.is_empty(),
        "rayon_threads": rayon::current_num_threads(),
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
    println!("Wrote {output}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn relative_l2(a: &[num_complex::Complex64], b: &[num_complex::Complex64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let error = a
        .iter()
        .zip(b)
        .map(|(actual, expected)| (actual - expected).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let norm = b.iter().map(|value| value.norm_sqr()).sum::<f64>().sqrt();
    error / norm.max(f64::MIN_POSITIVE)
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
    eprintln!("phase_b_cuda_hmatrix_sweep requires --features cuda");
    std::process::exit(2);
}
