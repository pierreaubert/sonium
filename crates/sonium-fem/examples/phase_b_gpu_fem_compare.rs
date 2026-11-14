//! Phase B4: paired CPU/CUDA solves of an assembled 3-D Poisson FEM system.
//!
//! `cargo run --release -p sonium-fem --features cuda --example phase_b_gpu_fem_compare -- 47 7`
//! uses 110,592 P1 DOFs; `99 7` uses 1,000,000 DOFs. Seven samples are the
//! default and give a 98.44% distribution-free min/max interval for each median
//! under independent sampling. Add `--cpu-only`
//! when CUDA is unavailable. The matrix is assembled from tetrahedral elements,
//! not generated as a stencil. Both solvers receive the same CSR and RHS.

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_fem::{
    assembly::assemble_bilinear_checked,
    basis::PolynomialDegree,
    forms::LaplacianForm,
    mesh::unit_cube_tetrahedra,
    spaces::{FunctionSpace, H1Space},
};
use sonium_solvers::{
    iterative::DeviceInitialGuess, solve_real_with_guess_and_assumption, CsrMatrix,
    CudaLinearSolveSession, LinearSolveConfig, LinearSolverType, LinearSystemAssumption,
};
use std::{fs, process::Command, time::Instant};

fn apply(matrix: &CsrMatrix<f64>, x: &[f64]) -> Vec<f64> {
    (0..matrix.num_rows)
        .map(|row| {
            (matrix.row_ptrs[row]..matrix.row_ptrs[row + 1])
                .map(|at| matrix.values[at] * x[matrix.col_indices[at]])
                .sum()
        })
        .collect()
}

fn relative_l2(a: &[f64], b: &[f64]) -> f64 {
    let delta = a
        .iter()
        .zip(b)
        .map(|(lhs, rhs)| (lhs - rhs).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm = b.iter().map(|value| value.powi(2)).sum::<f64>().sqrt();
    delta / norm
}

fn relative_residual(matrix: &CsrMatrix<f64>, rhs: &[f64], x: &[f64]) -> f64 {
    relative_l2(&apply(matrix, x), rhs)
}

fn fixture_hash(matrix: &CsrMatrix<f64>, rhs: &[f64]) -> String {
    let mut hash = Sha256::new();
    hash.update((matrix.num_rows as u64).to_le_bytes());
    for value in &matrix.row_ptrs {
        hash.update((*value as u64).to_le_bytes());
    }
    for value in &matrix.col_indices {
        hash.update((*value as u64).to_le_bytes());
    }
    for value in matrix.values.iter().chain(rhs) {
        hash.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn peak_rss_kib() -> Option<u64> {
    fs::read_to_string("/proc/self/status")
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

fn median(samples: &[f64]) -> f64 {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    ordered[ordered.len() / 2]
}

fn min_max(samples: &[f64]) -> [f64; 2] {
    let minimum = samples.iter().copied().min_by(f64::total_cmp).unwrap();
    let maximum = samples.iter().copied().max_by(f64::total_cmp).unwrap();
    [minimum, maximum]
}

fn command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(arguments)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let subdivisions: usize = args
        .first()
        .context("expected subdivisions (47 or 99)")?
        .parse()?;
    let samples: usize = args.get(1).map_or(Ok(7), |value| value.parse())?;
    ensure!(
        subdivisions >= 3 && samples > 0,
        "require subdivisions >= 3 and samples > 0"
    );
    let cpu_only = args.iter().any(|argument| argument == "--cpu-only");

    let assembly_start = Instant::now();
    let mesh = unit_cube_tetrahedra(subdivisions);
    let space = H1Space::new(PolynomialDegree::P1);
    let points = space
        .dof_coordinates(&mesh)
        .context("P1 mesh coordinates")?;
    let constrained: Vec<bool> = points
        .iter()
        .map(|point| {
            point
                .iter()
                .any(|coordinate| coordinate.abs() < 1e-12 || (coordinate - 1.0).abs() < 1e-12)
        })
        .collect();
    let mut matrix = assemble_bilinear_checked(&LaplacianForm, &space, &space, &mesh, 2)?.to_csr();
    for row in 0..matrix.num_rows {
        for at in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            let column = matrix.col_indices[at];
            if constrained[row] || constrained[column] {
                matrix.values[at] = if row == column { 1.0 } else { 0.0 };
            }
        }
    }
    let exact: Vec<f64> = points
        .iter()
        .map(|point| {
            point
                .iter()
                .map(|coordinate| (std::f64::consts::PI * coordinate).sin())
                .product()
        })
        .collect();
    let rhs = apply(&matrix, &exact);
    let assembly_seconds = assembly_start.elapsed().as_secs_f64();
    let hash = fixture_hash(&matrix, &rhs);
    let config = LinearSolveConfig {
        solver: LinearSolverType::CgAmg,
        tolerance: 1e-8,
        max_iterations: 1_000,
        ..LinearSolveConfig::default()
    };
    let assumption = LinearSystemAssumption::PositiveDefinite;
    let zero = vec![0.0; matrix.num_rows];
    let mut cpu = Vec::with_capacity(samples);
    let mut cpu_solutions = Vec::with_capacity(samples);
    for _ in 0..samples {
        let started = Instant::now();
        let result =
            solve_real_with_guess_and_assumption(&matrix, &rhs, &zero, &config, assumption)?;
        let seconds = started.elapsed().as_secs_f64();
        let residual = relative_residual(&matrix, &rhs, &result.x);
        ensure!(
            result.converged && residual <= config.tolerance,
            "CPU solve did not converge: {residual}"
        );
        cpu.push(serde_json::json!({"solve_seconds":seconds,"iterations":result.iterations,"reported_residual":result.residual,"true_relative_residual":residual,"exact_relative_error":relative_l2(&result.x,&exact),"peak_rss_kib":peak_rss_kib()}));
        cpu_solutions.push(result.x);
    }
    let cpu_times: Vec<f64> = cpu
        .iter()
        .map(|row| row["solve_seconds"].as_f64().unwrap())
        .collect();
    let mut gpu = Vec::new();
    let mut backend_setup_seconds = None;
    let mut residency = None;
    if !cpu_only {
        let started = Instant::now();
        let pool = MemoryPool::new(
            CudaBackend::new_default()?,
            MemoryPoolConfig::with_cap(48usize << 30),
        )?;
        pool.backend().try_synchronize()?;
        backend_setup_seconds = Some(started.elapsed().as_secs_f64());
        for _ in 0..samples {
            let setup_start = Instant::now();
            let mut session = CudaLinearSolveSession::try_new(&pool, &matrix, &config, assumption)?;
            pool.backend().try_synchronize()?;
            let setup_seconds = setup_start.elapsed().as_secs_f64();
            residency = Some(format!("{:?}", session.residency_report()));
            let solve_start = Instant::now();
            let result = session.solve_host(&rhs, DeviceInitialGuess::Zero)?;
            pool.backend().try_synchronize()?;
            let solve_seconds = solve_start.elapsed().as_secs_f64();
            let residual = relative_residual(&matrix, &rhs, &result.x);
            ensure!(
                result.converged && residual <= config.tolerance,
                "GPU solve did not converge: {residual}"
            );
            gpu.push(serde_json::json!({"session_setup_seconds":setup_seconds,"solve_host_seconds":solve_seconds,"end_to_end_seconds":setup_seconds+solve_seconds,"iterations":result.iterations,"reported_residual":result.residual,"true_relative_residual":residual,"exact_relative_error":relative_l2(&result.x,&exact),"cpu_gpu_relative_difference":relative_l2(&result.x,&cpu_solutions[0]),"rhs_upload_bytes":rhs.len()*size_of::<f64>(),"solution_download_bytes":result.x.len()*size_of::<f64>(),"peak_rss_kib":peak_rss_kib()}));
        }
    }
    let gpu_times: Vec<f64> = gpu
        .iter()
        .map(|row| row["end_to_end_seconds"].as_f64().unwrap())
        .collect();
    let [cpu_min, cpu_max] = min_max(&cpu_times);
    let cpu_end_to_end_range = [assembly_seconds + cpu_min, assembly_seconds + cpu_max];
    let gpu_end_to_end_range = (!gpu_times.is_empty()).then(|| {
        let [gpu_min, gpu_max] = min_max(&gpu_times);
        let fixed_cost = assembly_seconds + backend_setup_seconds.unwrap();
        [fixed_cost + gpu_min, fixed_cost + gpu_max]
    });
    let ratio_range = gpu_end_to_end_range.map(|[gpu_min, gpu_max]| {
        [
            gpu_min / cpu_end_to_end_range[1],
            gpu_max / cpu_end_to_end_range[0],
        ]
    });
    let report = serde_json::json!({
        "fixture":"assembled_unit_cube_p1_tetrahedral_laplacian_symmetric_dirichlet",
        "subdivisions":subdivisions,"dofs":matrix.num_rows,"tetrahedra":mesh.num_elements(),
        "nnz":matrix.nnz(),"fixture_sha256":hash,"threads":std::env::var("RAYON_NUM_THREADS").ok(),
        "solver":"CgAmg","tolerance":config.tolerance,"initial_guess":"zero_every_solve",
        "host":fs::read_to_string("/etc/hostname").ok().map(|name| name.trim().to_owned()),
        "git_commit":command_output("git", &["rev-parse","HEAD"]),
        "worktree_clean":command_output("git", &["status","--porcelain","--untracked-files=no"]).map(|status| status.is_empty()),
        "gpu_device":(!cpu_only).then(|| command_output("nvidia-smi", &["--query-gpu=name","--format=csv,noheader"])).flatten(),
        "assembly_seconds":assembly_seconds,"gpu_backend_setup_seconds":backend_setup_seconds,
        "gpu_residency":residency,"cpu_samples":cpu,"gpu_samples":gpu,
        "sample_count_per_backend":samples,
        "range_method":"sample_min_max_for_population_median",
        "median_range_nominal_coverage":1.0-2.0_f64.powf(1.0-samples as f64),
        "ratio_range_nominal_coverage_lower_bound":(1.0-2.0_f64.powf(2.0-samples as f64)).max(0.0),
        "cpu_median_end_to_end_seconds":assembly_seconds+median(&cpu_times),
        "cpu_end_to_end_min_max_seconds":cpu_end_to_end_range,
        "gpu_median_end_to_end_seconds":(!gpu_times.is_empty()).then(|| assembly_seconds+backend_setup_seconds.unwrap()+median(&gpu_times)),
        "gpu_end_to_end_min_max_seconds":gpu_end_to_end_range,
        "gpu_over_cpu_ratio":(!gpu_times.is_empty()).then(|| (assembly_seconds+backend_setup_seconds.unwrap()+median(&gpu_times))/(assembly_seconds+median(&cpu_times))),
        "gpu_over_cpu_ratio_conservative_range":ratio_range,
        "peak_process_rss_kib":peak_rss_kib(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
