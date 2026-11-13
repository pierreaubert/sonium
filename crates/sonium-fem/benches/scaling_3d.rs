#![allow(deprecated)]

use clap::{Parser, ValueEnum};
use num_complex::Complex64;
use sonium_fem::assembly::HelmholtzProblem;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::boundary::{apply_dirichlet, DirichletBC};
use sonium_fem::mesh::unit_cube_tetrahedra;
use sonium_fem::solver::{solve, ShiftedLaplacianConfig, SolverConfig, SolverType};
use std::f64::consts::PI;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "scaling_3d")]
#[command(about = "3D Helmholtz Solver Scaling Analysis")]
struct Args {
    /// Mesh size (n) to test
    #[arg(short, long, default_value = "47")]
    n: usize,

    /// Thread counts to test (comma-separated).
    #[arg(short, long, default_value = "1,8,16,32,64")]
    threads: String,

    /// Independent end-to-end samples per thread count.
    #[arg(long, default_value_t = 7)]
    repeats: usize,

    /// Cargo passes this flag to custom benchmark harnesses.
    #[arg(long = "bench", hide = true)]
    _bench: bool,

    /// Solver type to use
    #[arg(short, long, value_enum, default_value = "gmres-ilu")]
    solver: CliSolverType,

    /// Wavenumber k
    #[arg(short, long, default_value = "1.0")]
    k: f64,

    /// Max iterations for iterative solver
    #[arg(long, default_value = "2000")]
    max_iters: usize,

    /// Tolerance for iterative solver
    #[arg(long, default_value = "1e-8")]
    tolerance: f64,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSolverType {
    Direct,
    Gmres,
    GmresIlu,
    GmresAmg,
    Pipelined,
    PipelinedIlu,
    PipelinedAmg,
    Jacobi,
    Schwarz,
    ShiftedLaplacian,
}

impl From<CliSolverType> for SolverType {
    fn from(cli: CliSolverType) -> Self {
        match cli {
            CliSolverType::Direct => SolverType::Direct,
            CliSolverType::Gmres => SolverType::Gmres,
            CliSolverType::GmresIlu => SolverType::GmresIlu,
            CliSolverType::GmresAmg => SolverType::GmresAmg,
            CliSolverType::Pipelined => SolverType::GmresPipelined,
            CliSolverType::PipelinedIlu => SolverType::GmresPipelinedIlu,
            CliSolverType::PipelinedAmg => SolverType::GmresPipelinedAmg,
            CliSolverType::Jacobi => SolverType::GmresJacobi,
            CliSolverType::Schwarz => SolverType::GmresSchwarz,
            CliSolverType::ShiftedLaplacian => SolverType::GmresShiftedLaplacian,
        }
    }
}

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

fn run_benchmark(n: usize, threads: usize, args: &Args) -> f64 {
    let k_val = Complex64::new(args.k, 0.0);
    let coef = 3.0 * PI * PI - args.k * args.k;
    let source = move |x: f64, y: f64, z: f64| {
        Complex64::new(coef * (PI * x).sin() * (PI * y).sin() * (PI * z).sin(), 0.0)
    };
    let exact_u = |x: f64, y: f64, z: f64| {
        Complex64::new((PI * x).sin() * (PI * y).sin() * (PI * z).sin(), 0.0)
    };

    let mut solver_config = SolverConfig {
        solver_type: args.solver.into(),
        ..Default::default()
    };
    solver_config.gmres.max_iterations = args.max_iters;
    solver_config.gmres.tolerance = args.tolerance;

    solver_config.wavenumber = Some(args.k);

    // Configure shifted-Laplacian if that solver is selected
    if matches!(args.solver, CliSolverType::ShiftedLaplacian) {
        solver_config.shifted_laplacian = Some(ShiftedLaplacianConfig::for_wavenumber(args.k));
    }

    // Force thread count
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();

    pool.install(|| {
        let start_total = Instant::now();

        let mesh = unit_cube_tetrahedra(n);
        let mesh_time = start_total.elapsed();

        let start_asm = Instant::now();
        let mut problem = HelmholtzProblem::assemble(&mesh, PolynomialDegree::P1, k_val, source);
        let asm_time = start_asm.elapsed();

        let start_bc = Instant::now();
        // `unit_cube_tetrahedra` marks every detected exterior face with 0.
        // The old 1..=6 list selected no faces and timed a different problem.
        let bcs = [DirichletBC::new(0, exact_u)];
        apply_dirichlet(&mut problem, &mesh, &bcs);
        let bc_time = start_bc.elapsed();

        let start_solve = Instant::now();
        let solution = solve(&problem, &solver_config).expect("Solver failed");
        assert!(solution.converged, "scaling solve did not converge");
        assert!(
            solution.residual.is_finite() && solution.residual <= args.tolerance,
            "scaling solve residual {:.3e} exceeds requested tolerance {:.3e}",
            solution.residual,
            args.tolerance
        );
        let solve_time = start_solve.elapsed();

        let total_time = start_total.elapsed();
        assert_eq!(solution.values.len(), mesh.nodes.len());
        let error_squared = solution
            .values
            .iter()
            .zip(&mesh.nodes)
            .map(|(value, point)| (value - exact_u(point.x, point.y, point.z)).norm_sqr())
            .sum::<f64>();
        let reference_squared = mesh
            .nodes
            .iter()
            .map(|point| exact_u(point.x, point.y, point.z).norm_sqr())
            .sum::<f64>();
        let relative_nodal_error = (error_squared / reference_squared).sqrt();
        let maximum_error = if n >= 8 { 0.05 } else { 0.5 };
        assert!(
            relative_nodal_error.is_finite() && relative_nodal_error <= maximum_error,
            "manufactured-solution error {relative_nodal_error:.3e} exceeds {maximum_error:.3e}"
        );

        println!(
            "{:>8} {:>10} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.3e} {:>10.3e} {:>12}  {} iters",
            threads,
            problem.num_dofs(),
            mesh_time.as_secs_f64() * 1000.0,
            asm_time.as_secs_f64() * 1000.0,
            bc_time.as_secs_f64() * 1000.0,
            solve_time.as_secs_f64() * 1000.0,
            total_time.as_secs_f64() * 1000.0,
            solution.residual,
            relative_nodal_error,
            process_peak_rss_kib().map_or_else(|| "n/a".into(), |value| value.to_string()),
            solution.iterations
        );
        total_time.as_secs_f64() * 1000.0
    })
}

fn main() {
    let args = Args::parse();
    assert!(args.repeats > 0, "--repeats must be positive");

    println!(
        "\n=== 3D Helmholtz Solver Thread Scaling (n={}) ===\n",
        args.n
    );
    println!("Solver: {:?}", args.solver);
    println!("k: {}", args.k);
    println!("Repeats per thread count: {}", args.repeats);
    println!("VmHWM is cumulative across rows in this process");
    println!();

    println!(
        "{:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}  Status",
        "Threads",
        "DOFs",
        "Mesh(ms)",
        "Asm(ms)",
        "BC(ms)",
        "Solve(ms)",
        "Total(ms)",
        "Residual",
        "Nodal err",
        "VmHWM KiB"
    );
    println!("{}", "-".repeat(140));

    let thread_counts: Vec<usize> = args
        .threads
        .split(',')
        .map(|text| {
            text.trim()
                .parse()
                .expect("--threads must list positive integers")
        })
        .collect();
    assert!(
        !thread_counts.is_empty() && thread_counts.iter().all(|&count| count > 0),
        "--threads must list positive integers"
    );

    for threads in thread_counts {
        let mut samples = Vec::with_capacity(args.repeats);
        for _ in 0..args.repeats {
            samples.push(run_benchmark(args.n, threads, &args));
        }
        samples.sort_by(f64::total_cmp);
        let middle = samples.len() / 2;
        let median = if samples.len() % 2 == 0 {
            (samples[middle - 1] + samples[middle]) / 2.0
        } else {
            samples[middle]
        };
        // The min/max order-statistic interval has nominal coverage
        // 1 - 2^(1 - n) for the population median under independent samples.
        let coverage = 1.0 - 2.0_f64.powf(1.0 - args.repeats as f64);
        println!(
            "summary threads={threads} repeats={} median_total_ms={median:.3} ci_min_ms={:.3} ci_max_ms={:.3} nominal_coverage={coverage:.4} sorted_total_ms={samples:?}",
            args.repeats,
            samples[0],
            samples[samples.len() - 1],
        );
    }
}
