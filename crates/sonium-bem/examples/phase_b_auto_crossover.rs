//! Phase B2 crossover probe: end-to-end solve time and cross-method
//! solution agreement for `Hmatrix` vs `Mlfmm` on rigid-sphere
//! scattering, to set the `AssemblyMethod::Auto` MLFMM tail from
//! measurement instead of a guessed constant.
//!
//! Run optimised:
//! `cargo run --release -p sonium-bem --example phase_b_auto_crossover`
//! Sizes via `CROSSOVER_SUBDIVS=3,4,5` (icosphere elements =
//! 20*4^subdiv: 1280 / 5120 / 20480 constant panels).
//! For Phase B5 thread scaling at 20,480 panels, set
//! `CROSSOVER_SUBDIVS=5 CROSSOVER_THREADS=1,8,16,32,64`.
//! For exactly 10,000 quasi-uniform panels, use
//! `CROSSOVER_SUBDIVS=0 CROSSOVER_SPHERE_GRID=51,100 CROSSOVER_THREADS=1,8,16,32,64`.
//! `CROSSOVER_REPEATS` defaults to seven fresh solves per thread count.
//! `CROSSOVER_SCALING_METHOD=auto` measures the production default (MLFMM
//! above 5,120 panels); set `h` or `mlfmm` for a forced-method comparison.
//! Mesh creation and each solve emit progress on stderr outside timed regions.

use std::time::Instant;

use sonium_bem::core::bem_solver::{
    AssemblyMethod, BemProblem, BemSolver, BoundaryConditionType, SolverMethod,
};
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::generators::{generate_icosphere_mesh, generate_sphere_mesh};
use sonium_bem::core::types::PhysicsParams;

fn sphere_problem(subdiv: usize, kd: f64, sphere_grid: Option<(usize, usize)>) -> BemProblem {
    // Diameter D = 1 m, so k = kd; f = k c / (2 pi).
    let radius = 0.5;
    let speed_of_sound = 343.0;
    let frequency = kd * speed_of_sound / (2.0 * std::f64::consts::PI);
    BemProblem {
        mesh: sphere_grid.map_or_else(
            || generate_icosphere_mesh(radius, subdiv),
            |(n_theta, n_phi)| generate_sphere_mesh(radius, n_theta, n_phi),
        ),
        physics: PhysicsParams::new(frequency, speed_of_sound, 1.225, false),
        incident_field: IncidentField::plane_wave_z(),
        bc_type: BoundaryConditionType::Rigid,
        use_burton_miller: true,
    }
}

fn solve_timed(
    problem: &BemProblem,
    method: AssemblyMethod,
) -> (f64, Result<Vec<num_complex::Complex64>, String>) {
    let solver = BemSolver {
        solver_method: SolverMethod::Gmres,
        assembly_method: method,
        tolerance: 1e-6,
        max_iterations: 500,
        ..BemSolver::default()
    };
    let start = Instant::now();
    let result = solver
        .solve(problem)
        .map(|solution| solution.surface_pressure)
        .map_err(|error| error.to_string());
    (start.elapsed().as_secs_f64(), result)
}

fn relative_l2(a: &[num_complex::Complex64], b: &[num_complex::Complex64]) -> f64 {
    let diff: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let reference: f64 = b.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
    diff / reference.max(f64::MIN_POSITIVE)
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

fn median_and_extremes(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    };
    (median, sorted[0], sorted[sorted.len() - 1])
}

fn main() {
    let subdivs: Vec<usize> = std::env::var("CROSSOVER_SUBDIVS")
        .unwrap_or_else(|_| "3,4,5".to_string())
        .split(',')
        .filter_map(|part| part.trim().parse().ok())
        .collect();
    let kd: f64 = std::env::var("CROSSOVER_KD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10.0);
    let sphere_grid = std::env::var("CROSSOVER_SPHERE_GRID").ok().map(|value| {
        let (theta, phi) = value
            .split_once(',')
            .expect("CROSSOVER_SPHERE_GRID must be n_theta,n_phi");
        let n_theta = theta.parse::<usize>().expect("invalid sphere n_theta");
        let n_phi = phi.parse::<usize>().expect("invalid sphere n_phi");
        assert!(
            n_theta >= 3 && n_phi >= 3,
            "sphere grid must have at least 3x3 divisions"
        );
        (n_theta, n_phi)
    });

    let methods_filter = std::env::var("CROSSOVER_METHODS").unwrap_or_else(|_| "h,mlfmm".into());
    let run_h = methods_filter.split(',').any(|part| part.trim() == "h");
    let run_m = methods_filter.split(',').any(|part| part.trim() == "mlfmm");

    if let Ok(thread_spec) = std::env::var("CROSSOVER_THREADS") {
        let (scaling_method, method_label) = match std::env::var("CROSSOVER_SCALING_METHOD")
            .unwrap_or_else(|_| "auto".to_owned())
            .as_str()
        {
            "auto" => (AssemblyMethod::Auto, "auto"),
            "h" => (AssemblyMethod::Hmatrix, "h"),
            "mlfmm" => (AssemblyMethod::Mlfmm, "mlfmm"),
            _ => panic!("CROSSOVER_SCALING_METHOD must be auto, h, or mlfmm"),
        };
        let repeats: usize = std::env::var("CROSSOVER_REPEATS")
            .unwrap_or_else(|_| "7".to_owned())
            .parse()
            .expect("CROSSOVER_REPEATS must be a positive integer");
        assert!(repeats > 0, "CROSSOVER_REPEATS must be positive");
        let threads = thread_spec
            .split(',')
            .map(|part| part.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .expect("CROSSOVER_THREADS must be a comma-separated list of positive integers");
        assert!(
            !threads.is_empty() && threads[0] == 1 && threads.iter().all(|&count| count > 0),
            "CROSSOVER_THREADS must start with 1 and contain positive counts"
        );
        // Min/max is an exact distribution-free interval for the population
        // median under independent observations. Seven samples give 98.44%
        // nominal coverage; a single smoke sample gives zero coverage.
        let ci_coverage = 1.0 - 2.0_f64.powi(1 - repeats as i32);
        println!(
            "mesh panels method resolved threads repeats median_s ci_min_s ci_max_s ci_coverage max_rel_l2_vs_1_thread cumulative_vm_hwm_kib samples_s"
        );
        for subdiv in subdivs {
            eprintln!("mesh build started: subdiv={subdiv} grid={sphere_grid:?}");
            let mesh_started = Instant::now();
            let problem = sphere_problem(subdiv, kd, sphere_grid);
            let panels = problem.mesh.elements.len();
            eprintln!(
                "mesh build finished: panels={panels} elapsed_s={:.3}",
                mesh_started.elapsed().as_secs_f64()
            );
            assert!(
                panels >= 10_000,
                "B5 BEM thread scaling requires >=10k panels"
            );
            let resolved_method = scaling_method.resolve(panels);
            let mesh_label = sphere_grid.map_or_else(
                || format!("ico-{subdiv}"),
                |(n_theta, n_phi)| format!("fib-{n_theta}x{n_phi}"),
            );
            let mut baseline: Option<Vec<num_complex::Complex64>> = None;
            for &thread_count in &threads {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(thread_count)
                    .build()
                    .expect("thread pool");
                let mut samples = Vec::with_capacity(repeats);
                let mut max_error = 0.0_f64;
                for sample_index in 0..repeats {
                    eprintln!(
                        "solve started: mesh={mesh_label} method={method_label} resolved={resolved_method:?} threads={thread_count} sample={}/{}",
                        sample_index + 1,
                        repeats
                    );
                    let (seconds, result) = pool.install(|| {
                        assert_eq!(rayon::current_num_threads(), thread_count);
                        solve_timed(&problem, scaling_method)
                    });
                    eprintln!(
                        "solve finished: mesh={mesh_label} method={method_label} resolved={resolved_method:?} threads={thread_count} sample={}/{} elapsed_s={seconds:.3} peak_rss_kib={:?}",
                        sample_index + 1,
                        repeats,
                        process_peak_rss_kib()
                    );
                    let solution = result.expect("BEM thread scaling solve failed");
                    let error = baseline
                        .as_ref()
                        .map_or(0.0, |reference| relative_l2(&solution, reference));
                    assert!(
                        error.is_finite() && error <= 1.0e-5,
                        "thread scaling changed the solved pressure by {error:.3e}"
                    );
                    max_error = max_error.max(error);
                    if baseline.is_none() {
                        baseline = Some(solution);
                    }
                    samples.push(seconds);
                }
                let (median, ci_min, ci_max) = median_and_extremes(&samples);
                println!(
                    "{mesh_label:>10} {panels:>6} {method_label:>6} {resolved_method:>8?} {thread_count:>7} {repeats:>7} {median:>8.3} {ci_min:>8.3} {ci_max:>8.3} {ci_coverage:>11.4} {max_error:>24.3e} {:>21?} {samples:?}",
                    process_peak_rss_kib(),
                );
            }
        }
        return;
    }

    println!("subdiv dofs  hmatrix_s  mlfmm_s  rel_l2_mlfmm_vs_h");
    for subdiv in subdivs {
        let problem = sphere_problem(subdiv, kd, sphere_grid);
        let dofs = problem.mesh.elements.len();
        let (h_s, h_result) = if run_h {
            solve_timed(&problem, AssemblyMethod::Hmatrix)
        } else {
            (f64::NAN, Err("skipped".into()))
        };
        let (m_s, m_result) = if run_m {
            solve_timed(&problem, AssemblyMethod::Mlfmm)
        } else {
            (f64::NAN, Err("skipped".into()))
        };
        match (h_result, m_result) {
            (Ok(h), Ok(m)) => {
                println!(
                    "{subdiv:>6} {dofs:>5}  {h_s:>9.3}  {m_s:>7.3}  {:.3e}",
                    relative_l2(&m, &h)
                );
            }
            (h, m) => {
                println!(
                    "{subdiv:>6} {dofs:>5}  h={} mlfmm={}",
                    h.map(|_| "ok".to_string()).unwrap_or_else(|e| e),
                    m.map(|_| "ok".to_string()).unwrap_or_else(|e| e),
                );
            }
        }
    }
}
