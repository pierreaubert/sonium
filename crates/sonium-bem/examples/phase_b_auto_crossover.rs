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

use std::time::Instant;

use sonium_bem::core::bem_solver::{
    AssemblyMethod, BemProblem, BemSolver, BoundaryConditionType, SolverMethod,
};
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::PhysicsParams;

fn sphere_problem(subdiv: usize, kd: f64) -> BemProblem {
    // Diameter D = 1 m, so k = kd; f = k c / (2 pi).
    let radius = 0.5;
    let speed_of_sound = 343.0;
    let frequency = kd * speed_of_sound / (2.0 * std::f64::consts::PI);
    BemProblem {
        mesh: generate_icosphere_mesh(radius, subdiv),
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

    let methods_filter = std::env::var("CROSSOVER_METHODS").unwrap_or_else(|_| "h,mlfmm".into());
    let run_h = methods_filter.split(',').any(|part| part.trim() == "h");
    let run_m = methods_filter.split(',').any(|part| part.trim() == "mlfmm");

    if let Ok(thread_spec) = std::env::var("CROSSOVER_THREADS") {
        let threads = thread_spec
            .split(',')
            .map(|part| part.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .expect("CROSSOVER_THREADS must be a comma-separated list of positive integers");
        assert!(
            !threads.is_empty() && threads[0] == 1 && threads.iter().all(|&count| count > 0),
            "CROSSOVER_THREADS must start with 1 and contain positive counts"
        );
        println!("subdiv panels threads hmatrix_s rel_l2_vs_1_thread cumulative_vm_hwm_kib");
        for subdiv in subdivs {
            let problem = sphere_problem(subdiv, kd);
            let panels = problem.mesh.elements.len();
            assert!(
                panels >= 10_000,
                "B5 BEM thread scaling requires >=10k panels"
            );
            let mut baseline: Option<Vec<num_complex::Complex64>> = None;
            for &thread_count in &threads {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(thread_count)
                    .build()
                    .expect("thread pool");
                let (seconds, result) =
                    pool.install(|| solve_timed(&problem, AssemblyMethod::Hmatrix));
                let solution = result.expect("H-matrix thread scaling solve failed");
                let error = baseline
                    .as_ref()
                    .map_or(0.0, |reference| relative_l2(&solution, reference));
                assert!(
                    error.is_finite() && error <= 1.0e-5,
                    "thread scaling changed the solved pressure by {error:.3e}"
                );
                if baseline.is_none() {
                    baseline = Some(solution);
                }
                println!(
                    "{subdiv:>6} {panels:>6} {thread_count:>7} {seconds:>9.3} {error:>18.3e} {:?}",
                    process_peak_rss_kib()
                );
            }
        }
        return;
    }

    println!("subdiv dofs  hmatrix_s  mlfmm_s  rel_l2_mlfmm_vs_h");
    for subdiv in subdivs {
        let problem = sphere_problem(subdiv, kd);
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
