//! Phase B5: H-matrix matvec thread scaling at 10,000 BEM panels.
//!
//! `cargo run --release --locked -p sonium-bem --example phase_b_bem_matvec_scaling`
//! builds one operator with 16 threads, then measures seven batches at
//! 1, 8, 16, 32, and 64 threads. This is operator application, excluding
//! mesh and H-matrix construction; the build time is reported separately.

use std::time::Instant;

use num_complex::Complex64;
use rayon::ThreadPoolBuilder;
use sonium_bem::core::assembly::hmatrix::build_hmatrix;
use sonium_bem::core::mesh::generators::generate_sphere_mesh;
use sonium_bem::core::mesh::octree::Octree;
use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
use sonium_bem::room_acoustics::build_clusters_from_octree;

const PANELS: usize = 10_000;
const BUILD_THREADS: usize = 16;
const REPEATS: usize = 7;
const MATVECS_PER_SAMPLE: usize = 8;
const ACA_TOLERANCE: f64 = 1.0e-6;

fn median_and_extremes(samples: &[f64]) -> (f64, f64, f64) {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    (
        ordered[ordered.len() / 2],
        ordered[0],
        ordered[ordered.len() - 1],
    )
}

fn relative_l2(a: &[Complex64], b: &[Complex64]) -> f64 {
    let difference = a
        .iter()
        .zip(b)
        .map(|(left, right)| (left - right).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let reference = b.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
    difference / reference.max(f64::MIN_POSITIVE)
}

fn peak_rss_kib() -> Option<u64> {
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
    let threads = [1, 8, 16, 32, 64];
    let build_pool = ThreadPoolBuilder::new()
        .num_threads(BUILD_THREADS)
        .build()
        .expect("H-matrix build pool");
    let mut mesh = generate_sphere_mesh(0.5, 51, 100);
    assert_eq!(mesh.elements.len(), PANELS);
    for (dof, element) in mesh.elements.iter_mut().enumerate() {
        element.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0.0, 0.0)]);
        element.dof_addresses = vec![dof];
    }
    let centers: Vec<[f64; 3]> = mesh.elements.iter().map(|element| element.center).collect();
    let mut octree = Octree::build(&centers, 32, 8);
    octree.compute_interaction_lists(2.0);
    let clusters = build_clusters_from_octree(&octree, &mesh.elements);
    let wave_number_diameter = 10.0;
    let frequency_hz = wave_number_diameter * 343.0 / (2.0 * std::f64::consts::PI);
    let physics = PhysicsParams::new(frequency_hz, 343.0, 1.225, false);
    eprintln!("building H-matrix: panels={PANELS} threads={BUILD_THREADS}");
    let started = Instant::now();
    let operator = build_pool.install(|| {
        build_hmatrix(
            &mesh.elements,
            &mesh.nodes,
            &clusters,
            &physics,
            ACA_TOLERANCE,
            32,
        )
    });
    let build_seconds = started.elapsed().as_secs_f64();
    eprintln!("H-matrix built in {build_seconds:.3} s");

    let input: Vec<Complex64> = (0..PANELS)
        .map(|index| {
            Complex64::new(
                (0.37 * (index + 1) as f64).sin(),
                (0.19 * (index + 1) as f64).cos(),
            )
        })
        .collect();
    let mut baseline: Option<Vec<Complex64>> = None;
    println!(
        "panels stage kd aca_tolerance build_threads build_s threads repeats matvecs_per_sample median_matvec_s ci_min_s ci_max_s ci_coverage max_rel_l2_vs_1_thread cumulative_vm_hwm_kib samples_matvec_s"
    );
    for thread_count in threads {
        let pool = ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .build()
            .expect("matvec pool");
        let mut output = vec![Complex64::new(0.0, 0.0); PANELS];
        let mut samples = Vec::with_capacity(REPEATS);
        let mut maximum_error = 0.0_f64;
        for sample in 0..REPEATS {
            eprintln!(
                "matvec started: threads={thread_count} sample={}/{REPEATS}",
                sample + 1
            );
            let started = Instant::now();
            pool.install(|| {
                assert_eq!(rayon::current_num_threads(), thread_count);
                for _ in 0..MATVECS_PER_SAMPLE {
                    operator.matvec_into(&input, &mut output);
                }
            });
            let seconds = started.elapsed().as_secs_f64() / MATVECS_PER_SAMPLE as f64;
            let error = baseline
                .as_ref()
                .map_or(0.0, |reference| relative_l2(&output, reference));
            assert!(
                error.is_finite() && error <= 1.0e-10,
                "matvec changed by {error:.3e}"
            );
            maximum_error = maximum_error.max(error);
            if baseline.is_none() {
                baseline = Some(output.clone());
            }
            samples.push(seconds);
        }
        let (median, minimum, maximum) = median_and_extremes(&samples);
        let coverage = 1.0 - 2.0_f64.powi(1 - REPEATS as i32);
        println!(
            "{PANELS} hmatrix_matvec {wave_number_diameter:.1} {ACA_TOLERANCE:.1e} {BUILD_THREADS} {build_seconds:.3} {thread_count} {REPEATS} {MATVECS_PER_SAMPLE} {median:.6} {minimum:.6} {maximum:.6} {coverage:.4} {maximum_error:.3e} {:?} {samples:?}",
            peak_rss_kib()
        );
    }
}
