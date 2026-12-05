//! Native rigid-sphere field accuracy at distances h, h/10 and h/100.
//!
//! Run with an optional icosphere subdivision level to measure peak RSS in
//! a separate process. Distances refer to the analytical sphere surface.
use sonium_bem::analytical::sphere_scattering_3d;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::{BemProblem, BemSolver, SolverMethod};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

fn main() {
    let levels: Vec<usize> = match std::env::args().nth(1) {
        Some(s) => vec![s.parse().expect("icosphere subdivision level")],
        None => vec![1, 2, 3],
    };
    let theta: Vec<f64> = (0..16)
        .map(|i| ((i as f64 + 0.5) / 8.0 - 1.0).acos())
        .collect();
    println!(
        "level,panels,h_m,distance_over_h,theta_rad,re,im,reference_re,reference_im,relative_l2,solve_ms,evaluation_us"
    );
    for level in levels {
        let mut problem = BemProblem::rigid_sphere_scattering(1.0, 343.0 / TAU, 343.0, 1.21);
        problem.mesh = generate_icosphere_mesh(1.0, level);
        let start = Instant::now();
        let solution = BemSolver::new()
            .with_solver_method(SolverMethod::BiCgStab)
            .solve(&problem)
            .expect("rigid-sphere solve");
        let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
        let panels = solution.num_dofs();
        let h = (4.0 * PI / panels as f64).sqrt();
        for fraction in [1.0, 0.1, 0.01] {
            let r = 1.0 + fraction * h;
            let points: Vec<_> = theta
                .iter()
                .map(|t| [r * t.sin(), 0.0, r * t.cos()])
                .collect();
            let reference = sphere_scattering_3d(1.0, 1.0, 40, vec![r], theta.clone());
            let start = Instant::now();
            let field = solution.evaluate_pressure_field(&points);
            let evaluation_us = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(field.len(), reference.pressure.len());
            let norm = reference.pressure.iter().map(|p| p.norm_sqr()).sum::<f64>();
            let error = (field
                .iter()
                .zip(&reference.pressure)
                .map(|(p, q)| (p.p_total - q).norm_sqr())
                .sum::<f64>()
                / norm)
                .sqrt();
            assert!(error.is_finite());
            for ((p, q), t) in field.iter().zip(&reference.pressure).zip(&theta) {
                println!(
                    "{level},{panels},{h:.9},{fraction},{t:.9},{:.12e},{:.12e},{:.12e},{:.12e},{error:.9e},{solve_ms:.3},{evaluation_us:.3}",
                    p.p_total.re, p.p_total.im, q.re, q.im
                );
            }
        }
    }
}
