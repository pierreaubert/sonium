//! Project the generalized-alpha step of a lumped-mass axial rod onto a known mode.
// Rust guideline compliant 2026-10-09
use sonium_solvers_sparse::CsrMatrix;
use sonium_solvers_time_integration::{
    GeneralizedAlphaConfig, NewmarkInitial, generalized_alpha_integrate,
};
use std::{f64::consts::PI, time::Instant};

fn main() {
    const N: usize = 95;
    // Pinned-pinned P1 bar with unit physical element length and lumped mass.
    let mut entries = Vec::new();
    for i in 0..N {
        entries.push((i, i, 2.0));
        if i > 0 {
            entries.push((i, i - 1, -1.0));
            entries.push((i - 1, i, -1.0));
        }
    }
    let stiff = CsrMatrix::from_triplets(N, N, entries);
    let diagonal = |value| CsrMatrix::from_triplets(N, N, (0..N).map(|i| (i, i, value)).collect());
    let mass = diagonal(1.0);
    let mode = N - 3;
    let omega = 2.0 * (mode as f64 * PI / (2 * (N + 1)) as f64).sin();
    let shape: Vec<_> = (1..=N)
        .map(|i| (i as f64 * mode as f64 * PI / (N + 1) as f64).sin())
        .collect();
    let norm_sq = shape.iter().map(|v| v * v).sum::<f64>();
    let project = |v: &[f64]| v.iter().zip(&shape).map(|(a, b)| a * b).sum::<f64>() / norm_sq;
    println!("rho,omega_dt,zeta,steps,axis,u,dt_v,dt2_a,seconds");
    for rho in [0.0, 0.25, 0.5, 0.75, 1.0] {
        for (h, zeta, steps) in [
            (0.05, 0.0, 1),
            (1.0, 0.0, 1),
            (4.0, 0.0, 1),
            (100.0, 0.0, 1),
            (1000.0, 0.0, 1),
            (2.0 * PI / 40.0, 0.002, 480),
            (2.0 * PI / 80.0, 0.002, 960),
            (2.0 * PI / 160.0, 0.002, 1920),
        ] {
            let dt = h / omega;
            let cfg = GeneralizedAlphaConfig::from_spectral_radius(rho, dt, steps);
            let damp = diagonal(2.0 * zeta * omega);
            let off = -(1.0 - cfg.alpha_f) * cfg.beta * dt * dt;
            let diag = 1.0 - cfg.alpha_m
                + (1.0 - cfg.alpha_f) * cfg.gamma * dt * 2.0 * zeta * omega
                - 2.0 * off;
            let mut pivots = vec![diag; N];
            for i in 1..N {
                pivots[i] -= off * off / pivots[i - 1];
            }
            let solve = |rhs: &[f64]| {
                let mut x = rhs.to_vec();
                for i in 1..N {
                    x[i] -= off / pivots[i - 1] * x[i - 1];
                }
                for i in (0..N).rev() {
                    if i + 1 < N {
                        x[i] -= off * x[i + 1];
                    }
                    x[i] /= pivots[i];
                }
                x
            };
            for axis in 0..if steps == 1 { 3 } else { 1 } {
                let amplitude = if steps > 1 {
                    [1.0, 0.0, -omega * omega]
                } else {
                    [
                        f64::from(axis == 0),
                        f64::from(axis == 1) / dt,
                        f64::from(axis == 2) / (dt * dt),
                    ]
                };
                let [displacement, velocity, acceleration] =
                    amplitude.map(|a| shape.iter().map(|v| v * a).collect());
                let initial = NewmarkInitial {
                    displacement,
                    velocity,
                    acceleration,
                };
                let start = Instant::now();
                let state = generalized_alpha_integrate(
                    &mass,
                    Some(&damp),
                    &stiff,
                    |_| vec![0.0; N],
                    &initial,
                    solve,
                    &cfg,
                );
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(state.steps_completed, steps);
                println!(
                    "{rho},{h},{zeta},{steps},{axis},{},{},{},{elapsed}",
                    project(&state.displacement),
                    dt * project(&state.velocity),
                    dt * dt * project(&state.acceleration)
                );
            }
        }
    }
}
