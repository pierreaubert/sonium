//! Generalized-alpha amplification evidence on a lumped-mass axial rod,
//! promoted from `examples/rod_amplification.rs` + `verify_rod_spectrum.py`
//! so the spectral-radius and trajectory gates run under `cargo test`:
//! per-step equilibrium/kinematic identities, spectral radius tending to
//! `rho_inf` at large `omega*dt`, and second-order phase/energy convergence
//! of the damped analytic trajectory.

use sonium_solvers_sparse::CsrMatrix;
use sonium_solvers_time_integration::{
    GeneralizedAlphaConfig, NewmarkInitial, generalized_alpha_integrate,
};
use std::f64::consts::PI;

const N: usize = 95;

struct Rod {
    stiff: CsrMatrix<f64>,
    mass: CsrMatrix<f64>,
    omega: f64,
    shape: Vec<f64>,
    norm_sq: f64,
}

fn rod() -> Rod {
    let mut entries = Vec::new();
    for i in 0..N {
        entries.push((i, i, 2.0));
        if i > 0 {
            entries.push((i, i - 1, -1.0));
            entries.push((i - 1, i, -1.0));
        }
    }
    let stiff = CsrMatrix::from_triplets(N, N, entries);
    let diagonal =
        |value: f64| CsrMatrix::from_triplets(N, N, (0..N).map(|i| (i, i, value)).collect());
    let mode = N - 3;
    let omega = 2.0 * (mode as f64 * PI / (2 * (N + 1)) as f64).sin();
    let shape: Vec<_> = (1..=N)
        .map(|i| (i as f64 * mode as f64 * PI / (N + 1) as f64).sin())
        .collect();
    let norm_sq = shape.iter().map(|v| v * v).sum();
    Rod {
        stiff,
        mass: diagonal(1.0),
        omega,
        shape,
        norm_sq,
    }
}

impl Rod {
    fn project(&self, v: &[f64]) -> f64 {
        v.iter().zip(&self.shape).map(|(a, b)| a * b).sum::<f64>() / self.norm_sq
    }

    /// One generalized-alpha run; returns projected `[u, dt*v, dt^2*a]`.
    fn run(&self, rho: f64, h: f64, zeta: f64, steps: usize, amplitude: [f64; 3]) -> [f64; 3] {
        let dt = h / self.omega;
        let cfg = GeneralizedAlphaConfig::from_spectral_radius(rho, dt, steps);
        let damp = CsrMatrix::from_triplets(
            N,
            N,
            (0..N).map(|i| (i, i, 2.0 * zeta * self.omega)).collect(),
        );
        // Tridiagonal effective solve via Thomas pivots, as in the example.
        let off = -(1.0 - cfg.alpha_f) * cfg.beta * dt * dt;
        let diag = 1.0 - cfg.alpha_m
            + (1.0 - cfg.alpha_f) * cfg.gamma * dt * 2.0 * zeta * self.omega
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
        let initial = NewmarkInitial {
            displacement: self.shape.iter().map(|v| v * amplitude[0]).collect(),
            velocity: self.shape.iter().map(|v| v * amplitude[1]).collect(),
            acceleration: self.shape.iter().map(|v| v * amplitude[2]).collect(),
        };
        let state = generalized_alpha_integrate(
            &self.mass,
            Some(&damp),
            &self.stiff,
            |_| vec![0.0; N],
            &initial,
            solve,
            &cfg,
        );
        assert_eq!(state.steps_completed, steps);
        [
            self.project(&state.displacement),
            dt * self.project(&state.velocity),
            dt * dt * self.project(&state.acceleration),
        ]
    }
}

/// Spectral radius of a real 3x3 via Durand-Kerner on its characteristic
/// polynomial (complex arithmetic as (re, im) pairs).
fn spectral_radius_3x3(a: &[[f64; 3]; 3]) -> f64 {
    let trace = a[0][0] + a[1][1] + a[2][2];
    let minors = (a[0][0] * a[1][1] - a[0][1] * a[1][0])
        + (a[0][0] * a[2][2] - a[0][2] * a[2][0])
        + (a[1][1] * a[2][2] - a[1][2] * a[2][1]);
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    // p(z) = z^3 - trace z^2 + minors z - det
    let eval = |(re, im): (f64, f64)| {
        // Horner: ((z - trace) z + minors) z - det, in complex arithmetic.
        let mul = |(x, y): (f64, f64), (u, v): (f64, f64)| (x * u - y * v, x * v + y * u);
        let z = (re, im);
        let step1 = (z.0 - trace, z.1);
        let step2 = mul(step1, z);
        let step3 = (step2.0 + minors, step2.1);
        let step4 = mul(step3, z);
        (step4.0 - det, step4.1)
    };
    let mut roots = [(1.0, 0.0), (0.4, 0.9), (0.16, -0.72)];
    for _ in 0..300 {
        let mut max_step = 0.0f64;
        for i in 0..3 {
            let (mut denom_re, mut denom_im) = (1.0, 0.0);
            for j in 0..3 {
                if i != j {
                    let (dr, di) = (roots[i].0 - roots[j].0, roots[i].1 - roots[j].1);
                    (denom_re, denom_im) =
                        (denom_re * dr - denom_im * di, denom_re * di + denom_im * dr);
                }
            }
            let (pr, pi) = eval(roots[i]);
            let norm_sq = denom_re * denom_re + denom_im * denom_im;
            let step = (
                (pr * denom_re + pi * denom_im) / norm_sq,
                (pi * denom_re - pr * denom_im) / norm_sq,
            );
            roots[i] = (roots[i].0 - step.0, roots[i].1 - step.1);
            max_step = max_step.max((step.0 * step.0 + step.1 * step.1).sqrt());
        }
        if max_step < 1e-14 {
            break;
        }
    }
    roots
        .iter()
        .map(|(re, im)| (re * re + im * im).sqrt())
        .fold(0.0, f64::max)
}

#[test]
fn rod_amplification_spectral_radius_matches_rho_inf() {
    let rod = rod();
    for rho in [0.0, 0.25, 0.5, 0.75, 1.0] {
        for h in [0.05, 1.0, 4.0, 100.0, 1000.0] {
            let dt = h / rod.omega;
            let mut columns = [[0.0; 3]; 3];
            for axis in 0..3 {
                let amplitude = [
                    f64::from(axis == 0),
                    f64::from(axis == 1) / dt,
                    f64::from(axis == 2) / (dt * dt),
                ];
                let state = rod.run(rho, h, 0.0, 1, amplitude);
                for (row, value) in state.iter().enumerate() {
                    columns[row][axis] = *value;
                }
                // Weighted modal equilibrium plus both kinematic identities.
                let [u, v, a] = state;
                let (old_u, old_v, old_a) = (
                    f64::from(axis == 0),
                    f64::from(axis == 1),
                    f64::from(axis == 2),
                );
                let am = (2.0 * rho - 1.0) / (rho + 1.0);
                let af = rho / (rho + 1.0);
                let gamma = 0.5 + af - am;
                let beta = 0.25 * (1.0 + af - am).powi(2);
                for residual in [
                    (1.0 - am) * a + am * old_a + h * h * ((1.0 - af) * u + af * old_u),
                    u - old_u - old_v - (0.5 - beta) * old_a - beta * a,
                    v - old_v - (1.0 - gamma) * old_a - gamma * a,
                ] {
                    assert!(
                        residual.abs() < 1e-8,
                        "rho={rho} h={h} axis={axis}: {residual:e}"
                    );
                }
            }
            let radius = spectral_radius_3x3(&columns);
            assert!(radius <= 1.0 + 1e-9, "rho={rho} h={h} radius={radius}");
            if h >= 1000.0 {
                assert!(
                    (radius - rho).abs() < 0.025,
                    "rho={rho} h={h} radius={radius} should approach rho_inf"
                );
            }
        }
    }
}

#[test]
fn rod_damped_trajectory_phase_and_energy_converge_at_second_order() {
    let rod = rod();
    let zeta = 0.002;
    for rho in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let mut sequence = Vec::new();
        for (per_cycle, steps) in [(40.0, 480usize), (80.0, 960), (160.0, 1920)] {
            let h = 2.0 * PI / per_cycle;
            let [u, dt_v, _] = rod.run(rho, h, zeta, steps, [1.0, 0.0, -rod.omega * rod.omega]);
            let t = steps as f64 * h;
            let wd = (1.0 - zeta * zeta).sqrt();
            let phase = t * wd;
            let exact = [
                (-zeta * t).exp() * (phase.cos() + zeta / wd * phase.sin()),
                (-zeta * t).exp() * (-phase.sin() / wd),
            ];
            let numerical = [u, dt_v / h];
            let error =
                ((exact[0] - numerical[0]).powi(2) + (exact[1] - numerical[1]).powi(2)).sqrt();
            // Angle between numerical and exact state vectors.
            let cross = numerical[0] * exact[1] - numerical[1] * exact[0];
            let dot = numerical[0] * exact[0] + numerical[1] * exact[1];
            let phase_error = cross.atan2(dot).abs();
            let energy_error = ((numerical[0].powi(2) + numerical[1].powi(2))
                - (exact[0].powi(2) + exact[1].powi(2)))
            .abs();
            sequence.push((error, phase_error, energy_error));
        }
        for pair in sequence.windows(2) {
            let ratio = pair[0].0 / pair[1].0;
            assert!(
                (3.5..4.5).contains(&ratio),
                "rho={rho} error ratio {ratio} not second order"
            );
            assert!(pair[1].1 < pair[0].1 && pair[1].2 < pair[0].2);
        }
        let (_, phase_error, energy_error) = sequence[2];
        assert!(
            phase_error < 0.06,
            "rho={rho} phase error {phase_error} at 160/cycle"
        );
        assert!(
            energy_error < 0.005,
            "rho={rho} energy error {energy_error} at 160/cycle"
        );
    }
}
