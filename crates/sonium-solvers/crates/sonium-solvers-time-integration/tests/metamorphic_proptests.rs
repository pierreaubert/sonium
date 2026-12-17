//! Phase 1 metamorphic proptests for time integration (20261217-testing.md §3.2).
//!
//! Random small diagonal linear oscillators (`M = I`, `K = diag(omega_i^2)`,
//! no damping, no forcing) integrated with the public average-acceleration
//! Newmark scheme (`NewmarkConfig::average_acceleration` /
//! `try_newmark_integrate`) and the public explicit central-difference scheme
//! (`ExplicitConfig` / `try_explicit_integrate`). Oracles are the closed-form
//! modal solution and the mechanical energy, both computed in this file from
//! the generated parameters — never from the integrator under test. Case
//! count: `sonium_qa_support::cases(64)`, short horizons only.

use proptest::prelude::*;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_sparse::CsrMatrix;
use sonium_solvers_time_integration::{
    ExplicitConfig, NewmarkConfig, NewmarkInitial, NewmarkResult, try_explicit_integrate,
    try_newmark_integrate,
};

fn diag_stiffness(omegas: &[f64]) -> CsrMatrix<f64> {
    let k: Vec<f64> = omegas.iter().map(|w| w * w).collect();
    CsrMatrix::from_dense(&DenseMatrix::from_diag(&k), 0.0)
}

fn initial(omegas: &[f64], u0: &[f64], v0: &[f64]) -> NewmarkInitial<f64> {
    NewmarkInitial {
        displacement: u0.to_vec(),
        velocity: v0.to_vec(),
        acceleration: omegas.iter().zip(u0).map(|(w, u)| -w * w * u).collect(),
    }
}

fn run_newmark(
    omegas: &[f64],
    u0: &[f64],
    v0: &[f64],
    dt: f64,
    steps: usize,
    history: bool,
) -> NewmarkResult<f64> {
    let stiffness = diag_stiffness(omegas);
    let mut config = NewmarkConfig::average_acceleration(dt, steps);
    if history {
        config = config.with_history();
    }
    let beta = config.beta;
    let eff: Vec<f64> = omegas
        .iter()
        .map(|w| 1.0 + beta * dt * dt * w * w)
        .collect();
    try_newmark_integrate(
        None::<&CsrMatrix<f64>>,
        &stiffness,
        |_t| vec![0.0; omegas.len()],
        &initial(omegas, u0, v0),
        |rhs: &[f64]| rhs.iter().zip(&eff).map(|(r, e)| r / e).collect(),
        &config,
    )
    .expect("well-posed diagonal Newmark problem must integrate")
}

fn energy(omegas: &[f64], u: &[f64], v: &[f64]) -> f64 {
    0.5 * omegas
        .iter()
        .zip(u)
        .zip(v)
        .map(|((w, ui), vi)| vi * vi + w * w * ui * ui)
        .sum::<f64>()
}

fn exact(omegas: &[f64], u0: &[f64], v0: &[f64], t: f64) -> Vec<f64> {
    omegas
        .iter()
        .zip(u0)
        .zip(v0)
        .map(|((w, u), v)| u * (w * t).cos() + (v / w) * (w * t).sin())
        .collect()
}

fn oscillator() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, Vec<f64>)> {
    (
        proptest::collection::vec(0.5f64..4.0, 1..=3usize),
        proptest::collection::vec(-2.0f64..2.0, 3),
        proptest::collection::vec(-2.0f64..2.0, 3),
    )
        .prop_map(|(omegas, u_all, v_all)| {
            let n = omegas.len();
            (omegas, u_all[..n].to_vec(), v_all[..n].to_vec())
        })
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(64))]

    /// Undamped average-acceleration Newmark: energy stays bounded and close
    /// to its initial value over the whole stored trajectory (no secular
    /// growth, no blow-up), and every state is finite.
    #[test]
    fn newmark_average_acceleration_energy_bounded(
        (omegas, u0, v0) in oscillator(),
    ) {
        let dt = 0.05;
        let steps = 80usize;
        let result = run_newmark(&omegas, &u0, &v0, dt, steps, true);
        let e0 = energy(&omegas, &u0, &v0);
        let displacements = result.displacement_history.as_ref().expect("history");
        let velocities = result.velocity_history.as_ref().expect("history");
        prop_assert_eq!(displacements.len(), steps + 1);
        let scale = e0.max(1e-12);
        for (u, v) in displacements.iter().zip(velocities) {
            prop_assert!(u.iter().chain(v).all(|x| x.is_finite()));
            let drift = (energy(&omegas, u, v) - e0).abs() / scale;
            // True energy of the trapezoidal/average-acceleration scheme
            // oscillates within O((omega*dt)^2) of E0; 10% is a loose bound
            // at omega*dt <= 0.2 that still catches secular growth.
            prop_assert!(drift <= 0.10, "energy drift {drift:e} (E0={e0:e})");
        }
    }

    /// Halving the timestep reduces the max-over-trajectory error
    /// (qualitative second-order refinement, loose factor). The endpoint
    /// error alone is not monotone (it oscillates with phase), so the
    /// comparison uses the worst error over the whole stored history.
    #[test]
    fn newmark_timestep_halving_improves_accuracy(
        (omegas, u0, v0) in oscillator(),
    ) {
        let t_final = 2.0f64;
        let trajectory_error = |steps: usize| -> f64 {
            let dt = t_final / steps as f64;
            let result = run_newmark(&omegas, &u0, &v0, dt, steps, true);
            let history = result.displacement_history.as_ref().expect("history");
            history
                .iter()
                .enumerate()
                .map(|(i, u)| {
                    let expected = exact(&omegas, &u0, &v0, i as f64 * dt);
                    u.iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max)
                })
                .fold(0.0f64, f64::max)
        };
        let coarse = trajectory_error(32);
        let fine = trajectory_error(64);
        prop_assert!(
            fine <= coarse * 0.75 + 1e-9,
            "halving dt worsened error: coarse={coarse:e} fine={fine:e}"
        );
    }

    /// Explicit central difference below its critical step
    /// (`dt = dt_crit/2`, `dt_crit = 2/omega_max`) stays bounded and finite.
    #[test]
    fn central_difference_stable_config_stays_bounded(
        (omegas, u0, v0) in oscillator(),
    ) {
        let omega_max = omegas.iter().copied().fold(0.0f64, f64::max);
        let dt = (2.0 / omega_max) * 0.5;
        let steps = 100usize;
        // Diagonal force `-K u` is applied directly below.
        let k: Vec<f64> = omegas.iter().map(|w| w * w).collect();
        let config = ExplicitConfig::new(dt, steps).with_history();
        let result = try_explicit_integrate(
            |u: &[f64], _v: &[f64], _t: f64| {
                u.iter().zip(&k).map(|(ui, ki)| -ki * ui).collect()
            },
            |rhs: &[f64]| rhs.to_vec(),
            &initial(&omegas, &u0, &v0),
            &config,
        )
        .expect("stable central-difference problem must integrate");
        // Per-mode amplitude bound from the initial data, with slack for
        // the scheme's modified-energy oscillation.
        let bound: Vec<f64> = omegas
            .iter()
            .zip(&u0)
            .zip(&v0)
            .map(|((w, u), v)| 3.0 * (u.abs() + (v / w).abs()) + 1e-9)
            .collect();
        let history = result.displacement_history.as_ref().expect("history");
        for u in history {
            for (ui, bi) in u.iter().zip(&bound) {
                prop_assert!(ui.is_finite());
                prop_assert!(ui.abs() <= *bi, "|u|={} exceeds bound {bi}", ui.abs());
            }
        }
        let e0 = energy(&omegas, &u0, &v0).max(1e-12);
        let e_final = energy(&omegas, &result.displacement, &result.velocity);
        prop_assert!(e_final <= 4.0 * e0, "final energy {e_final:e} vs E0 {e0:e}");
    }

    /// Determinism: identical inputs integrate to bitwise-identical output.
    #[test]
    fn newmark_is_deterministic((omegas, u0, v0) in oscillator()) {
        let a = run_newmark(&omegas, &u0, &v0, 0.05, 40, false);
        let b = run_newmark(&omegas, &u0, &v0, 0.05, 40, false);
        prop_assert_eq!(a.displacement, b.displacement);
        prop_assert_eq!(a.velocity, b.velocity);
        prop_assert_eq!(a.acceleration, b.acceleration);
    }
}
