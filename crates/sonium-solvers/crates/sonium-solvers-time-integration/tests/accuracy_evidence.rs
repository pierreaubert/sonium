//! Accuracy evidence for implicit integrators: Newmark refinement order,
//! generalized-alpha annihilation at `rho_inf = 0`, multi-step
//! adjoint-vs-finite-difference gradients (damped and undamped), and the
//! zero-step contract.

use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_sparse::CsrMatrix;
use sonium_solvers_time_integration::{
    ExplicitConfig, GeneralizedAlphaConfig, NewmarkConfig, NewmarkInitial,
    generalized_alpha_adjoint, generalized_alpha_integrate, newmark_adjoint, newmark_integrate,
    try_explicit_integrate, try_generalized_alpha_integrate, try_newmark_integrate,
};

fn sdof(k: f64) -> (Option<CsrMatrix<f64>>, CsrMatrix<f64>) {
    let stiffness = CsrMatrix::from_dense(&DenseMatrix::from_row_major_vec(1, 1, vec![k]), 0.0);
    (None, stiffness)
}

fn initial_state(u0: f64, v0: f64, k: f64) -> NewmarkInitial<f64> {
    NewmarkInitial {
        displacement: vec![u0],
        velocity: vec![v0],
        acceleration: vec![-k * u0],
    }
}

#[test]
fn newmark_average_acceleration_is_second_order() {
    // u'' + 4u = 0, u(0) = 1: halving dt must quarter the endpoint error.
    let k = 4.0;
    let omega = 2.0;
    let t_final = 1.25 * 2.0 * std::f64::consts::PI / omega;
    let u_exact = (omega * t_final).cos();
    let (_, stiffness) = sdof(k);
    let mut errors = Vec::new();
    for &num_steps in &[40_usize, 80, 160] {
        let dt = t_final / num_steps as f64;
        let config = NewmarkConfig::average_acceleration(dt, num_steps);
        let eff = 1.0 + 0.25 * dt * dt * k;
        let result = newmark_integrate(
            None::<&CsrMatrix<f64>>,
            &stiffness,
            |_t| vec![0.0],
            &initial_state(1.0, 0.0, k),
            |rhs: &[f64]| vec![rhs[0] / eff],
            &config,
        );
        errors.push((result.displacement[0] - u_exact).abs());
    }
    for window in errors.windows(2) {
        let ratio = window[0] / window[1];
        assert!(
            (3.5..=4.5).contains(&ratio),
            "expected 2nd order (ratio ~4), got {ratio:.2} ({errors:?})"
        );
    }
}

#[test]
fn generalized_alpha_rho_zero_annihilates_high_frequency() {
    // omega*dt = 4 >> 1 with rho_inf = 0: maximal high-frequency
    // dissipation must kill the response within a few steps.
    let k = 4.0;
    let dt = 2.0;
    let num_steps = 20;
    let config = GeneralizedAlphaConfig::from_spectral_radius(0.0, dt, num_steps);
    let mass = CsrMatrix::from_dense(&DenseMatrix::from_row_major_vec(1, 1, vec![1.0]), 0.0);
    let (_, stiffness) = sdof(k);
    let eff = (1.0 - config.alpha_m) + (1.0 - config.alpha_f) * config.beta * dt * dt * k;
    let result = generalized_alpha_integrate(
        &mass,
        None::<&CsrMatrix<f64>>,
        &stiffness,
        |_t| vec![0.0],
        &initial_state(1.0, 0.0, k),
        |rhs: &[f64]| vec![rhs[0] / eff],
        &config,
    );
    assert!(
        result.displacement[0].abs() < 0.05,
        "rho_inf = 0 must annihilate omega*dt = 4 response, got {}",
        result.displacement[0]
    );
}

fn adjoint_matches_finite_difference(damping: Option<f64>) {
    // Forced SDOF u'' + c u' + u = t, J = u(T): dJ/du0 from the stored
    // adjoint must match central finite differences.
    let k = 1.0;
    let dt = 0.05;
    let num_steps = 40;
    let config = NewmarkConfig::average_acceleration(dt, num_steps).with_history();
    let damping_matrix;
    let damping_ref = if let Some(c) = damping {
        damping_matrix =
            CsrMatrix::from_dense(&DenseMatrix::from_row_major_vec(1, 1, vec![c]), 0.0);
        Some(&damping_matrix)
    } else {
        None
    };
    let (_, stiffness) = sdof(k);
    let gamma = 0.5;
    let beta = 0.25;
    let eff = 1.0 + gamma * dt * damping.unwrap_or(0.0) + beta * dt * dt * k;
    let solve = |rhs: &[f64]| vec![rhs[0] / eff];
    // The adjoint differentiates w.r.t. the independent inputs
    // (u0, v0, a0), so the FD probe holds a0 fixed at its base value.
    let base_a0 = -k * 0.3;
    let objective = |u0: f64| {
        let initial = NewmarkInitial {
            displacement: vec![u0],
            velocity: vec![0.0],
            acceleration: vec![base_a0],
        };
        newmark_integrate(
            damping_ref,
            &stiffness,
            |t| vec![t],
            &initial,
            solve,
            &config,
        )
        .displacement[0]
    };
    let forward = {
        let initial = NewmarkInitial {
            displacement: vec![0.3],
            velocity: vec![0.0],
            acceleration: vec![base_a0],
        };
        newmark_integrate(
            damping_ref,
            &stiffness,
            |t| vec![t],
            &initial,
            solve,
            &config,
        )
    };
    let adjoint = newmark_adjoint(
        damping_ref,
        &stiffness,
        &forward,
        &[1.0],
        &[0.0],
        &[0.0],
        |rhs: &[f64]| Ok(vec![rhs[0] / eff]),
        &config,
    )
    .expect("multi-step adjoint must succeed");
    let h = 1.0e-6;
    let fd = (objective(0.3 + h) - objective(0.3 - h)) / (2.0 * h);
    let got = adjoint.initial_displacement_gradient[0];
    assert!(
        (got - fd).abs() < 1.0e-5 * fd.abs().max(1.0),
        "adjoint {got:.6} vs FD {fd:.6} (damping {damping:?})"
    );
}

#[test]
fn newmark_adjoint_matches_fd_undamped() {
    adjoint_matches_finite_difference(None);
}

#[test]
fn newmark_adjoint_matches_fd_damped() {
    adjoint_matches_finite_difference(Some(0.2));
}

#[test]
fn generalized_alpha_adjoint_matches_fd() {
    // Same FD protocol for the generalized-alpha reverse pass (rho_inf =
    // 0.9, undamped): the direct-seed fix must hold for this recurrence too.
    let k = 1.0;
    let dt = 0.05;
    let num_steps = 40;
    let config = GeneralizedAlphaConfig::from_spectral_radius(0.9, dt, num_steps).with_history();
    let mass = CsrMatrix::from_dense(&DenseMatrix::from_row_major_vec(1, 1, vec![1.0]), 0.0);
    let (_, stiffness) = sdof(k);
    let eff = (1.0 - config.alpha_m) + (1.0 - config.alpha_f) * config.beta * dt * dt * k;
    let solve = |rhs: &[f64]| vec![rhs[0] / eff];
    let base_a0 = -k * 0.3;
    let objective = |u0: f64| {
        let initial = NewmarkInitial {
            displacement: vec![u0],
            velocity: vec![0.0],
            acceleration: vec![base_a0],
        };
        generalized_alpha_integrate(
            &mass,
            None::<&CsrMatrix<f64>>,
            &stiffness,
            |t| vec![t],
            &initial,
            solve,
            &config,
        )
        .displacement[0]
    };
    let initial = NewmarkInitial {
        displacement: vec![0.3],
        velocity: vec![0.0],
        acceleration: vec![base_a0],
    };
    let forward = generalized_alpha_integrate(
        &mass,
        None::<&CsrMatrix<f64>>,
        &stiffness,
        |t| vec![t],
        &initial,
        solve,
        &config,
    );
    let adjoint = generalized_alpha_adjoint(
        &mass,
        None::<&CsrMatrix<f64>>,
        &stiffness,
        &forward,
        &[1.0],
        &[0.0],
        &[0.0],
        |rhs: &[f64]| Ok(vec![rhs[0] / eff]),
        &config,
    )
    .expect("multi-step GA adjoint must succeed");
    let h = 1.0e-6;
    let fd = (objective(0.3 + h) - objective(0.3 - h)) / (2.0 * h);
    let got = adjoint.initial_displacement_gradient[0];
    assert!(
        (got - fd).abs() < 1.0e-5 * fd.abs().max(1.0),
        "GA adjoint {got:.6} vs FD {fd:.6}"
    );
}

#[test]
fn zero_steps_returns_initial_state() {
    // num_steps = 0 is a valid configuration: the trajectory is a single
    // point — the initial state at t = 0.
    let k = 4.0;
    let (_, stiffness) = sdof(k);
    let initial = initial_state(1.0, 0.5, k);
    let config = NewmarkConfig::average_acceleration(0.1, 0).with_history();
    let result = try_newmark_integrate(
        None::<&CsrMatrix<f64>>,
        &stiffness,
        |_t| vec![0.0],
        &initial,
        |rhs: &[f64]| rhs.to_vec(),
        &config,
    )
    .expect("zero steps must be accepted");
    assert_eq!(result.steps_completed, 0);
    assert_eq!(result.final_time, 0.0);
    assert_eq!(result.displacement, initial.displacement);
    assert_eq!(result.velocity, initial.velocity);
    assert_eq!(
        result.displacement_history.expect("history").len(),
        1,
        "history holds the single initial point"
    );

    let explicit = ExplicitConfig {
        dt: 0.1,
        num_steps: 0,
        store_history: true,
    };
    let result = try_explicit_integrate(
        |_: &[f64], _: &[f64], _: f64| vec![0.0],
        |rhs: &[f64]| rhs.to_vec(),
        &initial,
        &explicit,
    )
    .expect("zero explicit steps must be accepted");
    assert_eq!(result.steps_completed, 0);
    assert_eq!(result.displacement, initial.displacement);
}

#[test]
fn newmark_equilibrium_initial_gradient_matches_physical_direction() {
    let mass = 2.0;
    let damping = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[0.6]), 0.0);
    let stiffness = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[5.0]), 0.0);
    let norm_damping = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[0.6 / mass]), 0.0);
    let norm_stiffness = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[5.0 / mass]), 0.0);
    let config = NewmarkConfig::average_acceleration(0.08, 32).with_history();
    let eff =
        1.0 + config.gamma * config.dt * 0.6 / mass + config.beta * config.dt.powi(2) * 5.0 / mass;
    let [u_weight, v_weight, a_weight] = [1.0, -0.2, 0.15];
    let trajectory = |u0, v0, f0| {
        let a0 = (f0 - damping.matvec(&[v0])[0] - stiffness.matvec(&[u0])[0]) / mass;
        try_newmark_integrate(
            Some(&norm_damping),
            &norm_stiffness,
            |t| vec![(1.3 + t) / mass],
            &NewmarkInitial {
                displacement: vec![u0],
                velocity: vec![v0],
                acceleration: vec![a0],
            },
            |rhs: &[f64]| vec![rhs[0] / eff],
            &config,
        )
        .unwrap()
    };
    let [u0, v0, f0] = [0.3, -0.4, 1.3];
    let primal = trajectory(u0, v0, f0);
    let adjoint = newmark_adjoint(
        Some(&norm_damping),
        &norm_stiffness,
        &primal,
        &[u_weight],
        &[v_weight],
        &[a_weight],
        |rhs| Ok(vec![rhs[0] / eff]),
        &config,
    )
    .unwrap();
    let gradient = adjoint
        .equilibrium_initial_gradients(Some(&damping), &stiffness, |rhs| Ok(vec![rhs[0] / mass]))
        .unwrap();
    let [du, dv, df] = [0.7, 0.2, -0.3];
    let dir_derivative =
        gradient.displacement[0] * du + gradient.velocity[0] * dv + gradient.force[0] * df;
    let objective = |h| {
        let primal = trajectory(u0 + h * du, v0 + h * dv, f0 + h * df);
        u_weight * primal.displacement[0]
            + v_weight * primal.velocity[0]
            + a_weight * primal.acceleration[0]
    };
    for h in [1e-3, 1e-4, 1e-5] {
        let fd = (objective(h) - objective(-h)) / (2.0 * h);
        assert!(
            (fd - dir_derivative).abs() < 1e-9,
            "FD {fd:e}, adjoint {dir_derivative:e}"
        );
    }
    let partial =
        adjoint.initial_displacement_gradient[0] * du + adjoint.initial_velocity_gradient[0] * dv;
    assert!((partial - dir_derivative).abs() > 1e-4);
}

#[test]
fn generalized_alpha_equilibrium_initial_gradient_matches_physical_direction() {
    // Mirror of the Newmark equilibrium test through the true
    // generalized-alpha entry points, with physical (non-normalized)
    // operators: M a0 = f0 - C v0 - K u0 pulled back through
    // equilibrium_initial_gradients must match central differences of the
    // physical initial data (u0, v0, f0).
    let mass_value = 2.0;
    let mass = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[mass_value]), 0.0);
    let damping = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[0.6]), 0.0);
    let stiffness = CsrMatrix::from_dense(&DenseMatrix::from_diag(&[5.0]), 0.0);
    let config = GeneralizedAlphaConfig::from_spectral_radius(0.8, 0.08, 32).with_history();
    // Scalar effective coefficient (1-a_m) M + (1-a_f)(gamma dt C + beta dt^2 K).
    let eff = (1.0 - config.alpha_m) * mass_value
        + (1.0 - config.alpha_f)
            * (config.gamma * config.dt * 0.6 + config.beta * config.dt.powi(2) * 5.0);
    let [u_weight, v_weight, a_weight] = [1.0, -0.2, 0.15];
    let trajectory = |u0: f64, v0: f64, f0: f64| {
        let a0 = (f0 - damping.matvec(&[v0])[0] - stiffness.matvec(&[u0])[0]) / mass_value;
        try_generalized_alpha_integrate(
            &mass,
            Some(&damping),
            &stiffness,
            |t| vec![1.3 + t],
            &NewmarkInitial {
                displacement: vec![u0],
                velocity: vec![v0],
                acceleration: vec![a0],
            },
            |rhs: &[f64]| vec![rhs[0] / eff],
            &config,
        )
        .unwrap()
    };
    let [u0, v0, f0] = [0.3, -0.4, 1.3];
    let primal = trajectory(u0, v0, f0);
    let adjoint = generalized_alpha_adjoint(
        &mass,
        Some(&damping),
        &stiffness,
        &primal,
        &[u_weight],
        &[v_weight],
        &[a_weight],
        |rhs: &[f64]| Ok(vec![rhs[0] / eff]),
        &config,
    )
    .unwrap();
    let gradient = adjoint
        .equilibrium_initial_gradients(Some(&damping), &stiffness, |rhs: &[f64]| {
            Ok(vec![rhs[0] / mass_value])
        })
        .unwrap();
    let [du, dv, df] = [0.7, 0.2, -0.3];
    let dir_derivative =
        gradient.displacement[0] * du + gradient.velocity[0] * dv + gradient.force[0] * df;
    let objective = |h: f64| {
        let primal = trajectory(u0 + h * du, v0 + h * dv, f0 + h * df);
        u_weight * primal.displacement[0]
            + v_weight * primal.velocity[0]
            + a_weight * primal.acceleration[0]
    };
    // Partial gradients with a0 held fixed, FD-checked directly. The
    // velocity partial exercises the v_pred identity pullback in the GA
    // adjoint, which only matters with damping present.
    let a0_fixed = (f0 - damping.matvec(&[v0])[0] - stiffness.matvec(&[u0])[0]) / mass_value;
    let objective_fixed_a0 = |du: f64, dv: f64, da: f64| {
        let primal = try_generalized_alpha_integrate(
            &mass,
            Some(&damping),
            &stiffness,
            |t| vec![1.3 + t],
            &NewmarkInitial {
                displacement: vec![u0 + du],
                velocity: vec![v0 + dv],
                acceleration: vec![a0_fixed + da],
            },
            |rhs: &[f64]| vec![rhs[0] / eff],
            &config,
        )
        .unwrap();
        u_weight * primal.displacement[0]
            + v_weight * primal.velocity[0]
            + a_weight * primal.acceleration[0]
    };
    let h = 1e-5;
    let fd_u = (objective_fixed_a0(h, 0.0, 0.0) - objective_fixed_a0(-h, 0.0, 0.0)) / (2.0 * h);
    let fd_v = (objective_fixed_a0(0.0, h, 0.0) - objective_fixed_a0(0.0, -h, 0.0)) / (2.0 * h);
    let fd_a = (objective_fixed_a0(0.0, 0.0, h) - objective_fixed_a0(0.0, 0.0, -h)) / (2.0 * h);
    for (fd, got, name) in [
        (
            fd_u,
            adjoint.initial_displacement_gradient[0],
            "displacement",
        ),
        (fd_v, adjoint.initial_velocity_gradient[0], "velocity"),
        (
            fd_a,
            adjoint.initial_acceleration_gradient[0],
            "acceleration",
        ),
    ] {
        assert!(
            (fd - got).abs() < 1e-9,
            "GA partial {name}: FD {fd:e}, adjoint {got:e}"
        );
    }
    for h in [1e-3, 1e-4, 1e-5] {
        let fd = (objective(h) - objective(-h)) / (2.0 * h);
        assert!(
            (fd - dir_derivative).abs() < 1e-8,
            "GA FD {fd:e}, adjoint {dir_derivative:e} at h={h:e}"
        );
    }
}

#[test]
fn generalized_alpha_two_modes_phase_damping_and_replay() {
    use std::time::Instant;

    use sonium_solvers_time_integration::{
        NewmarkState, checkpointed_adjoint_memory_bytes, generalized_alpha_adjoint_checkpointed,
    };

    let omega: [f64; 2] = [0.35, 40.0];
    let stiffness_values = omega.map(|w| w * w);
    let mass = CsrMatrix::from_dense(&DenseMatrix::<f64>::eye(2), 0.0);
    let stiffness = CsrMatrix::from_dense(&DenseMatrix::from_diag(&stiffness_values), 0.0);
    let no_damping = None::<&CsrMatrix<f64>>;
    let dt = 0.1;
    let steps = 160;
    let config = GeneralizedAlphaConfig::from_spectral_radius(0.25, dt, steps).with_history();
    let one_step = GeneralizedAlphaConfig::from_spectral_radius(0.25, dt, 1);
    let eff = stiffness_values
        .map(|k| (1.0 - config.alpha_m) + (1.0 - config.alpha_f) * config.beta * dt * dt * k);
    let solve = |rhs: &[f64]| vec![rhs[0] / eff[0], rhs[1] / eff[1]];
    let initial = NewmarkInitial {
        displacement: vec![1.0, 1.0],
        velocity: vec![0.0, 0.0],
        acceleration: stiffness_values.iter().map(|k| -k).collect(),
    };
    let start = Instant::now();
    let trajectory = generalized_alpha_integrate(
        &mass,
        no_damping,
        &stiffness,
        |_| vec![0.0; 2],
        &initial,
        solve,
        &config,
    );
    let phase = (-trajectory.velocity[0] / omega[0]).atan2(trajectory.displacement[0]);
    let phase_delta = phase - omega[0] * dt * steps as f64;
    let phase_error = phase_delta.sin().atan2(phase_delta.cos()).abs();
    assert!(phase_error < 0.01);
    let modal_energy = |u: f64, v: f64, w: f64| u.powi(2) + (v / w).powi(2);
    let resolved_energy =
        modal_energy(trajectory.displacement[0], trajectory.velocity[0], omega[0]);
    assert!((resolved_energy - 1.0).abs() < 1e-3);
    let u20 = trajectory.displacement_history.as_ref().unwrap()[20][1];
    let v20 = trajectory.velocity_history.as_ref().unwrap()[20][1];
    let unresolved_energy = modal_energy(u20, v20, omega[1]);
    assert!(unresolved_energy < 0.01);
    let terminal = [1.0, -0.3];
    let zero = [0.0, 0.0];
    let stored = generalized_alpha_adjoint(
        &mass,
        no_damping,
        &stiffness,
        &trajectory,
        &terminal,
        &zero,
        &zero,
        |rhs| Ok(solve(rhs)),
        &config,
    )
    .unwrap();
    eprintln!(
        "phase_error_rad={phase_error:e} resolved_energy_ratio={resolved_energy:e} unresolved_energy_ratio_step20={unresolved_energy:e} stored_forward_and_adjoint_us={}",
        start.elapsed().as_micros(),
    );
    let mut previous_replays = usize::MAX;
    for checkpoints in [2, 8] {
        let start = Instant::now();
        let mut replay_steps = 0;
        let replayed = generalized_alpha_adjoint_checkpointed(
            &mass,
            no_damping,
            &stiffness,
            NewmarkState::new(
                initial.displacement.clone(),
                initial.velocity.clone(),
                initial.acceleration.clone(),
            ),
            &terminal,
            &zero,
            &zero,
            |_, state| {
                replay_steps += 1;
                let step_initial = NewmarkInitial {
                    displacement: state.displacement.clone(),
                    velocity: state.velocity.clone(),
                    acceleration: state.acceleration.clone(),
                };
                let step = generalized_alpha_integrate(
                    &mass,
                    no_damping,
                    &stiffness,
                    |_| vec![0.0; 2],
                    &step_initial,
                    solve,
                    &one_step,
                );
                Ok(NewmarkState::new(
                    step.displacement,
                    step.velocity,
                    step.acceleration,
                ))
            },
            |_, _, rhs| Ok(solve(rhs)),
            &config,
            checkpoints,
        )
        .unwrap();
        assert_eq!(replayed.force_gradient, stored.force_gradient);
        assert_eq!(
            replayed.initial_displacement_gradient,
            stored.initial_displacement_gradient
        );
        assert_eq!(
            replayed.initial_velocity_gradient,
            stored.initial_velocity_gradient
        );
        assert_eq!(
            replayed.initial_acceleration_gradient,
            stored.initial_acceleration_gradient
        );
        assert!(replay_steps < previous_replays);
        previous_replays = replay_steps;
        let planned = checkpointed_adjoint_memory_bytes::<f64>(2, steps, checkpoints);
        eprintln!(
            "checkpoints={checkpoints} planned_bytes={planned} replay_steps={replay_steps} checkpointed_forward_and_adjoint_us={}",
            start.elapsed().as_micros(),
        );
    }
}
